"""No reduced collision, solver, journal or recovery guarantees in hot-path changes."""
import json
from pathlib import Path
from threading import Event,Thread
from types import SimpleNamespace
import numpy as np
import pytest
from sn_slicer.audit import Audit
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld
from sn_slicer.snapshot import StateLog,StateReader

FIX=Path(__file__).parent/'Examples/fixtures/stress04_failure_v100.json'
F=json.loads(FIX.read_text())

def machine():return Machine.model_validate(F['machine'])
def audit():return SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**kw:None)

def test_small_batches_use_byte_budget_instead_of_early_batch_ceiling(tmp_path,monkeypatch):
    entered,release,finished=Event(),Event(),Event();errors=[]
    original=StateLog.append
    def blocked(self,event):
        if event['message']=='gate':
            entered.set()
            if not release.wait(5):raise TimeoutError('test gate')
        return original(self,event)
    monkeypatch.setattr(StateLog,'append',blocked)
    a=Audit(Settings(),tmp_path,background=True)
    def submit():
        try:
            for i in range(1000):
                a.emit('sample',str(i));a.state_log.publish()
            finished.set()
        except BaseException as e:errors.append(e)
    try:
        a.emit('sample','gate');a.state_log.publish();assert entered.wait(2)
        t=Thread(target=submit);t.start()
        assert finished.wait(2),errors
        stats=a.state_log.logging_statistics()
        assert stats['pending_batches']>=1000 and stats['peak_queued_bytes_estimate']<stats['backlog_byte_limit']
        assert stats['backpressure_count']==0
    finally:
        release.set()
        if 't' in locals():t.join(3)
        a.close()
    r=StateReader(a.state_path)
    try:
        assert r.db.execute('select count(*) from events').fetchone()==(1002,)
        assert r.event(1002)['message']=='999'
    finally:r.close()
    assert a.state_log.logging_statistics()['commit_count']>0

@pytest.mark.parametrize('rotary',[False,True])
@pytest.mark.parametrize('world',[False,True])
def test_prepared_endpoint_vectors_preserve_exact_residual_and_jacobian(rotary,world):
    k=Kinematics(machine());g=k.generic_ik;q=k.home.copy();q[-1]=27.
    p=np.array([15.,-1.,22.]);n=np.array([0.,0.,1.]);t=np.array([0.,1.,0.])
    fixed=g.endpoint_vectors(p,n,t,rotary)
    assert not any(a.flags.writeable for a in fixed)
    for j in range(5):
        q[-1]+=3.25
        expected=g.calculate(q,p,n,t,k.home,rotary,world)
        found=g.calculate(q,p,n,t,k.home,rotary,world,endpoint_vectors=fixed)
        np.testing.assert_array_equal(found[0],expected[0]);np.testing.assert_array_equal(found[1],expected[1])
        for name,value in expected[2].items():
            if value is None:assert found[2][name] is None
            else:np.testing.assert_array_equal(found[2][name],value)

def test_free_heading_search_reuses_only_identical_numerical_problem(monkeypatch):
    k=Kinematics(machine());q=k.home.copy();pose=k.forward(q);bed=pose.frames[k.machine.bed];p=bed[:3,:3].T@(pose.tip-bed[:3,3]);n=bed[:3,:3].T@pose.up
    t=np.cross(n,[1.,0.,0.]);t/=np.linalg.norm(t);other=np.cross(n,t)
    settings=Settings(ik_seeds=4,ik_evaluations=20);calls=[];original=k._solve_seed
    def record(*a,**kw):calls.append(a[0]);return original(*a,**kw)
    monkeypatch.setattr(k,'_solve_seed',record)
    first=k.solve(p,n,t,q,settings,audit(),broad=True,force_numeric=True)
    assert calls and first
    count=len(calls);second=k.solve(p,n,other,q,settings,audit(),broad=True,force_numeric=True)
    assert len(calls)==count and k.numeric_search_counts['reused_seeds']==count
    for a,b in zip(first,second):np.testing.assert_array_equal(a.pose.q,b.pose.q);assert a.score==b.score
    k.solve(p,n,other,q,settings,audit(),broad=True,rotary=True,force_numeric=True)
    assert len(calls)>count
    # Different budgets never reuse a completed bounded search.
    before=len(calls);k.solve(p,n,other,q,settings.model_copy(update={'ik_evaluations':21}),audit(),broad=True,force_numeric=True)
    assert len(calls)>before

def test_pose_check_materializes_deferred_frames_once():
    k=Kinematics(machine());w=CollisionWorld(k,Settings(),audit());base=k.forward(k.home)
    class CountingPose:
        q=base.q;tip=base.tip;up=base.up
        count=0
        @property
        def frames(self):self.count+=1;return base.frames
    p=CountingPose();expected=w.check_pose(base);actual=w.check_pose(p)
    assert (actual.clear,actual.pair,actual.reason)==(expected.clear,expected.pair,expected.reason)
    assert p.count==1

def test_native_numeric_fast_path_preserves_nonfinite_and_mixed_types(tmp_path):
    w=StateLog(tmp_path/'test.snlog')
    try:
        for row in ([1.,-0.,3.], [1.,float('nan'),float('inf')], (1.,2.,3.), [1,True,2.], {'x':[1.,2.]}):
            assert w.codec.unpack(w._native_record(row))==w.codec.unpack(w.pack(row,compress=False))
    finally:w.close()

def test_bead_certificate_rejects_small_prefix_without_evaluating_other_candidates(monkeypatch):
    from sn_slicer import material_collision as mc
    k=Kinematics(machine());w=CollisionWorld(k,Settings(),audit());pose=k.forward(k.home)
    c=next(x for x in w.components if x.name==k.machine.tool)
    seen=[];m=SimpleNamespace(index=SimpleNamespace(intersection=lambda b:iter(range(1000))))
    def batch(*args):seen.extend(args[-1]);return False
    monkeypatch.setattr(mc,'_batch_separated',batch)
    assert not mc.bead_separated(w,c,pose,m);assert seen==list(range(16))
    seen.clear()
    def all_clear(*args):seen.extend(args[-1]);return True
    monkeypatch.setattr(mc,'_batch_separated',all_clear)
    assert mc.bead_separated(w,c,pose,m);assert seen==list(range(1000))
