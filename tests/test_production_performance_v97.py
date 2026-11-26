import json
from types import SimpleNamespace
import numpy as np
import pytest
from sn_slicer.audit import Audit, Cancelled
from sn_slicer.config import Settings, default_machine
from sn_slicer.performance import timed, profile_run, Performance, _active
from sn_slicer.kinematics import Kinematics
from sn_slicer.generic_ik import GenericIK


@timed('outer.operation')
def outer():
    inner()

@timed('kinematics.inner')
def inner():
    return 1

class FakePlanner:
    def __init__(self, audit, result):
        self.audit, self.settings, self.result = audit, audit.settings, result
        self.kinematics=Kinematics(default_machine())

    @profile_run
    def run(self):
        with self.audit.scope(chunk='c', layer=5):
            outer()
            self.kinematics.forward(self.kinematics.home)
            if self.result is not None: raise self.result
        return 7

@pytest.mark.parametrize('exception,status',[(None,'complete'),(RuntimeError('test'),'failed'),(Cancelled(),'cancelled')])
def test_report_independent_of_state(tmp_path,exception,status):
    a=Audit(Settings(record_state=False, record_replay=False),tmp_path)
    try:
        if exception is None: assert FakePlanner(a,None).run()==7
        else:
            with pytest.raises(type(exception)): FakePlanner(a,exception).run()
        data=json.loads((a.directory/'performance.json').read_text())
        assert data['status']==status
        assert not a.state_path.exists()
        assert data['operations']['outer.operation']['calls']==1
        assert data['operations']['kinematics.inner']['calls']==1
        assert data['operations']['outer.operation']['inclusive_s']>=data['operations']['outer.operation']['exclusive_s']
        assert 'c/5' in data['layers'] and 'c' in data['chunks']
        assert 'Kinematics._cached_axis_product' in data['cache_statistics']
        assert not data['active_operations'] and _active.get() is None
    finally:a.close()


def test_toggle_off(tmp_path):
    assert Settings().performance_profiling is True
    a=Audit(Settings(record_state=False,performance_profiling=False),tmp_path)
    try:
        assert FakePlanner(a,None).run()==7
        assert not (a.directory/'performance.json').exists()
    finally:a.close()


def test_incremental_report_and_layer_bound(tmp_path):
    context={'chunk':'c','layer':0}
    p=Performance(tmp_path,lambda:dict(context),interval=0,max_layers=2)
    token=_active.set(p)
    try:
        for i in range(4):
            context['layer']=i
            outer()
        p.checkpoint()
        j=json.loads(p.path.read_text())
        assert j['status']=='running'
        assert set(j['layers'])=={'c/0','c/1','<other>'}
        assert j['operations']['kinematics.inner']['calls']==4
    finally:_active.reset(token)


def test_failure_to_write_is_nonfatal(tmp_path):
    p=Performance(tmp_path/'missing')
    p.write()
    assert p.write_error is not None


@pytest.mark.parametrize('world',[False,True])
@pytest.mark.parametrize('rotary',[False,True])
def test_sparse_derivatives_match_full_chain(world,rotary):
    from test_kinematics_performance_v95 import arbitrary_machine
    kin=Kinematics(arbitrary_machine());rng=np.random.default_rng(97)
    for q in rng.uniform(kin.minimum*.7,kin.maximum*.7,(12,len(kin.home))):
        point=np.array([1.,2.,3.]);normal=np.array([0.,0.,1.]);tangent=np.array([1.,0.,0.]);current=kin.home
        r,j,_=kin.generic_ik.calculate(q,point,normal,tangent,current,rotary,world)
        for i in range(len(q)):
            h=1e-4;lo=q.copy();hi=q.copy();lo[i]-=h;hi[i]+=h
            r0=kin.generic_ik.calculate(lo,point,normal,tangent,current,rotary,world,False)[0]
            r1=kin.generic_ik.calculate(hi,point,normal,tangent,current,rotary,world,False)[0]
            np.testing.assert_allclose(j[:,i],(r1-r0)/(2*h),atol=3e-7,rtol=3e-5)


def test_batch_simple_translation_with_nonstandard_attachment():
    from sn_slicer.config import Component,Axis,Transform
    m=default_machine();m.axes[0].transforms=[Transform(kind='translate',vector=('q','0','q'))]
    m.components.append(Component(name='payload',parent='nozzle',origin=(3,2,1)))
    m.tool='payload';kin=Kinematics(m)
    rng=np.random.default_rng(25);q=rng.uniform(kin.minimum*.8,kin.maximum*.8,(80,len(kin.home)))
    points,normals=kin.part_poses(q)
    for p,n,joints in zip(points,normals,q):
        pose=kin.forward(joints);bed=pose.frames[m.bed]
        np.testing.assert_allclose(p,bed[:3,:3].T@(pose.tip-bed[:3,3]),atol=1e-10)
        np.testing.assert_allclose(n,bed[:3,:3].T@pose.up,atol=1e-10)


def test_worker_metrics_are_separate(tmp_path):
    from sn_slicer.performance import numeric_worker_call, merge_numeric_worker, geometry_worker_call
    p=Performance(tmp_path);token=_active.set(p)
    try:
        value, report=numeric_worker_call(lambda:inner(),True)
        assert value==1 and 'kinematics.inner' in report[1]
        merge_numeric_worker(report)
        worker=SimpleNamespace(settings=Settings(),directory=tmp_path,context={'chunk':'child'})
        assert geometry_worker_call(lambda:inner(),worker,'child')==1
        p.write()
        data=json.loads(p.path.read_text())
        assert data['parallel_numeric_completed']['seed_tasks']==1
        assert data['parallel_numeric_completed']['operations']['kinematics.inner']['calls']==1
        assert data['parallel_geometry_reports'][0]['operations']['kinematics.inner']['calls']==1
        assert not data['operations'] # no double-count of parallel work
    finally:_active.reset(token)


def test_numeric_worker_disabled_has_no_timing():
    from sn_slicer.performance import numeric_worker_call
    assert numeric_worker_call(lambda:inner(),False)==(1,None)
