"""Latest v141 failure and actual mapped wall coordinates, not an old run."""
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import nullcontext
import json
import numpy as np
from sn_slicer.audit import PlanningError
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import unit
from sn_slicer.deposition_recovery import try_upright_segment,TrialAudit
from sn_slicer.rotary_heading import local_bed_turn_candidates
from sn_slicer.position_budget import scaled_position_tolerance

D=json.loads((Path(__file__).parent/'fixtures/recorded_gear_timeout_v142.json').read_text())

def test_recorded_timeout_discards_private_trial_and_returns_to_ordinary_planner(monkeypatch):
    import sn_slicer.deposition_recovery as r
    import sn_slicer.upright_reframe as u
    from sn_slicer.routing import ArrivalSearch
    assert D['failure']['context']['point']==136 and "'EdgeTrial' object has no attribute 'audit'" in D['failure']['error']
    k=Kinematics(Machine.model_validate(D['machine']));s=Settings.model_validate(D['settings']).model_copy(update={'record_state':False})
    prior=D['last_instructions'][-1]['instruction'];edge=D['next_source_edge'];start=np.array(edge['start']);end=(start+np.array(edge['end']))/2
    n0=np.array(edge['normal_start']);n=unit(n0+np.array(edge['normal_end']));t=unit(end-start);q=np.array(prior['joints'])
    assert np.linalg.norm(k.forward(q).up-[0,0,1])>.01
    class Audit:
        def __init__(self):self.events=[];self.settings=s
        def optional_search_deadline(self,*a):return nullcontext()
        def checkpoint(self):pass
        def emit(self,*a,**kw):self.events.append((a,kw))
    audit=Audit();world=NS(check_pose=lambda *a:NS(clear=True),travel_contact=lambda *a:None)
    p=NS(q=q.copy(),current_point=start.copy(),kinematics=k,settings=s,audit=audit,_field_active=True,_path_beads=[1],_actual_point=lambda:start,_target_start_normal=n0,_context=D['failure']['context'],_path_index=878,world=world,plan=NS(stats={},instructions=['accepted']),support=NS(beads=['prefix']))
    # Isolate the actual timeout handler from unavailable chronological
    # material reconstruction. Real failure coordinates, actual machine FK,
    # actual TrialAudit.reject; the timeout itself is injected deterministically.
    monkeypatch.setattr(r,'_eligible',lambda *a:True)
    monkeypatch.setattr(u,'upright_equivalents',lambda *a,**kw:iter([NS(pose=NS(q=q.copy()))]))
    monkeypatch.setattr(ArrivalSearch,'quick',lambda *a:[q.copy()])
    class Trial:
        b=1;n=1
        def __init__(self,p):
            a=TrialAudit(p.audit)
            def timeout(*a):raise PlanningError('SEGMENT_TIME_LIMIT','Slicing timed out because this segment took too long.')
            self.planner=NS(q=q.copy(),settings=s,current_point=start.copy(),support=NS(beads=['prefix']),plan=NS(instructions=['accepted']),audit=a,_actual_point=lambda:start,_commit_arrival=lambda *a:None,print_segment=timeout)
        def commit(self):raise AssertionError('A timed-out trial must never commit')
    monkeypatch.setattr(r,'EdgeTrial',Trial)
    assert not try_upright_segment(p,end,n,t,True,.0046,0)
    assert p.plan.instructions==['accepted'] and p.support.beads==['prefix']
    np.testing.assert_array_equal(p.q,q);np.testing.assert_array_equal(p.current_point,start)
    assert audit.events[-1][0][0]=='edge_recovery_trial_rejected' and audit.events[-1][1]['data']['code']=='SEGMENT_TIME_LIMIT'


def test_actual_prepared_gear_wall_three_consecutive_pitch_turns():
    from sn_slicer.collision import CollisionWorld
    k=Kinematics(Machine.model_validate(D['machine']));s=Settings.model_validate(D['settings']);r=D['recorded_pitch_path']
    pts,n,t=map(np.asarray,(r['points'],r['normals'],r['tangents']));q=np.array(r['initial_q']);a=NS(checkpoint=lambda:None,emit=lambda *a,**k:None);w=CollisionWorld(k,s,a)
    p=NS(q=q.copy(),current_point=pts[0],_target_start_normal=n[0],kinematics=k,settings=s)
    def direct(c,target):
        u=np.linspace(0,1,9);x,_=k.part_poses(p.q+u[:,None]*(c.pose.q-p.q));L=np.linalg.norm(target-p.current_point)
        return np.linalg.norm(x-(p.current_point+u[:,None]*(target-p.current_point)),axis=1).max()<=scaled_position_tolerance(s,L)+1e-10 and .95<=np.linalg.norm(np.diff(x,axis=0),axis=1).sum()/L<=1.05
    p._candidate_direct_interpolation_ok=direct
    for i in range(3):
        cs=list(local_bed_turn_candidates(p,pts[i+1],n[i+1],t[i]));assert cs
        c=cs[0];np.testing.assert_allclose(c.pose.q,r['candidate_qs'][i],atol=1e-7)
        assert np.flatnonzero(k.rotary&(abs(c.pose.q-p.q)>1e-7)).tolist()==[4]
        np.testing.assert_allclose(c.pose.up,[0,0,1],atol=1e-9)
        assert w.sweep(p.q,c.pose.q,np.array([pts[i],pts[i+1]])).clear
        p.q=c.pose.q;p.current_point=pts[i+1];p._target_start_normal=n[i+1]


def test_recorded_curved_wall_uses_actual_bed_axis_without_head_motion():
    r=D['recorded_curved_path'];assert r['classifier_curved'] and all(r['source_rotary_flags'])
    k=Kinematics(Machine.model_validate(D['machine']));s=Settings.model_validate(D['settings']);pts,n,t=map(np.asarray,(r['points'],r['normals'],r['tangents']));p=NS(q=np.array(r['initial_q']),current_point=pts[0],_target_start_normal=n[0],kinematics=k,settings=s)
    def direct(c,target):
        u=np.linspace(0,1,9);x,_=k.part_poses(p.q+u[:,None]*(c.pose.q-p.q));L=np.linalg.norm(target-p.current_point)
        return np.linalg.norm(x-(p.current_point+u[:,None]*(target-p.current_point)),axis=1).max()<=scaled_position_tolerance(s,L)+1e-10 and .95<=np.linalg.norm(np.diff(x,axis=0),axis=1).sum()/L<=1.05
    p._candidate_direct_interpolation_ok=direct
    for i in range(3):
        c=next(local_bed_turn_candidates(p,pts[i+1],n[i+1],t[i]));changed=np.flatnonzero(k.rotary&(abs(c.pose.q-p.q)>1e-7));assert changed.tolist()==[5]
        np.testing.assert_allclose(c.pose.up,[0,0,1],atol=1e-9)
        p.q=c.pose.q;p.current_point=pts[i+1];p._target_start_normal=n[i+1]


import pytest

@pytest.mark.parametrize("path_key",["recorded_pitch_path","recorded_curved_path"])
def test_actual_planner_emits_single_bed_axis_rotary_deposition(tmp_path,path_key):
    import os,subprocess,sys
    script=Path(__file__).with_name('physical_bed_turn_v142.py')
    result=subprocess.run([sys.executable,str(script),str(tmp_path),path_key],env={**os.environ,'PYTHONPATH':str(script.parents[2]),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'PHYSICAL PITCH COMMANDS VERIFIED' in result.stdout
