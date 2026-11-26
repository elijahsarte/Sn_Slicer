"""General invariants for hierarchical search and bounded speculative work."""
import json
from pathlib import Path
from types import SimpleNamespace
from threading import Event
import numpy as np
import pytest
from sn_slicer.config import Machine,Settings,default_machine,Transform,Axis
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld
from sn_slicer.search_frontier import JointSectorFrontier,DirectionSectorFrontier,extrapolated_branch
from sn_slicer.normal_clearance import rigid_tool_normal_obstruction,rigid_tool_boxes
from sn_slicer.isolated_motion import check_speculative_opportunity,MotionReuseDeclined
from sn_slicer.math3d import transform_points,angle

FIX=Path(__file__).parent/'Examples/fixtures/stress04_failure_v100.json'
F=json.loads(FIX.read_text())

def audit():return SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**kw:None)

def actual_machine():return Machine.model_validate(F['machine'])


def test_rigid_attachment_proof_independent_of_names_and_dynamic_axes():
    m=actual_machine()
    arm=next(c for c in m.components if c.name=='arm');arm.name='housing'
    for c in m.components:
        if c.parent=='arm':c.parent='housing'
    for a in m.axes:
        if a.component=='arm':a.component='housing'
    k=Kinematics(m);s=Settings.model_validate(F['settings']);w=CollisionWorld(k,s,audit());seg=F['segment']
    assert rigid_tool_normal_obstruction(k,w,seg['point'],seg['normal'],s.orientation_tolerance)['pair']==('bed','housing')
    assert rigid_tool_normal_obstruction(k,w,seg['point'],[0.,0.,1.],s.orientation_tolerance) is None
    assert rigid_tool_normal_obstruction(k,w,np.array(seg['point'])+[500,0,0],seg['normal'],s.orientation_tolerance) is None
    arm.ignore_collisions_with.append('bed')
    assert rigid_tool_normal_obstruction(k,w,seg['point'],seg['normal'],s.orientation_tolerance) is None
    # Independently moving tool relative to housing invalidates rigidity.
    m=actual_machine();a=m.axes[-1].model_copy(update={'name':'independent_head','component':m.tool});m.axes.append(a)
    k=Kinematics(m);w=CollisionWorld(k,s,audit())
    assert not rigid_tool_boxes(k,w)


def test_rigid_cone_bound_includes_tcp_offset_ball():
    m=actual_machine();s=Settings.model_validate(F['settings']);k=Kinematics(m);w=CollisionWorld(k,s,audit())
    # Place the sphere almost tangent to the bed's upper face; a legal TCP
    # lift can avoid overlap, so this deliberately inconclusive case survives.
    z=26.+9.075+.075-s.position_tolerance/2
    assert rigid_tool_normal_obstruction(k,w,[0.,0.,z],[0.,0.,-1.],0.) is None


def test_direction_frontier_checkpoint_roundtrip_and_conservative_grouping():
    values=np.array([-.9,-.8,-.7,-.6,-.1,.2,.4,.7,.8])
    certificate=lambda lo,hi:hi<-.5
    front=DirectionSectorFrontier(values,certificate)
    first=next(front);saved=json.loads(json.dumps(front.snapshot()))
    continued=list(front);restored=list(DirectionSectorFrontier(values,certificate,saved))
    assert restored==continued
    complete=[first]+continued
    assert [i for lo,hi,ok in complete if ok for i in range(lo,hi)]==[4,5,6,7,8]
    assert front.pruned==4
    assert front.bounds<2*len(values)-1


def test_joint_frontier_serializes_exact_order_and_rejects_certified_box():
    m=default_machine();k=Kinematics(m);q=k.home.copy();n=np.array([0.,0.,1.]);t=np.array([0.,1.,0.])
    first=JointSectorFrontier(k,q,n,t,3.)
    assert first.next_seed() is not None
    state=json.loads(json.dumps(first.snapshot()));second=JointSectorFrontier(k,q,n,t,3.,state=state)
    for _ in range(8):np.testing.assert_array_equal(first.next_seed(),second.next_seed())
    assert first.snapshot()==second.snapshot()
    for a in m.axes[3:]:a.minimum=-1.;a.maximum=1.
    small=Kinematics(m);blocked=JointSectorFrontier(small,small.home,-n,t,3.)
    assert blocked.next_seed() is None and blocked.pruned==1


def test_unproved_nonlinear_rotation_never_rejects_a_joint_sector():
    m=default_machine();m.axes[3].transforms=[Transform(vector=('1','q/100','0'),amount='q')]
    k=Kinematics(m);f=JointSectorFrontier(k,k.home,[0.,0.,-1.],[0.,1.,0.],1.)
    assert f.next_seed() is not None and f.pruned==0


def test_branch_prediction_clips_and_rejects_cross_chunk_or_reverse_motion():
    def ins(q,p,chunk='c'):return SimpleNamespace(kind='extrude',joints=q,point=p,chunk=chunk,layer=2,role='wall',mode='rotary')
    a=ins([0.,0.],[0.,0.,0.]);b=ins([1.,2.],[1.,0.,0.]);q=np.array(b.joints)
    np.testing.assert_array_equal(extrapolated_branch([a,b],q,[2.,0.,0.],[-10.,-10.],[1.5,10.]),[1.5,4.])
    assert extrapolated_branch([a,b],q,[0.,0.,0.],[-10.,-10.],[10.,10.]) is None
    assert extrapolated_branch([a,ins(b.joints,b.point,'d')],q,[2.,0.,0.],[-10.,-10.],[10.,10.]) is None


def test_short_probe_yields_before_other_sectors_and_retains_full_fallback(monkeypatch):
    k=Kinematics(actual_machine());q=k.home.copy();p=k.forward(q);b=p.frames[k.machine.bed]
    goal=transform_points(np.linalg.inv(b),p.tip)+[1.,0.,0.];n=b[:3,:3].T@p.up;t=b[:3,:3].T@p.frames[k.machine.tool][:3,:3]@k.tool_tangent
    branch=q.copy();branch[0]+=1.;s=Settings(ik_evaluations=80,ik_seeds=8)
    calls=[];original=k._solve_seed
    def record(*args,**kw):calls.append(args[4].ik_evaluations);return original(*args,**kw)
    monkeypatch.setattr(k,'_solve_seed',record)
    gen=k.prioritized_numeric_probes(goal,n,t,q,s,audit(),False,branch)
    candidate=next(gen)
    assert candidate.position_error<1e-8 and candidate.score[:3]==(0.,0.,0.)
    assert not calls # exact affine branch needed no numerical iteration
    gen.close()
    # The original complete numerical pool remains callable after declining
    # the optional proposal, with its full per-seed budget.
    result=k.solve(goal,n,t,q,s,audit(),broad=True,force_numeric=True)
    assert result and calls and set(calls)=={80}


def test_speculation_declines_when_real_geometry_is_waiting():
    backlog=Event();check_speculative_opportunity(backlog)
    backlog.set()
    with pytest.raises(MotionReuseDeclined,match='Unassigned geometry') as e:check_speculative_opportunity(backlog)
    assert e.value.code=='MOTION_REUSE_DECLINED'
    backlog.clear();check_speculative_opportunity(backlog)


def test_frontiers_reject_changed_input_and_delay_child_evaluation():
    d=DirectionSectorFrontier([0.,.2,.4],lambda lo,hi:False);next(d);state=d.snapshot()
    with pytest.raises(ValueError,match='inputs changed'):DirectionSectorFrontier([0.,.3,.4],lambda lo,hi:False,state)
    k=Kinematics(default_machine());f=JointSectorFrontier(k,k.home,[0.,0.,1.],[0.,1.,0.],3.)
    assert f.examined==1;assert f.next_seed() is not None;assert f.examined==1
    state=f.snapshot()
    with pytest.raises(ValueError,match='inputs changed'):JointSectorFrontier(k,k.home,[0.,1.,0.],[0.,1.,0.],3.,state=state)
    assert f.next_seed() is not None and f.examined==3


def test_adaptive_probes_use_progressive_budget_and_preserve_full_fallback(monkeypatch):
    k=Kinematics(actual_machine());q=k.home.copy();q[-1]=25.;s=Settings(ik_evaluations=80,ik_seeds=8)
    branch=q.copy();branch[-1]=30.;calls=[]
    monkeypatch.setattr(k.generic_ik,'affine_continuation',lambda *a,**kw:None)
    def seed(*a,**kw):calls.append(a[4].ik_evaluations);return None
    monkeypatch.setattr(k,'_solve_seed',seed)
    assert not list(k.prioritized_numeric_probes([0.,0.,30.],[0.,0.,1.],[0.,1.,0.],q,s,audit(),False,branch))
    assert calls==[10,22]
    calls.clear()
    k.solve([0.,0.,30.],[0.,0.,1.],[0.,1.,0.],q,s,audit(),broad=True,force_numeric=True)
    assert len(calls)>0 and set(calls)=={80}
