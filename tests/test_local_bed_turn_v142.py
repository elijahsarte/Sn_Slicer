"""Local upright turning: actual transform graph, no gear-specific policy."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sn_slicer.config import Machine, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import unit
from sn_slicer.rotary_heading import local_bed_turn_candidates, endpoint
from sn_slicer.position_budget import position_budget, scaled_position_tolerance

FIX=Path(__file__).parent/'Examples/fixtures/recorded_gear_timeout_v142.json'
D=json.loads(FIX.read_text())

def machine():return Machine.model_validate(D['machine'])

def local_planner(k,s,q,start,n):
    p=NS(kinematics=k,settings=s,q=np.array(q),current_point=np.array(start),_target_start_normal=np.array(n))
    def direct(c,target):
        u=np.linspace(0,1,5);x,_=k.part_poses(p.q+u[:,None]*(c.pose.q-p.q));L=np.linalg.norm(target-p.current_point)
        expected=p.current_point+u[:,None]*(target-p.current_point)
        return np.linalg.norm(x-expected,axis=1).max()<=scaled_position_tolerance(s,L)+1e-10 and .95<=np.linalg.norm(np.diff(x,axis=0),axis=1).sum()/L<=1.05
    p._candidate_direct_interpolation_ok=direct
    return p

@pytest.mark.parametrize('tilt,scale,expected',[(90.,1.,4),(89.8,1.,4),(-90.,-2.,4),(0.,1.,5)])
def test_multi_edge_fixed_world_axis(tilt,scale,expected):
    m=machine();m.axes[4].transforms[0].amount=f'{scale}*q';m.axes[expected].name='arbitrary_label'
    k=Kinematics(m);s=Settings();q=k.home.copy();q[3]=tilt
    b=k.forward(q);n=b.frames[m.bed][:3,:3].T@b.up;h=b.frames[m.bed][:3,:3].T@b.frames[m.tool][:3,:3]@k.tool_tangent
    start=np.array([8.,10.,55.]);c0=endpoint(k,start,n,h,q,q,s,strict=True);assert c0
    p=local_planner(k,s,c0.pose.q,start,n)
    # Short turns produce a real joint-linear trace within the configured
    # 0.5% position budget. Deliberately vary the nominal field normals.
    for deg in (.25,-.4,.35):
        h=Rotation.from_rotvec(np.deg2rad(deg)*n).apply(h);nn=unit(n+.001*h);target=p.current_point+.5*h
        cs=list(local_bed_turn_candidates(p,target,nn,h));assert cs
        c=cs[0];changed=np.flatnonzero(k.rotary&(abs(c.pose.q-p.q)>1e-7));assert changed.tolist()==[expected]
        assert c.orientation_error<=s.orientation_tolerance and c.tangent_error<=s.orientation_tolerance
        u=np.linspace(0,1,17)
        for q1 in p.q+u[:,None]*(c.pose.q-p.q):np.testing.assert_allclose(k.forward(q1).up,[0,0,1],atol=1e-8)
        assert p._candidate_direct_interpolation_ok(c,target)
        p.q=c.pose.q;p.current_point=target;p._target_start_normal=nn


def test_no_turn_is_invented_and_limits_are_retained():
    k=Kinematics(machine());s=Settings();q=k.home.copy();q[3]=90.;q[4]=k.minimum[4]
    b=k.forward(q);n=b.frames[k.machine.bed][:3,:3].T@b.up;h=b.frames[k.machine.bed][:3,:3].T@b.frames[k.machine.tool][:3,:3]@k.tool_tangent
    start=np.array([8.,10.,55.]);p=local_planner(k,s,endpoint(k,start,n,h,q,q,s,strict=True).pose.q,start,n)
    assert not list(local_bed_turn_candidates(p,start+.5*h,n,h))
    t=Rotation.from_rotvec(np.deg2rad(8.)*n).apply(h)
    assert not list(local_bed_turn_candidates(p,start+.5*t,n,t))
    # A materially different local build normal requires a different motion
    # family, not an unconditional fixed-axis command.
    assert not list(local_bed_turn_candidates(p,start+.5*t,unit(n+.5*t),t))
