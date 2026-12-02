"""General upright bed orientation basins and projected-heading invariants."""
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from scipy.spatial.transform import Rotation
from sn_slicer.config import Machine, Settings, Axis, Transform, Component
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import angle, unit
from sn_slicer.rotary_heading import turn_seeds, endpoint


def machine():
    return Machine.model_validate_json((Path(__file__).parent/'fixtures/recorded_eight_axis_machine_v23.json').read_text())


def test_upright_arrival_projects_inclined_source_chord():
    k=Kinematics(machine());s=Settings();n=np.array([0.,1.,0.]);t=unit([0.,.8,-.6]);p=np.array([8.,10.,55.])
    c=k.generic_ik.rotary_orientation_continuation(p,n,t,k.home,s,rotary=True,upright=True)
    assert c is not None and c.score[:3]==(0.,0.,0.)
    assert c.orientation_error<1e-5 and c.tangent_error<1e-5
    assert angle(t,n)<45. # raw chord cannot be the perpendicular tool heading


def test_tilted_bed_turns_about_its_transformed_axis_with_head_held():
    k=Kinematics(machine());s=Settings();q=k.home.copy();q[3]=90.
    n=np.array([0.,1.,0.]);t=np.array([0.,0.,-1.]);point=np.array([8.,10.,55.])
    # A=90 maps the subsequent B axis onto world vertical. No head tilts.
    for degrees in (11.,-23.,35.):
        t=Rotation.from_rotvec(np.deg2rad(degrees)*n).apply(t)
        seed,i,_=next(turn_seeds(k,n,t,q));assert i==4
        c=endpoint(k,point,n,t,seed,q,s,strict=True)
        assert c is not None and c.score[:3]==(0.,0.,0.)
        np.testing.assert_allclose(c.pose.q[6:],q[6:],atol=1e-12)
        np.testing.assert_allclose(c.pose.up,[0,0,1],atol=1e-12)
        assert abs(c.pose.q[4]-q[4]+degrees)<1e-7
        q=c.pose.q.copy()


def test_independent_seed_preserves_unrelated_axis_and_fallback():
    m=machine();m.components.append(Component(name='unrelated'))
    m.axes.append(Axis(name='other',component='unrelated',minimum=-100,maximum=100,transforms=[Transform(vector=('0','0','1'))]))
    k=Kinematics(m);q=k.home.copy();q[3]=45;q[-1]=37.
    a=NS(checkpoint=lambda:None);s=Settings();p=np.array([8.,10.,55.]);n=np.array([0.,1.,0.]);t=np.array([0.,0.,-1.])
    cs=list(k.generic_ik.upright_arrival_candidates(p,n,t,q,s,a,rotary=True))
    assert cs and all(c.pose.q[-1]==37. for c in cs)
    # No family can be certified when the physical solver finds no pose.
    # A caller must retain the remaining ordinary route families.
    k.generic_ik.rotary_orientation_continuation=lambda *a,**kw:None
    assert not list(k.generic_ik.upright_arrival_candidates(p,n,t,q,s,a,rotary=True))


def test_short_range_pitch_is_not_required_to_have_a_full_winding():
    m=machine();m.axes[4].minimum=-8.;m.axes[4].maximum=8.;m.axes[4].transforms[0].amount='-2*q'
    k=Kinematics(m);q=k.home.copy();q[3]=90.
    n=np.array([0.,1.,0.]);t=np.array([0.,0.,-1.]);p=np.array([8.,10.,55.]);s=Settings()
    t=Rotation.from_rotvec(np.deg2rad(12.)*n).apply(t)
    seed,i,_=next(turn_seeds(k,n,t,q,arrival=True));assert i==4 and abs(seed[i]-6.)<1e-9
    c=endpoint(k,p,n,t,seed,q,s,strict=True);assert c and c.score[:3]==(0.,0.,0.)
    impossible=Rotation.from_rotvec(np.deg2rad(30.)*n).apply([0.,0.,-1.])
    assert not list(turn_seeds(k,n,impossible,q,arrival=True))


def test_tilted_rotary_continuation_exposes_upright_and_held_alternatives():
    k=Kinematics(machine());q=k.home.copy();q[3]=85.;q[6]=-5.
    n=np.array([0.,1.,0.]);t=np.array([0.,0.,-1.]);p=np.array([8.,10.,55.]);s=Settings()
    a=NS(checkpoint=lambda:None,emit=lambda *a,**kw:None)
    cs=k.solve(p,n,t,q,s,a,rotary=True)
    assert cs and cs[0].score[:3]==(0.,0.,0.)
    assert np.allclose(cs[0].pose.up,[0,0,1])
    assert any(c.score[1]>0. and np.allclose(c.pose.q[3:],q[3:]) for c in cs[1:])
