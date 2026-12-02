"""General topology, heading and exact endpoint/sweep reuse checks."""
import numpy as np
from types import SimpleNamespace
from sn_slicer.config import default_machine, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.rotary_heading import turn_seeds, endpoint, fixed_world_translation_inverse
from sn_slicer.collision import CollisionWorld
from sn_slicer.math3d import transform_points


def test_non_circular_curved_turns_follow_actual_bed_axis_and_translate():
    machine=default_machine()
    k=Kinematics(machine);q=k.home.copy();n=np.array([0.,0.,1.]);s=Settings()
    p=k.forward(q); heading=p.frames[machine.bed][:3,:3].T@p.frames[machine.tool][:3,:3]@k.tool_tangent
    point=np.array([13.,7.,8.]); turns=[11.,-29.,34.,0.,-12.]
    assert fixed_world_translation_inverse(k.generic_ik) is not None
    for a in turns:
        r=np.deg2rad(a);t=np.array([[np.cos(r),-np.sin(r),0],[np.sin(r),np.cos(r),0],[0,0,1]])@heading
        seed,i,_=next(turn_seeds(k,n,t,q));assert abs(seed[i]-q[i]+a)<1e-7
        c=endpoint(k,point,n,t,seed,q,s,strict=True);assert c is not None
        assert c.position_error<1e-8 and c.orientation_error<1e-5 and c.tangent_error<1e-5
        assert np.linalg.norm(c.pose.up-n)<1e-9
        assert np.allclose(transform_points(c.pose.frames[machine.bed],point),c.pose.tip)
        if a==0:np.testing.assert_array_equal(seed,q)
        q=c.pose.q.copy();heading=t;point+=np.array([1.,-.4,0.])


def test_endpoint_cache_retains_contact_and_append_invalidation():
    k=Kinematics(default_machine());s=Settings();audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**kw:None)
    w=CollisionWorld(k,s,audit);q=k.home;pose=k.forward(q);contact=np.array([0.,0.,120.]);calls=[];check=w.check_pose
    def observed(*a,**kw):calls.append(kw.get('_sphere_prefix'));return check(*a,**kw)
    def append(c):w.centers.append(c);w.radii.append(.3);w._include_material(np.asarray([c]),np.asarray([.3]))
    w.check_pose=observed
    append(np.array([1000.,1000.,1000.]))
    assert w._check_swept_pose(pose,contact).clear
    assert w._check_swept_pose(pose,contact.copy()).clear and len(calls)==1
    assert w._check_swept_pose(pose,contact+1).clear and len(calls)==2
    part=np.linalg.inv(pose.frames[k.machine.bed])@pose.frames[k.machine.tool]
    append(transform_points(part,w.bounds[k.machine.tool].mean(axis=0)))
    assert not w._check_swept_pose(pose,contact).clear
    assert calls[-2:]==[1,None]
