import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit
from sn_slicer.config import Settings
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner
from test_geometric_priorities import wrist_machine


def test_cone_projection_matches_all_24_existing_enclosing_cylinders():
    from sn_slicer.material_collision import _cone_envelope_projection
    rng=np.random.default_rng(67109)
    directions=rng.normal(size=(257,7,3));offsets=rng.normal(size=(257,7))
    directions[0,:6]=np.r_[np.eye(3),-np.eye(3)]
    for radius,height in ((3.,12.),(.05,250.),(200.,.3)):
        lower=[];upper=[]
        # Scalar support of each complete circular cylinder, independently
        # retaining all 24 cylinders rather than selecting endpoint indices.
        for j in range(24):
            z0=-height+j*height/24;z1=-height+(j+1)*height/24
            radial=radius*(j+1)/24*np.linalg.norm(directions[...,:2],axis=-1)
            a=offsets+directions[...,2]*z0;b=offsets+directions[...,2]*z1
            lower.append(np.minimum(a,b)-radial);upper.append(np.maximum(a,b)+radial)
        lo,hi=_cone_envelope_projection(directions,offsets,radius,height)
        np.testing.assert_allclose(lo,np.min(lower,axis=0),atol=1e-12,rtol=1e-13)
        np.testing.assert_allclose(hi,np.max(upper,axis=0),atol=1e-12,rtol=1e-13)


@pytest.mark.parametrize('bed_angle',[0.,42.5])
def test_flat_bead_separation_removes_only_proxy_hit_and_keeps_real_collision(tmp_path,bed_angle):
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'bead','bead',np.zeros(3)),wrist_machine(),settings,audit)
        a=np.array([-3.,0.,40.]);b=np.array([3.,0.,40.])
        p.world.deposit_many([a],[b],height=.4,width=4.6)
        p.support.add(a,b,[0.,0.,1.],.4,4.6)
        q=p.kinematics.home.copy();q[4]=bed_angle
        bed=p.kinematics.forward(q).frames['bed'][:3,:3]
        q[:3]=bed@np.array([0.,0.,41.5]);pose=p.kinematics.forward(q)
        assert not p.world.has_material_geometry()
        assert not p.world.check_pose(pose).clear
        p.world.register_material_geometry(p.support)
        assert p.world.check_pose(pose).clear
        q[:3]=bed@np.array([0.,0.,39.8])
        assert not p.world.check_pose(p.kinematics.forward(q)).clear
        # A foreign sphere has no registered shape: never waive its collision.
        p.world.centers.append(np.array([0.,0.,41.5]));p.world.radii.append(1.)
        p.world._include_material(np.array([[0.,0.,41.5]]),np.array([1.]))
        assert not p.world.has_material_geometry()
        assert not p.world.check_pose(pose).clear
    finally:audit.close()


def test_tail_forecast_world_does_not_use_old_bead_proxies(tmp_path):
    from sn_slicer.layer_schedule import fork_world, forecast_only_world
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'bead','bead',np.zeros(3)),wrist_machine(),settings,audit)
        a=np.array([-3.,0.,40.]);b=np.array([3.,0.,40.])
        p.world.deposit_many([a],[b],height=.4,width=4.6)
        p.support.add(a,b,[0.,0.,1.],.4,4.6)
        q=p.kinematics.home.copy()
        bed=p.kinematics.forward(q).frames['bed'][:3,:3]
        q[:3]=bed@np.array([0.,0.,41.5]);pose=p.kinematics.forward(q)
        p.world.register_material_geometry(p.support)
        assert p.world.check_pose(pose).clear
        # A fork with hypothetical tail spheres loses the registered count and
        # its coarse old-material proxy rejects the pose; the live bead
        # certificate remains valid and the forecast-only fork checks only
        # the new material.
        future=fork_world(p.world);future.deposit_many([[20.,0.,40.]],[[21.,0.,40.]])
        assert not future.has_material_geometry()
        assert not future.check_pose(pose).clear
        forecast=forecast_only_world(p.world)
        assert not forecast.centers and forecast.material_geometry is None
        forecast.deposit_many([[20.,0.,40.]],[[21.,0.,40.]])
        assert forecast.check_pose(pose).clear
    finally:audit.close()


def test_planner_keeps_geometry_registration_only_for_complete_deposits(tmp_path):
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'bead','bead',np.zeros(3)),wrist_machine(),settings,audit)
        points=np.array([[0.,0.,40.],[1.,0.,40.]])
        p._deposit_trace(points,np.tile([0.,0.,1.],(2,1)),.4,.45,True)
        assert p.world.has_material_geometry() and p.world.material_geometry is p.support
        with pytest.raises(ValueError):p.world.register_material_geometry(p.support.frozen())
        p.support.bulk_loading=True
        assert not p.world.has_material_geometry()
        p.support.finish_bulk_load()
        assert p.world.has_material_geometry()
        p.world.deposit_many([[20.,0.,40.]],[[21.,0.,40.]])
        p._deposit_trace(points+2,np.tile([0.,0.,1.],(2,1)),.4,.45,True)
        assert not p.world.has_material_geometry()
    finally:audit.close()


@pytest.mark.parametrize('shape',['cone','cylinder','sphere','box'])
def test_separating_planes_cannot_certify_overlapping_solids_in_rotated_frames(tmp_path,shape):
    from sn_slicer.material_collision import bead_separated
    from sn_slicer.math3d import transform_points
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        machine=wrist_machine();tool=next(c for c in machine.components if c.name==machine.tool)
        tool.geometry=tool.geometry.model_copy(update=dict(kind=shape,radius=3.,height=12.,size=(4.,4.,8.)))
        p=Planner(Document(trimesh.creation.box(),'intersection','intersection',np.zeros(3)),machine,settings,audit)
        for angle in (0.,42.5,-73.):
            q=p.kinematics.home.copy();q[:3]=[0.,0.,40.];q[4]=angle;q[6:9]=[angle*.7,angle*.3,-angle*.5]
            pose=p.kinematics.forward(q);matrix=np.linalg.inv(pose.frames[machine.bed])@pose.frames[machine.tool]
            inside=np.asarray(tool.geometry.offset,dtype=float).copy()
            if shape=='cone':inside[2]-=6.
            point=transform_points(matrix,inside)
            # Construct a bead containing this analytically interior tool point.
            up=np.array([0.,0.,1.]);tangent=np.array([1.,0.,0.])
            p.support.add(point-.2*tangent+.1*up,point+.2*tangent+.1*up,up,.2,.4)
            assert not bead_separated(p.world,tool,pose,p.support)
    finally:audit.close()


@pytest.mark.parametrize('foreign',[False,True])
def test_bulk_prefix_restore_registers_only_complete_material_geometry(tmp_path,foreign):
    from types import SimpleNamespace
    from sn_slicer.planner import Instruction
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'restore','restore',np.zeros(3)),wrist_machine(),settings,audit)
        if foreign:p.world.deposit_many([[20.,0.,40.]],[[21.,0.,40.]])
        q=p.kinematics.home.copy();q[:3]=[1.,0.,40.]
        point=p.kinematics.part_poses(q[None,:])[0][0]
        command=Instruction('extrude',q.tolist(),point.tolist(),[0.,0.,1.],10.,extrusion=.1,bead_height=.4)
        resume=SimpleNamespace(instructions=[command],beads={0:(.4,.45)},checkpoint={'fallbacks':0})
        p._restore_prefix(resume)
        assert p.support.beads and not p.support.bulk_loading
        assert p.world.has_material_geometry()==(not foreign)
    finally:audit.close()
