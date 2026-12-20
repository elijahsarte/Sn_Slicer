import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from sn_slicer.audit import Audit
from sn_slicer.collision import CollisionWorld
from sn_slicer.config import Settings,default_machine,Geometry
from sn_slicer.geometry import Document
from sn_slicer.kinematics import Kinematics
from sn_slicer.planner import Planner
from sn_slicer.support import MaterialSupport
from sn_slicer.math3d import PATH_POSITION_EPSILON,transform_points


def ordered(points,radii):
    rows=np.c_[points,radii]
    return rows[np.lexsort(rows.T[::-1])]


def test_kd_forest_matches_single_tree_with_duplicates_boundaries_and_tail(tmp_path):
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        world=CollisionWorld(Kinematics(default_machine()),settings,audit)
        rng=np.random.default_rng(426);points=rng.normal(size=(5000,3));radii=rng.uniform(.05,.6,len(points))
        points[:2]=[1,0,0]
        for total in (1,17,127,128,129,255,257,600,1023,4097,5000):
            before=len(world.centers);world.centers.extend(points[before:total]);world.radii.extend(radii[before:total])
            single=cKDTree(points[:total])
            queries=[(np.zeros(3),1.),(points[0],0.)]+[(rng.normal(size=3),float(rng.uniform(.1,3))) for _ in range(20)]
            for center,radius in queries:
                p,r=world._nearby(center,radius);indices=single.query_ball_point(center,radius)
                np.testing.assert_array_equal(ordered(p,r),ordered(points[indices],radii[indices]))
            assert sum(len(block[0]) for block in world._index_blocks.values())==world._indexed
            assert len(world._index_blocks)<=total.bit_length()
        assert world.index_build_points<=len(points)*len(points).bit_length()
    finally:audit.close()


def test_batched_ball_union_matches_single_tree_and_retains_pending_tail(tmp_path):
    audit=Audit(Settings(record_state=False),tmp_path)
    try:
        world=CollisionWorld(Kinematics(default_machine()),audit.settings,audit)
        rng=np.random.default_rng(715);points=rng.normal(size=(1001,3));radii=rng.uniform(.05,.5,len(points))
        for total in (0,31,257,1001):
            before=len(world.centers);world.centers.extend(points[before:total]);world.radii.extend(radii[before:total])
            centers=rng.normal(size=(7,3));radius=np.linspace(.3,1.1,7)
            actual,actual_r=world._nearby_many(centers,radius)
            mask=np.any(np.linalg.norm(points[:total,None,:]-centers[None,:,:],axis=2)<=radius,axis=1)
            np.testing.assert_array_equal(ordered(actual,actual_r),ordered(points[:total][mask],radii[:total][mask]))
    finally:audit.close()


@pytest.mark.parametrize('angles',[(0.,0.,0.),(42.5,-73.,117.)])
def test_slab_ball_cover_keeps_every_sphere_touching_rotated_component_box(tmp_path,angles):
    audit=Audit(Settings(record_state=False),tmp_path)
    try:
        world=CollisionWorld(Kinematics(default_machine()),audit.settings,audit)
        rng=np.random.default_rng(716);center=np.array([3.,-2.,5.]);axes=Rotation.from_euler('XYZ',angles,degrees=True).as_matrix()
        half=np.array([2.,1.,20.]);local=rng.uniform(-25,25,(6000,3))
        local[:1000]=rng.uniform(-1,1,(1000,3))*(half+.5)
        points=local@axes.T+center;radii=rng.uniform(.05,.5,len(points))
        world.centers.extend(points);world.radii.extend(radii);world.maximum_bead_radius=float(radii.max())
        actual,actual_r=world._component_nearby(center,axes,half)
        # Independent exact sphere/AABB intersection in box coordinates.
        distance=np.linalg.norm(np.maximum(abs(local)-half,0.),axis=1)
        hits=np.flatnonzero(distance<=radii+world.machine.clearance)
        tree=cKDTree(actual);nearest=tree.query(points[hits])[0]
        assert len(hits)>100 and np.all(nearest==0.)
        previous,_=world._nearby(center,np.linalg.norm(half)+world.maximum_bead_radius+world.machine.clearance)
        assert len(actual)<len(previous)
    finally:audit.close()


def test_pose_collision_decisions_match_original_enclosing_ball_queries(tmp_path,monkeypatch):
    audit=Audit(Settings(record_state=False),tmp_path)
    try:
        kin=Kinematics(default_machine());world=CollisionWorld(kin,audit.settings,audit)
        rng=np.random.default_rng(717);points=rng.uniform([-12,-12,0.],[12,12,55.],(5000,3))
        radii=rng.uniform(.05,.4,len(points));world.centers.extend(points);world.radii.extend(radii)
        world._include_material(points,radii)
        refined=world._shape_nearby;outcomes=set()
        for i in range(100):
            q=kin.home.copy();q[:3]=rng.uniform([-20,-20,5.],[20,20,80.]);q[3:6]=rng.uniform(kin.minimum[3:6]*.8,kin.maximum[3:6]*.8)
            pose=kin.forward(q);contact=None if i%2 else pose.frames['bed'][:3,:3].T@pose.tip
            monkeypatch.setattr(world,'_shape_nearby',refined);actual=world.check_pose(pose,contact)
            monkeypatch.setattr(world,'_shape_nearby',lambda geometry,frame,bounds,extra=0.:world._nearby(transform_points(frame,bounds.mean(axis=0)),np.linalg.norm((bounds[1]-bounds[0])/2)+world.maximum_bead_radius+world.machine.clearance+extra))
            original=world.check_pose(pose,contact)
            assert actual==original;outcomes.add(actual.clear)
        assert outcomes=={True,False}
    finally:audit.close()


@pytest.mark.parametrize('kind',['sphere','cylinder','cone'])
def test_primitive_cover_retains_all_signed_shape_sphere_contacts(tmp_path,kind):
    from sn_slicer.collision import signed_shape_distance
    from sn_slicer.geometry import geometry_mesh
    audit=Audit(Settings(record_state=False),tmp_path)
    try:
        world=CollisionWorld(Kinematics(default_machine()),audit.settings,audit)
        geometry=Geometry(kind=kind,radius=3.,height=20.,offset=(.2,-.3,1.2))
        bounds=geometry_mesh(geometry).bounds
        frame=np.eye(4);frame[:3,:3]=Rotation.from_euler('XYZ',[42.5,-23.,137.],degrees=True).as_matrix();frame[:3,3]=[7.,-5.,11.]
        rng=np.random.default_rng(718);local=rng.uniform([-7,-7,-24.],[7,7,24.],(12000,3))
        points=transform_points(frame,local);radii=rng.uniform(.05,.5,len(points))
        world.centers.extend(points);world.radii.extend(radii);world.maximum_bead_radius=float(radii.max())
        for margin in (0.,2.):
            actual,_=world._shape_nearby(geometry,frame,bounds,margin)
            distance=signed_shape_distance(local,geometry,bounds)
            expected=points[distance<=radii+world.machine.clearance+margin]
            assert len(expected)>10
            assert np.all(cKDTree(actual).query(expected)[0]==0.)
    finally:audit.close()


@pytest.mark.parametrize('angles',[(0.,0.,0.),(20.,-30.,70.)])
def test_affine_support_union_matches_dense_boxes_and_keeps_collision_spheres(tmp_path,angles):
    settings=Settings(layer_height=.2,line_width=.3,record_state=False,visual_enabled=False,record_replay=False)
    machine=default_machine();mesh=trimesh.creation.box([2,2,.4]);document=Document(mesh,'support','test',np.zeros(3))
    audits=[Audit(settings,tmp_path),Audit(settings,tmp_path)]
    try:
        planners=[Planner(document,machine,settings,a) for a in audits]
        kin=planners[0].kinematics
        q0=kin.home.copy();q0[:3]=[0,0,10];q0[3:]=angles
        q1=q0.copy();q1[:3]+=[5,2,0]
        points,normals=kin.part_poses(q0+np.linspace(0,1,121)[:,None]*(q1-q0))
        for p,coalesce in zip(planners,(False,True)):
            p.support=MaterialSupport(settings,None)
            p._deposit_trace(points,normals,.2,.3,coalesce)
        assert len(planners[1].support.beads)==1
        np.testing.assert_array_equal(planners[0].world.centers,planners[1].world.centers)
        np.testing.assert_array_equal(planners[0].world.radii,planners[1].world.radii)
        rng=np.random.default_rng(445);u=rng.uniform(-.1,1.1,5000)
        probes=points[0]+u[:,None]*(points[-1]-points[0])+normals[0]*.2+rng.normal(scale=.2,size=(len(u),3))
        ups=np.tile(normals[0],(len(u),1))
        a=planners[0].support.contacts(probes,ups,.2);b=planners[1].support.contacts(probes,ups,.2)
        assert a.any() and not a.all()
        np.testing.assert_array_equal(a,b)
        planners[1].q=q0
        assert planners[1]._affine_deposition(q1)
        q1[3]+=.1
        assert not planners[1]._affine_deposition(q1)
    finally:
        for a in audits:a.close()


@pytest.mark.parametrize("origin,span,samples,affine,resolved", [
    (0., 2., 5, True, True),
    (0., 2., 17, True, True),
    # Rounding at x=1 puts only one of four equal intervals above epsilon.
    (1., 4., 5, True, True),
    (0., .5, 5, True, False),
    (0., 2., 5, False, False),
])
def test_trace_resolution_and_material_extent(tmp_path, origin, span, samples, affine, resolved):
    settings = Settings(record_state=False)
    audit = Audit(settings, tmp_path)
    try:
        p = Planner(Document(trimesh.creation.box(), 'tiny', 'test', np.zeros(3)),
                    default_machine(), settings, audit)
        x = origin + np.linspace(0, span * PATH_POSITION_EPSILON, samples)
        points = np.c_[x, np.zeros((samples, 2))]
        p._deposit_trace(points, np.tile([0., 0., 1.], (samples, 1)), .2, .3, affine)
        if not resolved:
            assert not p.support.beads and not p.world.centers
            return
        assert len(p.support.beads) == 1
        center, axes, half = p.support.beads[0]
        assert 2 * half[0] == x[-1] - x[0]
        assert center[0] == (x[0] + x[-1]) / 2
        np.testing.assert_array_equal(axes[:, 0], [1., 0., 0.])
        np.testing.assert_array_equal(p.world.centers, [[center[0], 0., 0.]])
    finally:
        audit.close()


def test_batched_collision_occupancy_retains_scalar_spheres_and_sample_phase(tmp_path):
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        worlds=[CollisionWorld(Kinematics(default_machine()),settings,audit) for _ in range(2)]
        rng=np.random.default_rng(531)
        starts=rng.normal(size=(50,3));ends=starts+rng.normal(size=(50,3))*rng.uniform(.01,3.,(50,1))
        ends[:2]=starts[:2] # omitted zero-length pieces
        for a,b in zip(starts,ends):worlds[0].deposit(a,b)
        worlds[1].deposit_many(starts,ends)
        np.testing.assert_array_equal(worlds[0].centers,worlds[1].centers)
        np.testing.assert_array_equal(worlds[0].radii,worlds[1].radii)
        np.testing.assert_array_equal(worlds[0].material_bounds,worlds[1].material_bounds)
    finally:audit.close()


@pytest.mark.parametrize('gap', [0., .5*PATH_POSITION_EPSILON])
def test_exact_duplicate_and_nonzero_unresolved_interval_are_distinct(tmp_path, gap):
    settings = Settings(record_state=False)
    audit = Audit(settings, tmp_path)
    try:
        planner = Planner(Document(trimesh.creation.box(), 'trace', 'test', np.zeros(3)),
                          default_machine(), settings, audit)
        x = np.array([0., .1, .1, .1+gap, .4])
        points = np.column_stack((x, np.zeros((len(x), 2))))
        planner._deposit_trace(points, np.tile([0.,0.,1.], (len(x),1)), .2, .4, True)
        expected = CollisionWorld(planner.kinematics, settings, audit)
        expected.record_deposits = False
        retained = points[[0,1,-1]] if gap == 0 else points[[0,-1]]
        expected.deposit_many(retained[:-1], retained[1:], height=.2, width=.4)
        np.testing.assert_array_equal(planner.world.centers, expected.centers)
        np.testing.assert_array_equal(planner.world.radii, expected.radii)
        assert len(planner.support.beads) == len(retained)-1
        assert sum(2*h[0] for _,_,h in planner.support.beads) == pytest.approx(.4, abs=1e-14)
        assert planner.world.has_material_geometry()
    finally:
        audit.close()
