import itertools
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sn_slicer.audit import Audit
from sn_slicer.config import Axis,Component,Geometry,Settings,Transform,default_machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.wrist import euler_states


def rig(sequence='XYZ'):
    machine=default_machine()
    next(c for c in machine.components if c.name=='nozzle').parent='arm'
    for letter in sequence:
        v=['0']*3;v['XYZ'.index(letter)]='1'
        machine.axes.append(Axis(name='Head'+letter,component='arm',speed=15,transforms=[Transform(vector=tuple(v))]))
    return machine


@pytest.mark.parametrize('sequence',['XYZ','XZY'])
def test_fast_spherical_frames_and_batches_match_generic_chains(sequence):
    machine=rig(sequence);machine.tcp=(.3,-.6,1.1)
    machine.components.append(Component(name='sensor',parent='nozzle',origin=(1,2,3),geometry=Geometry(kind='none'),collision=False))
    fast=Kinematics(machine);generic=Kinematics(machine)
    assert fast.wrist_sequence==sequence
    generic.wrist_sequence=None;generic._forward_cache.clear()
    rng=np.random.default_rng(548)
    states=rng.uniform(fast.minimum*.8,fast.maximum*.8,(24,9))
    positions=[];normals=[]
    for q in states:
        a,b=fast.forward(q),generic.forward(q)
        for name in a.frames:np.testing.assert_allclose(a.frames[name],b.frames[name],atol=2e-12)
        np.testing.assert_allclose(a.tip,b.tip,atol=2e-12)
        np.testing.assert_allclose(a.up,b.up,atol=2e-12)
        bed=b.frames['bed'];positions.append(bed[:3,:3].T@(b.tip-bed[:3,3]));normals.append(bed[:3,:3].T@b.up)
    p,n=fast.part_poses(states)
    np.testing.assert_allclose(p,positions,atol=2e-12)
    np.testing.assert_allclose(n,normals,atol=2e-12)
    machine.axes[-1].transforms[0].origin=(0,0,42)
    assert Kinematics(machine).wrist_sequence is None


@pytest.mark.parametrize('sequence',[''.join(p) for p in itertools.permutations('XYZ')])
def test_gimbal_family_retains_current_winding(sequence):
    for sign in (-1,1):
        known=np.array([17.,sign*90.,48.])
        matrix=Rotation.from_euler(sequence,known,degrees=True).as_matrix()
        states=list(euler_states(matrix,sequence,np.full(3,-180.),np.full(3,180.),known))
        assert any(np.linalg.norm(q-known)<1e-5 for q in states)


@pytest.mark.parametrize('sequence',[''.join(p) for p in itertools.permutations('XYZ')])
def test_euler_cache_separates_singular_reference_and_changed_limits(sequence):
    matrix=Rotation.from_euler(sequence,[17.,90.,48.],degrees=True).as_matrix()
    for third in (48.,-120.,75.):
        states=list(euler_states(matrix,sequence,np.full(3,-180.),np.full(3,180.),[0.,90.,third]))
        assert any(abs(q[2]-third)<1e-7 for q in states)
        assert all(not q.flags.writeable for q in states)
    lower=np.array([-15.,-30.,-45.]);upper=-lower
    assert not list(euler_states(matrix,sequence,lower,upper,[0.,90.,75.]))


@pytest.mark.parametrize('sequence',[''.join(p) for p in itertools.permutations('XYZ')])
@pytest.mark.parametrize('world',[False,True])
def test_batched_orientation_frames_match_actual_scalar_fk(tmp_path,sequence,world):
    from sn_slicer.wrist import _orientation_branches
    from sn_slicer.math3d import unit
    kin=Kinematics(rig(sequence));settings=Settings(record_state=False,record_replay=False)
    audit=Audit(settings,tmp_path)
    try:
        current=kin.home.copy();current[3:]=[17.,-42.5,99.,23.,90.,-47.]
        normal=unit([.2,.8,.4]);tangent=unit(np.cross(normal,[0.,0.,1.]))
        result,_=_orientation_branches(kin,normal,tangent,current,settings,audit,True,True,world)
        rotations,_,_,beds,heads,_,_,_=result
        assert len(rotations)
        for i,angles in enumerate(rotations):
            actual=kin.forward(np.r_[np.zeros(3),angles])
            np.testing.assert_array_equal(beds[i],np.eye(3) if world else actual.frames['bed'][:3,:3])
            np.testing.assert_array_equal(heads[i],actual.frames['nozzle'][:3,:3])
    finally:audit.close()


def test_shared_yaw_is_exact_and_faster_without_quality_trade(tmp_path):
    machine=rig()
    for axis in machine.axes[3:6]:axis.speed=120
    kin=Kinematics(machine);current=kin.home.copy();current[2]=50
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        tangent=Rotation.from_euler('Z',-60,degrees=True).apply([0,1,0])
        candidates=kin.solve([0,0,50],[0,0,1],tangent,current,settings,audit,rotary=True,broad=True)
        assert candidates
        best=candidates[0]
        assert best.position_error<1e-8 and best.orientation_error<1e-5 and best.tangent_error<1e-5
        assert kin.duration(current,best.pose.q)==pytest.approx(60/135,abs=1e-8)
        assert abs(best.pose.q[5])>1 and abs(best.pose.q[-1])>1
    finally:audit.close()


@pytest.mark.parametrize('slope',[17.3,42.5,66.2])
def test_edge_slope_generates_exact_non_quarter_bed_rotation(tmp_path,slope):
    kin=Kinematics(rig());settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        rotation=Rotation.from_euler('Y',slope,degrees=True)
        candidates=kin.solve([0.,0.,40.],rotation.apply([0.,0.,1.]),rotation.apply([0.,1.,0.]),kin.home,settings,audit,rotary=True,broad=True)
        assert candidates
        exact=[c for c in candidates if np.isclose(c.pose.q[4],-slope,atol=1e-8)]
        assert exact and all(c.position_error<1e-8 and c.orientation_error<1e-5 and c.tangent_error<1e-5 for c in exact)
        assert all(abs(c.pose.q[4]-round(c.pose.q[4]/90)*90)>1 for c in exact)
    finally:audit.close()


def test_numeric_fallback_remains_available(tmp_path,monkeypatch):
    kin=Kinematics(rig());settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    monkeypatch.setattr('sn_slicer.wrist.solve_wrist',lambda *a,**k:pytest.fail('Forced numeric path must bypass analytic candidates'))
    audit=Audit(settings,tmp_path)
    try:
        candidates=kin.solve([1,2,50],[0,0,1],[0,1,0],kin.home,settings,audit,force_numeric=True)
        assert candidates and candidates[0].position_error<settings.position_tolerance
    finally:audit.close()


def test_clearance_variants_retain_original_normal_error_instead_of_reporting_zero(tmp_path):
    import trimesh
    from sn_slicer.planner import Planner
    from sn_slicer.geometry import Document
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        planner=Planner(Document(trimesh.creation.box(),'cone-test','test',np.zeros(3)),rig(),settings,audit)
        planner.q[2]=40
        options,mode=next(planner._normal_clearance_groups(np.array([1.,0.,40.]),np.array([0.,0.,1.]),np.array([1.,0.,0.]),True,'rotary'))
        assert options and mode=='rotary'
        assert options[0].orientation_error==pytest.approx(settings.orientation_tolerance*.25,abs=1e-6)
        assert all(0<c.orientation_error<=settings.orientation_tolerance for c in options)
    finally:audit.close()


def test_free_heading_clears_a_channel_when_preserved_seed_headings_collide(tmp_path):
    import trimesh
    from sn_slicer.planner import Planner
    from sn_slicer.geometry import Document
    machine=rig();machine.axes[5].home=22.5
    for sign in (-1,1):
        machine.components.append(Component(name=f'wall{sign}',parent='bed',origin=(sign*10.6,0.,66.),
                                             geometry=Geometry(kind='box',size=(.4,100.,60.))))
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        planner=Planner(Document(trimesh.creation.box(),'channel','test',np.zeros(3)),machine,settings,audit)
        planner.q[2]=40;planner.q[8]=45
        point=np.array([0.,0.,40.]);normal=np.array([0.,0.,1.]);tangent=np.array([1.,0.,0.])
        prior=planner.kinematics.solve(point,normal,tangent,planner.q,settings,audit,rotary=False)
        assert prior and not any(planner.world.check_pose(c.pose,point).clear for c in prior)
        options,mode=next(planner._free_heading_groups(point,normal,tangent,'planar_fallback'))
        assert mode=='planar_fallback' and not options[0].rotary
        assert options[0].orientation_error<1e-6
        assert planner.world.check_pose(options[0].pose,point).clear
    finally:audit.close()


def test_normal_clearance_margin_filters_before_exact_endpoint(tmp_path,monkeypatch):
    import trimesh
    from sn_slicer.planner import Planner
    from sn_slicer.geometry import Document
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        planner=Planner(Document(trimesh.creation.box(),'cone-test','test',np.zeros(3)),rig(),settings,audit)
        planner.q[2]=40
        point=np.array([1.,0.,40.]);normal=np.array([0.,0.,1.]);tangent=np.array([1.,0.,0.])
        from types import SimpleNamespace
        world=planner.world
        world.material_geometry=object();world.centers=[np.zeros(3)];world.radii=[.1]
        world.material_geometry_sphere_count=1
        monkeypatch.setattr(world,'has_material_geometry',lambda:True)
        monkeypatch.setattr(world,'endpoint_margin_context',lambda contact:None)
        exact=[]
        monkeypatch.setattr(planner,'_endpoint_clear',
                            lambda pose,contact:exact.append(contact) or SimpleNamespace(clear=True))
        monkeypatch.setattr(world,'endpoint_clearance_margin',lambda pose,contact,cap=1.,context=None:0.)
        assert list(planner._normal_clearance_groups(point,normal,tangent,True,'rotary'))==[]
        assert exact==[]
        monkeypatch.setattr(world,'endpoint_clearance_margin',lambda pose,contact,cap=1.,context=None:cap)
        options,mode=next(planner._normal_clearance_groups(point,normal,tangent,True,'rotary'))
        assert options and mode=='rotary' and exact
        assert all(c.orientation_error<=settings.orientation_tolerance for c in options)
    finally:audit.close()


def test_strict_normal_families_leave_quality_fallback_allowance(tmp_path,monkeypatch):
    import time
    import trimesh
    from sn_slicer.planner import Planner
    from sn_slicer.geometry import Document
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        planner=Planner(Document(trimesh.creation.box(),'cone-test','test',np.zeros(3)),rig(),settings,audit)
        calls=[]
        def slow_normal(point,normal,tangent,rotary,mode,**kwargs):
            calls.append((rotary,mode))
            while True:
                time.sleep(.005)
                planner.audit.checkpoint()
            yield [],mode
        monkeypatch.setattr(planner,'_normal_clearance_groups',slow_normal)
        point=np.array([1.,0.,40.]);normal=np.array([0.,0.,1.]);tangent=np.array([1.,0.,0.])
        with audit.deadline(1.):
            began=time.monotonic()
            assert list(planner._bounded_normal_clearance_groups(point,normal,tangent,True,'rotary'))==[]
            assert list(planner._bounded_normal_clearance_groups(point,normal,tangent,False,'planar_fallback'))==[]
            elapsed=time.monotonic()-began
            assert elapsed<.9
            assert audit.remaining_deadline()>.35
        assert calls==[(True,'rotary'),(False,'planar_fallback')]
    finally:audit.close()


@pytest.mark.parametrize('sequence',['XYZ','XZY'])
def test_pure_yaw_preserves_exact_horizontal_height(tmp_path, sequence):
    machine = rig(sequence)
    kin = Kinematics(machine)
    current = kin.home.copy()
    current[2], current[5] = 4.8, 179.999
    settings = Settings(record_state=False, record_replay=False, visual_enabled=False)
    audit = Audit(settings, tmp_path)
    try:
        endpoints = []
        for yaw in (-9.37594438220999, -5.626048774293603):
            tangent = Rotation.from_euler('Z', yaw, degrees=True).apply([0., 1., 0.])
            candidates = kin.solve([1., 2., 4.8], [0., 0., 1.], tangent,
                                   current, settings, audit, rotary=True, broad=True)
            tilts = [6+i for i, axis in enumerate(sequence) if axis != 'Z']
            upright = [c.pose.q for c in candidates if np.all(c.pose.q[[3, 4, *tilts]] == 0)]
            assert upright and all(q[2] == 4.8 for q in upright)
            endpoints.append(upright[0])
        q0, q1 = endpoints
        points, normals = kin.part_poses(q0+(q1-q0)*np.linspace(0., 1., 31)[:, None])
        np.testing.assert_array_equal(points[:, 2], np.full(31, 4.8))
        np.testing.assert_array_equal(normals, np.tile([0., 0., 1.], (31, 1)))
    finally:
        audit.close()


@pytest.mark.parametrize('sequence',['XYZ','XZY'])
@pytest.mark.parametrize('rotary',[False,True])
def test_early_winding_filter_preserves_full_ordered_solver_results(tmp_path,monkeypatch,sequence,rotary):
    import sn_slicer.wrist as wrist
    machine=rig(sequence)
    machine.axes[5].minimum=-720;machine.axes[5].maximum=720
    spin=6+sequence.index('Z');machine.axes[spin].minimum=-720;machine.axes[spin].maximum=720
    kin=Kinematics(machine);current=kin.home.copy();current[2]=35
    current[5]=350;current[spin]=-350
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        normal=np.array([0.,0.,1.]);tangent=Rotation.from_euler('Z',25,degrees=True).apply([0.,1.,0.])
        actual=kin.solve([3.,-2.,35.],normal,tangent,current,settings,audit,rotary=rotary)
        # Identity filtering restores the previous full Cartesian product;
        # its original per-pair continuation rejection is still in solve_wrist.
        monkeypatch.setattr(wrist,'local_states',lambda states,*_:list(states))
        expected=kin.solve([3.,-2.,35.],normal,tangent,current,settings,audit,rotary=rotary)
        assert actual and len(actual)==len(expected)
        for a,b in zip(actual,expected):
            np.testing.assert_array_equal(a.pose.q,b.pose.q)
            assert (a.score,a.position_error,a.orientation_error,a.tangent_error)==(b.score,b.position_error,b.orientation_error,b.tangent_error)
    finally:audit.close()


def test_local_state_product_is_exact_at_bounds_and_broad_retains_all():
    from sn_slicer.wrist import local_states
    values=[-720.,-360.,-180.000001,-180.,0.,180.,180.000001,360.,720.]
    states=[np.array([v,0.,0.]) for v in values];current=np.zeros(3)
    old=[(tuple(b),tuple(h)) for b,h in itertools.product(states,states)
         if not np.any(abs(np.r_[b,h])>180+1e-6)]
    new=[(tuple(b),tuple(h)) for b,h in itertools.product(local_states(states,current,False),local_states(states,current,False))]
    assert new==old
    assert len(list(itertools.product(local_states(states,current,True),local_states(states,current,True))))==len(states)**2
