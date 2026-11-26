"""Machine-agnostic IK correctness and performance structure tests."""

import numpy as np
import pytest
from pathlib import Path

from sn_slicer.audit import Audit
from sn_slicer.config import Axis, Component, Machine, Settings, Transform, default_machine, load_machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import transform_points, unit


def _randomized_q(kin, seed=21):
    rng = np.random.default_rng(seed)
    return kin.minimum + (kin.maximum-kin.minimum)*rng.uniform(.25, .75, len(kin.home))


def _arbitrary_machine():
    # The axes deliberately use no conventional axis lettering/order. This
    # includes parent-chain rotations, local pivots, nonlinear translation,
    # a non-unit tool-up vector and a collision-only axis on an unrelated part.
    return Machine(
        name='Unconventional nested kinematics',
        components=[
            Component(name='fixture', parent='world', origin=(3,2,-1)),
            Component(name='bed', parent='fixture', origin=(1,0,0)),
            Component(name='gantry', parent='world', origin=(-2,4,1)),
            Component(name='hinge', parent='gantry', origin=(0,1,0)),
            Component(name='nozzle', parent='hinge', origin=(1,-2,3)),
            Component(name='observer', parent='world')],
        axes=[
            Axis(name='bed_screw', component='fixture', minimum=-35, maximum=35,
                 transforms=[Transform(vector=('0','0','1'), amount='q*.7'),
                             Transform(kind='translate', vector=('q/10','sin(radians(q))','q*q/400'))]),
            Axis(name='elevator',component='gantry',unit='mm', minimum=-20,maximum=20,
                 transforms=[Transform(kind='translate',vector=('0','q','0'))]),
            Axis(name='head_tilt',component='hinge',minimum=-120,maximum=120,
                 transforms=[Transform(vector=('1','0.2','0.5'),origin=(1,2,3),amount='q*.5')]),
            Axis(name='head_offset',component='nozzle',unit='mm',minimum=-30,maximum=30,
                 transforms=[Transform(kind='translate',vector=('q*cos(radians(q))','0','q/3'))]),
            Axis(name='ignored_motion',component='observer',minimum=-30,maximum=30,
                 transforms=[Transform(vector=('0','1','0'))]),
            Axis(name='static_axis',component='hinge',minimum=-30,maximum=30,
                 transforms=[Transform(kind='translate',vector=('2','-3','0'),amount='q')])],
        tool='nozzle',bed='bed',tool_up=(0,0,3),tcp=(0.5,-0.4,1.1))


@pytest.mark.parametrize('factory', [default_machine, _arbitrary_machine])
@pytest.mark.parametrize('world', [False, True])
@pytest.mark.parametrize('rotary', [False, True])
def test_local_chain_jacobian_matches_independent_finite_differences(factory, world, rotary):
    kin = Kinematics(factory())
    q = _randomized_q(kin)
    current = kin.home
    normal = unit([.2, .5, .87])
    tangent = unit(np.cross(normal, [.6,-.8,0]))
    point = np.array([2.,-3.,5.])
    residual, jacobian, facts = kin.generic_ik.calculate(q, point, normal, tangent,
        current, rotary=rotary, world=world)
    assert jacobian.shape == (len(residual),len(q))
    for column in range(len(q)):
        h = 1e-5
        delta = np.zeros_like(q)
        delta[column] = h
        before = kin.generic_ik.calculate(q-delta,point,normal,tangent,current,
            rotary=rotary,world=world,derivatives=False)[0]
        after = kin.generic_ik.calculate(q+delta,point,normal,tangent,current,
            rotary=rotary,world=world,derivatives=False)[0]
        np.testing.assert_allclose(jacobian[:,column], (after-before)/(2*h), atol=4e-7, rtol=2e-6)
    pose = kin.forward(q)
    bed = np.eye(4) if world else pose.frames[kin.machine.bed]
    np.testing.assert_allclose(facts['tcp_world'], pose.tip, atol=2e-12)
    np.testing.assert_allclose(facts['tool_up_world'], pose.up, atol=2e-12)
    np.testing.assert_allclose(facts['target_world'], transform_points(bed,point), atol=2e-12)
    np.testing.assert_allclose(facts['normal_world'], bed[:3,:3]@normal, atol=2e-12)
    np.testing.assert_allclose(facts['bed_part_to_world'], bed, atol=2e-12)
    assert np.isfinite(residual).all()


def test_dynamic_joint_dependency_preserves_non_kinematic_axes():
    kin = Kinematics(_arbitrary_machine())
    part = kin.generic_ik.active_indices(False).tolist()
    world = kin.generic_ik.active_indices(True).tolist()
    assert part == [0,1,2,3]
    assert world == [1,2,3]


def test_affine_operation_derivatives_follow_a_coupled_axis_product():
    machine = _arbitrary_machine()
    machine.axes[0].transforms = [
        Transform(kind='translate', vector=('q/10', '2-q/4', 'q/5')),
        Transform(vector=('1', '-2', '.3'), amount='q*.7+2', origin=(4, -3, 2)),
        Transform(kind='translate', vector=('0', 'q/3', '1')),
    ]
    kin = Kinematics(machine)
    generic = kin.generic_ik
    assert 0 in generic._axis_derivatives
    assert 3 not in generic._axis_derivatives  # nonlinear q*cos(radians(q))
    for q in (-29., 0., 17.):
        value, derivative = generic._axis_with_derivative(0, q, -35., 35.)
        before = generic._axis_matrix(0, q-1e-4)
        after = generic._axis_matrix(0, q+1e-4)
        np.testing.assert_array_equal(value, generic._axis_matrix(0, q))
        np.testing.assert_allclose(derivative, (after-before)/(2e-4), atol=2e-10)


def test_part_pose_sampling_matches_reference_full_forward():
    for machine in [default_machine(), _arbitrary_machine()]:
        kin = Kinematics(machine)
        rng = np.random.default_rng(9)
        joints = kin.minimum + (kin.maximum-kin.minimum)*rng.uniform(.2,.8,(13,len(kin.home)))
        points, normals = kin.part_poses(joints)
        for index, q in enumerate(joints):
            pose = kin.forward(q)
            bed = pose.frames[kin.machine.bed]
            np.testing.assert_allclose(points[index],bed[:3,:3].T@(pose.tip-bed[:3,3]),atol=1e-11)
            np.testing.assert_allclose(normals[index],bed[:3,:3].T@pose.up,atol=1e-11)


def test_all_supported_profile_transforms(tmp_path):
    profile_dir = Path(__file__).resolve().parents[1]/'profiles'
    for name in ['diagonal_axis','screw_axis','compact_head_demo','three_axis']:
        kin = Kinematics(load_machine(profile_dir/(name+'.json')))
        point = np.array([.7,1.3,2.1]);normal=unit([.1,.2,.97]);tangent=unit([-.9,.3,.2])
        q = _randomized_q(kin)
        for world in [False,True]:
            result, jac, facts = kin.generic_ik.calculate(q,point,normal,tangent,kin.home,
                rotary=True,world=world)
            assert np.isfinite(result).all() and np.isfinite(jac).all()
            np.testing.assert_allclose(kin.forward(q).tip,facts['tcp_world'],atol=1e-11)


def test_generic_solver_keeps_noninfluencing_joint_and_fits_pose(tmp_path):
    kin=Kinematics(_arbitrary_machine())
    settings=Settings(ik_seeds=1,ik_evaluations=120,record_state=False,
                      record_replay=False, visual_enabled=False)
    audit=Audit(settings,tmp_path)
    q0=kin.home.copy()
    q0[-2] = 17. # collision-only observer joint: must stay unchanged
    try:
        pose=kin.forward(q0)
        bed=pose.frames[kin.machine.bed]
        part = bed[:3,:3].T@(pose.tip-bed[:3,3])
        normal = bed[:3,:3].T@pose.up
        tangent = bed[:3,:3].T@(pose.frames[kin.machine.tool][:3,:3]@kin.tool_tangent)
        candidates=kin.solve(part,normal,tangent,q0,settings,audit,rotary=True,force_numeric=True)
        assert candidates
        q=candidates[0].pose.q
        assert q[-2]==pytest.approx(17)
        assert candidates[0].position_error<settings.position_tolerance
        assert candidates[0].orientation_error<settings.orientation_tolerance
        assert candidates[0].tangent_error<settings.orientation_tolerance
    finally:
        audit.close()


def test_exact_solver_memoization_does_not_reuse_mutable_collision_flags(tmp_path):
    kin = Kinematics(_arbitrary_machine())
    settings = Settings(ik_seeds=1,record_state=False,record_replay=False,visual_enabled=False)
    audit = Audit(settings,tmp_path)
    q0=kin.home.copy()
    q0[-2]=12.
    pose=kin.forward(q0)
    bed=pose.frames[kin.machine.bed]
    point=bed[:3,:3].T@(pose.tip-bed[:3,3])
    normal=bed[:3,:3].T@pose.up
    tangent=bed[:3,:3].T@(pose.frames[kin.machine.tool][:3,:3]@kin.tool_tangent)
    try:
        a=kin.solve(point,normal,tangent,q0,settings,audit,rotary=True,force_numeric=True)
        assert a
        a[0].degraded=True
        assert len(kin._solve_cache)==1
        b=kin.solve(point,normal,tangent,q0,settings,audit,rotary=True,force_numeric=True)
        assert b and b[0].degraded is False
        np.testing.assert_array_equal(a[0].pose.q,b[0].pose.q)
    finally:
        audit.close()


def test_parallel_numeric_seeds_keep_candidate_order_and_owner_context(tmp_path):
    kin = Kinematics(_arbitrary_machine())
    settings = Settings(ik_seeds=3, record_replay=False, visual_enabled=False)
    audit = Audit(settings, tmp_path)
    q = _randomized_q(kin)
    pose = kin.forward(q)
    bed = pose.frames[kin.machine.bed]
    tool = pose.frames[kin.machine.tool]
    point = bed[:3, :3].T @ (pose.tip-bed[:3, 3])
    normal = bed[:3, :3].T @ pose.up
    tangent = bed[:3, :3].T @ tool[:3, :3] @ kin.tool_tangent

    def solve():
        kin._solve_cache.clear()
        return kin.solve(point, normal, tangent, q, settings, audit,
                         rotary=True, broad=True, force_numeric=True)

    try:
        serial = solve()
        assert serial
        kin.numeric_worker_capacity = lambda: 2
        solve()
        for warmup in kin._numeric_pool._warmup:
            warmup.result(timeout=30)
        with audit.scope(chunk="test chunk", contour=40):
            parallel = solve()
        assert len(parallel) == len(serial)
        for expected, actual in zip(serial, parallel):
            np.testing.assert_allclose(actual.pose.q, expected.pose.q, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(actual.score, expected.score, rtol=1e-12, atol=1e-12)
    finally:
        kin.close_numeric_workers()
        audit.close()

    from sn_slicer.snapshot import StateReader

    state = StateReader(audit.state_path)
    try:
        sequences = state.db.execute("SELECT sequence FROM events WHERE stage='parallel_ik'").fetchall()
        assert len(sequences) == 1
        context = state.event(sequences[0][0])["context"]
        assert context["chunk"] == "test chunk" and context["contour"] == 40
    finally:
        state.close()


def test_seed_worker_keeps_full_trace_events_and_bounded_failure_history():
    from sn_slicer.audit import SOLVER_HISTORY_SIZE
    from sn_slicer.parallel_ik import _SeedAudit

    audit = _SeedAudit(0)
    for index in range(2*SOLVER_HISTORY_SIZE):
        audit.record_solver_evaluation(index)
        audit.emit("ik_iteration", "Captured iteration", data={"index": index})
    audit.record_solver_result("result")
    events = audit.ordered_events()
    assert [args[0] for name, args, _ in events if name == "record_solver_evaluation"] == list(
        range(SOLVER_HISTORY_SIZE, 2*SOLVER_HISTORY_SIZE))
    assert [kw["data"]["index"] for name, _, kw in events if name == "emit"] == list(
        range(2*SOLVER_HISTORY_SIZE))
    assert events[-1] == ("record_solver_result", ("result",), {})
