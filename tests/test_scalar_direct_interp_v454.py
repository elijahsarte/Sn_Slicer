import numpy as np

from sn_slicer.config import Settings, load_machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import rigid_inverse_point
from sn_slicer.planner import Planner
from sn_slicer.wrist import _euler_values, _tait_bryan_matrices


def test_part_point_scalar_matches_part_poses_and_forward():
    machine = load_machine("examples/stress_15/profiles/01.json")
    kin = Kinematics(machine)
    rng = np.random.default_rng(454)
    qs = rng.uniform(
        [-20, -20, 0, -15, -15, -180, -15, -15, -180],
        [20, 20, 40, 15, 15, 180, 15, 15, 180],
        (200, 9),
    )
    # Include pure-yaw upright cases
    qs[0] = [10., -5., 12.345, 0., 0., 45., 0., 0., -30.]
    qs[1] = [0., 0., 0., 0., 0., 0., 0., 0., 0.]
    ref, _ = kin.part_poses(qs)
    for i, q in enumerate(qs):
        got = kin.part_point_scalar(q.tolist())
        np.testing.assert_allclose(got, ref[i], rtol=0.0, atol=1e-12)
        pose = kin.forward(q)
        fwd_pt = rigid_inverse_point(pose.frames[machine.bed], pose.tip)
        np.testing.assert_allclose(got, fwd_pt, rtol=0.0, atol=1e-12)


def test_scalar_direct_interpolation_matches_general_branch():
    machine = load_machine("examples/stress_15/profiles/01.json")
    kin = Kinematics(machine)
    settings = Settings(record_state=False)
    planner = object.__new__(Planner)
    planner.machine = machine
    planner.kinematics = kin
    planner.settings = settings
    rng = np.random.default_rng(4541)

    class _Cand:
        def __init__(self, pose):
            self.pose = pose

    matches = 0
    for _ in range(150):
        q0 = rng.uniform([-10, -10, 1, -10, -10, -90, -10, -10, -90],
                         [10, 10, 25, 10, 10, 90, 10, 10, 90])
        dq = rng.uniform(-0.8, 0.8, 9)
        q1 = q0 + dq
        p0 = kin.forward(q0)
        p1 = kin.forward(q1)
        start_pt = rigid_inverse_point(p0.frames[machine.bed], p0.tip)
        end_pt = rigid_inverse_point(p1.frames[machine.bed], p1.tip)
        planner.q = q0
        planner.current_point = start_pt
        planner._curve = None
        cand = _Cand(p1)
        fast = planner._candidate_direct_interpolation_ok(cand, end_pt)
        saved = kin._head_euler_apply
        kin._head_euler_apply = None
        try:
            ref = planner._candidate_direct_interpolation_ok(cand, end_pt)
        finally:
            kin._head_euler_apply = saved
        assert fast == ref
        matches += 1
    assert matches == 150


def test_euler_values_direct_trig_periodic_matches_scipy():
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_euler("ZYX", [23.0, -17.0, 41.0], degrees=True).as_matrix()
    m = _tait_bryan_matrices("ZYX", np.array([[23.0, -17.0, 41.0]]))[0]
    np.testing.assert_allclose(m, rot, rtol=0.0, atol=1e-14)
    vals = _euler_values(rot.tobytes(), "ZYX", (-720.0, -720.0, -720.0), (720.0, 720.0, 720.0), None)
    assert len(vals) >= 16
    for v in vals[:8]:
        np.testing.assert_allclose(
            Rotation.from_euler("ZYX", v, degrees=True).as_matrix(),
            rot, rtol=0.0, atol=1e-8,
        )
