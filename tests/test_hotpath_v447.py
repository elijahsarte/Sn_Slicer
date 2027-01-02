"""Equivalence tests for .447 kinematics, collision, and direct-interpolation speedups."""
import numpy as np
from scipy.spatial.transform import Rotation

from sn_slicer.collision import CollisionWorld
from sn_slicer.config import Settings, default_nine_axis_machine
from sn_slicer.kinematics import Kinematics, _make_euler_matrix_fn
from sn_slicer.math3d import transform_points


ALL_SEQUENCES = (
    "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX",
    "XYX", "XZX", "YXY", "YZY", "ZXZ", "ZYZ",
    "xyz", "xzy", "yxz", "yzx", "zxy", "zyx",
    "xyx", "xzx", "yxy", "yzy", "zxz", "zyz",
)


def test_make_euler_matrix_fn_matches_scipy_all_24_sequences():
    angles = (13.7, -42.3, 128.9)
    for seq in ALL_SEQUENCES:
        fn = _make_euler_matrix_fn(seq)
        actual = fn(*angles)
        expected = Rotation.from_euler(seq, angles, degrees=True).as_matrix()
        assert not actual.flags.writeable
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)


def test_kinematics_forward_head_rotation_matches_scipy():
    machine = default_nine_axis_machine()
    kin = Kinematics(machine)
    q = np.array([12.0, -7.5, 31.2, 15.0, -22.0, 67.0, 11.5, -18.2, 44.3])
    pose = kin.forward(q)
    expected_head = Rotation.from_euler(kin.wrist_sequence, q[6:9], degrees=True).as_matrix()
    np.testing.assert_allclose(pose.frames["arm"][:3, :3], expected_head, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(pose.tip, q[:3] + expected_head @ machine.tcp, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(pose.up, expected_head[:, 2], atol=1e-14, rtol=1e-14)


def test_shape_nearby_cover_matches_shape_nearby_groups():
    machine = default_nine_axis_machine()
    kin = Kinematics(machine)
    world = CollisionWorld(kin, Settings(record_state=False), None)
    comp = next(c for c in machine.components if c.name == machine.tool)
    pose = kin.forward(np.array([5.0, -3.0, 20.0, 10.0, -15.0, 30.0, 8.0, -5.0, 12.0]))
    frame = pose.frames[machine.tool]
    groups = list(world._shape_nearby_groups(comp.geometry, frame, world.bounds[comp.name]))
    exp_centers = np.concatenate([c for c, _ in groups])
    exp_radii = np.concatenate([r for _, r in groups])
    got_centers, got_radii = world._shape_nearby_cover(comp.geometry, frame)
    # Same exact ball set (ignoring argsort order).
    assert got_centers.shape == exp_centers.shape
    exp_order = np.lexsort(exp_centers.T)
    got_order = np.lexsort(got_centers.T)
    np.testing.assert_allclose(got_centers[got_order], exp_centers[exp_order], atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(got_radii[got_order], exp_radii[exp_order], atol=1e-14, rtol=1e-14)
