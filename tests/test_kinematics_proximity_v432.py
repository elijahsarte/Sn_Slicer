"""General equivalence and invariant tests for revision 2027-01-01.432."""
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from sn_slicer.kinematics import _make_euler_pair_applier, Kinematics
from sn_slicer.config import default_machine
from sn_slicer.proximity import surface_contacts
from sn_slicer.field_substrate import _parent_contains
from sn_slicer.audit import Audit
from sn_slicer.config import Settings


@pytest.mark.parametrize("seq", ["XYZ", "ZYX", "ZXZ", "YXY", "xyz", "zyx", "zxz"])
def test_euler_pair_applier_matches_scipy_forward_and_inverse(seq):
    rng = np.random.default_rng(123)
    angles = rng.uniform(-180.0, 180.0, size=(64, 3))
    tcp = np.array([1.25, -0.75, 3.5])
    up = np.array([0.0, 0.0, 1.0])
    rad = np.deg2rad(angles)
    cs = (np.cos(rad[:, 0]), np.cos(rad[:, 1]), np.cos(rad[:, 2]))
    ss = (np.sin(rad[:, 0]), np.sin(rad[:, 1]), np.sin(rad[:, 2]))

    fwd = _make_euler_pair_applier(seq, inverse=False)
    inv = _make_euler_pair_applier(seq, inverse=True)
    tx, ty, tz, ux, uy, uz = fwd(cs, ss, tcp[0], tcp[1], tcp[2], up[0], up[1], up[2])
    got_t = np.column_stack((tx, ty, tz))
    got_u = np.column_stack((ux, uy, uz))

    rot = Rotation.from_euler(seq, angles, degrees=True)
    np.testing.assert_allclose(got_t, rot.apply(tcp), atol=1e-12)
    np.testing.assert_allclose(got_u, rot.apply(up), atol=1e-12)

    ix, iy, iz, jx, jy, jz = inv(cs, ss, tx, ty, tz, ux, uy, uz)
    np.testing.assert_allclose(np.column_stack((ix, iy, iz)), np.broadcast_to(tcp, (64, 3)), atol=1e-12)
    np.testing.assert_allclose(np.column_stack((jx, jy, jz)), np.broadcast_to(up, (64, 3)), atol=1e-12)


def test_wrist_part_poses_scalar_and_batch_match_scipy():
    import json
    from pathlib import Path
    from sn_slicer.config import Machine

    profile = json.loads(Path("examples/stress_15/profiles/01.json").read_text())
    kin = Kinematics(Machine.model_validate(profile))
    assert kin.wrist_sequence is not None
    rng = np.random.default_rng(7)
    joints = rng.uniform(-25.0, 25.0, size=(25, len(kin.home)))
    joints[0, [3, 4, *kin._wrist_head_tilts]] = 0.0  # pure yaw upright check
    joints[1, [3, 4, *kin._wrist_head_tilts]] = 0.0

    # Reference via scipy Rotation.from_euler
    head = Rotation.from_euler(kin.wrist_sequence, joints[:, 6:9], degrees=True)
    tips = joints[:, :3] + head.apply(np.asarray(kin.machine.tcp, dtype=float))
    ups = head.apply(np.array([0.0, 0.0, 1.0]))
    bed = Rotation.from_euler("XYZ", joints[:, 3:6], degrees=True).inv()
    ref_p, ref_n = bed.apply(tips), bed.apply(ups)
    upright = np.all(joints[:, list(kin._wrist_upright_cols)] == 0, axis=1)
    ref_p[upright, 2] = joints[upright, 2] + kin.machine.tcp[2]
    ref_n[upright] = [0.0, 0.0, 1.0]

    got_p, got_n = kin.part_poses(joints)
    np.testing.assert_allclose(got_p, ref_p, atol=1e-12)
    np.testing.assert_allclose(got_n, ref_n, atol=1e-12)

    # Scalar N=1 path
    for i in (0, 1, 5, 19):
        sp, sn = kin.part_poses(joints[i:i+1])
        np.testing.assert_allclose(sp, ref_p[i:i+1], atol=1e-12)
        np.testing.assert_allclose(sn, ref_n[i:i+1], atol=1e-12)


def test_surface_contacts_ckdtree_precheck_preserves_strict_and_inclusive():
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=5.0)
    assert len(mesh.faces) > 128
    # Mix exact vertices, just-inside points, just-outside points, and face centers
    verts = mesh.vertices.copy()
    centers = mesh.triangles_center[:100].copy()
    outside = mesh.vertices[:100] * 1.05
    exact_tol = mesh.vertices[:100] + np.array([1e-3, 0.0, 0.0])
    # Shift along radial direction by exactly 1e-3
    dirs = mesh.vertices[:100] / np.linalg.norm(mesh.vertices[:100], axis=1, keepdims=True)
    boundary = mesh.vertices[:100] + dirs * 1e-3
    pts = np.vstack((verts, centers, outside, boundary))
    assert len(pts) >= 256

    # Verify strict and inclusive match exact triangle distances
    inc = surface_contacts(mesh, pts, 1e-3, inclusive=True)
    exc = surface_contacts(mesh, pts, 1e-3, inclusive=False)
    assert inc[:len(verts)].all()
    assert exc[:len(verts)].all()
    assert inc[len(verts):len(verts)+len(centers)].all()
    assert not inc[len(verts)+len(centers):len(verts)+len(centers)+len(outside)].any()
    # Reference closest_point on full batch
    _, dist, _ = trimesh.proximity.closest_point(mesh, pts)
    # Away from knife-edge tolerance equality, every result must match exactly
    clear = np.abs(dist - 1e-3) > 1e-12
    np.testing.assert_array_equal(inc[clear], dist[clear] <= 1e-3)
    np.testing.assert_array_equal(exc[clear], dist[clear] < 1e-3)
