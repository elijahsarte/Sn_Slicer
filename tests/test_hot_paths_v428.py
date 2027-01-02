"""Equivalence tests for .428 incremental planar support tree and direct Jacobian math."""
import numpy as np
import trimesh

from sn_slicer.config import Settings, default_machine
from sn_slicer.deformation import _repair_constraints
from sn_slicer.kinematics import Kinematics
from sn_slicer.support import MaterialSupport, _build_planar_tree, _planar_layer_view


class _NoopAudit:
    def checkpoint(self):
        pass


def test_incremental_planar_tree_exactness_and_frozen_isolation():
    settings = Settings(layer_height=0.3, line_width=0.45)
    support = MaterialSupport(settings, None)
    up = np.array([0.0, 0.0, 1.0])
    # Append 200 segments on one horizontal layer (exceeding one tail threshold).
    for i in range(200):
        x = i * 0.5
        width = 0.4 + 0.05 * (i % 5)
        support.add(np.array([x, 0.0, 0.3]), np.array([x + 0.4, 0.0, 0.3]), up, 0.3, width)
        if i in (10, 135, 199):
            frozen = support.frozen()
            # Probe above the last added segment and beyond it.
            pts = np.array([
                [x + 0.2, 0.0, 0.6],
                [x + 5.0, 0.0, 0.6],
                [0.2, 0.0, 0.6],
                [x + 0.2, 0.0, 3.0],
            ])
            got = frozen.contacts(pts, np.tile(up, (len(pts), 1)), 0.3)
            assert got[0] is np.True_
            assert got[1] is np.False_
            assert got[2] is np.True_
            assert got[3] is np.False_

    # Verify frozen prefix cannot see subsequently appended segments.
    snap = support.frozen()
    support.add(np.array([250.0, 0.0, 0.3]), np.array([251.0, 0.0, 0.3]), up, 0.3, 0.45)
    probe = np.array([[250.5, 0.0, 0.6]])
    assert snap.contacts(probe, np.array([up]), 0.3)[0] is np.False_
    assert support.contacts(probe, np.array([up]), 0.3)[0] is np.True_

    # Verify _planar_layer_view matches full build for arbitrary prefix limit.
    layer = support.planar_layers[(0.3, 0.3)]
    tree, array, indexed, hw, mw, tail_lines, tail_radii = _planar_layer_view(layer, 150)
    assert indexed <= 150
    all_max = max(layer["radii"][:150])
    got_max = max(mw, float(tail_radii.max()) if tail_radii is not None else 0.0)
    assert np.isclose(got_max, all_max)
    _build_planar_tree(layer)
    assert layer["built_count"] == len(layer["centerlines"])


def test_substrate_aabb_prefilter_exactness():
    settings = Settings(layer_height=0.3, line_width=0.45)
    support = MaterialSupport(settings, None)
    box = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    support.substrates = [box]
    up = np.array([0.0, 0.0, 1.0])
    pts = np.array([
        [0.0, 0.0, 1.3],     # resting on top face -> supported
        [0.0, 0.0, 0.0],     # inside solid -> supported
        [50.0, 50.0, 50.0],  # far outside AABB -> unsupported
        [0.0, 0.0, 10.0],    # above AABB -> unsupported
    ])
    got = support.contacts(pts, np.tile(up, (len(pts), 1)), 0.3)
    assert got.tolist() == [True, True, False, False]


def test_direct_repair_constraints_matches_numpy_reference():
    rng = np.random.default_rng(42)
    n_cells, n_verts = 64, 24
    base = rng.normal(size=(n_cells, 4, 3))
    indices = rng.integers(-1, n_verts, size=(n_cells, 4))
    edges0 = np.transpose(base[:, 1:] - base[:, 0, None], (0, 2, 1))
    dets = np.linalg.det(edges0)
    dets = np.where(np.abs(dets) < 0.05, 0.5, dets)
    move_limit = 0.25
    delta = rng.uniform(-0.5, 0.5, size=n_verts * 3)

    values = _repair_constraints(base, indices, dets, n_verts, _NoopAudit(), move_limit)
    got_val = values(delta, False)
    got_jac = values(delta, True)

    selected = indices >= 0
    row, corner = np.where(selected)
    movable = indices[selected]
    points = base.copy()
    points[selected] += delta.reshape(-1, 3)[movable] * move_limit
    edges = np.transpose(points[:, 1:] - points[:, 0, None], (0, 2, 1))
    ref_val = np.linalg.det(edges) / dets - 0.051
    cofactor = np.stack((
        np.cross(edges[:, :, 1], edges[:, :, 2]),
        np.cross(edges[:, :, 2], edges[:, :, 0]),
        np.cross(edges[:, :, 0], edges[:, :, 1]),
    ), axis=2)
    tail = cofactor.transpose(0, 2, 1) / dets[:, None, None]
    gradient = np.concatenate((-tail.sum(axis=1, keepdims=True), tail), axis=1)
    ref_jac = np.zeros((n_cells, n_verts * 3))
    ref_jac[row[:, None], movable[:, None] * 3 + np.arange(3)] = gradient[row, corner] * move_limit

    np.testing.assert_allclose(got_val, ref_val, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_jac, ref_jac, rtol=1e-12, atol=1e-12)


def test_bed_frame_cache_expanded():
    kin = Kinematics(default_machine())
    assert kin._cached_bed_frame.cache_info().maxsize == 8192
