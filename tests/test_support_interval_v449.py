"""Equivalence and soundness tests for .449 support end-cap prefilter and interval-det bound."""
import numpy as np

from sn_slicer.deformation import untangle_local
from sn_slicer.support import _slab_lateral_distances


def test_capsule_endcap_prefilter_has_zero_false_negatives():
    rng = np.random.default_rng(123)
    n_beads = 2000
    centers = rng.uniform(-1.0, 1.0, size=(n_beads, 3))
    axes, _ = np.linalg.qr(rng.normal(size=(n_beads, 3, 3)))
    axes[np.linalg.det(axes) < 0, :, 2] *= -1
    halves = np.column_stack([
        rng.uniform(0.05, 1.5, n_beads),
        rng.uniform(0.10, 0.35, n_beads),
        rng.uniform(0.05, 0.25, n_beads),
    ])
    p = np.zeros(3)
    n = np.array([0.0, 0.0, 1.0])
    tol = 0.015
    radius = 0.315
    box_hit = _slab_lateral_distances(centers, axes, halves, p, n, tol, capsule=False) <= radius
    full_hit = _slab_lateral_distances(centers, axes, halves, p, n, tol, capsule=True) <= radius
    t_vec = axes[:, :, 0]
    cap_r = np.hypot(halves[:, 1], halves[:, 2])
    pad = 1e-9 + 64 * np.finfo(float).eps * (np.linalg.norm(centers, axis=1) + halves.sum(axis=1) + radius)
    c_pos = centers + halves[:, 0:1] * t_vec - p
    ax_p = c_pos @ n
    lat_p = np.linalg.norm(c_pos - ax_p[:, None] * n, axis=1)
    c_neg = centers - halves[:, 0:1] * t_vec - p
    ax_n = c_neg @ n
    lat_n = np.linalg.norm(c_neg - ax_n[:, None] * n, axis=1)
    lim_ax = cap_r + tol + pad
    lim_lat = cap_r + radius + tol + pad
    cap_mask = ((np.abs(ax_p) <= lim_ax) & (lat_p <= lim_lat)) | ((np.abs(ax_n) <= lim_ax) & (lat_n <= lim_lat))
    assert int(np.count_nonzero(full_hit & ~box_hit & ~cap_mask)) == 0


def test_interval_determinant_rejects_inverted_flat_sliver():
    # Regular reference tet, candidate deeply inverted with a large lateral span
    # where isotropic Hadamard alone cannot reject it.
    orig = np.array([
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, 10.0],
    ])
    cells = np.array([[0, 1, 2, 3]])
    edges0 = np.transpose(orig[cells[:, 1:]] - orig[cells[:, 0, None]], (0, 2, 1))
    det0 = np.linalg.det(edges0)
    # Inverted sliver: vertex 3 sits at z=-1.0 with fixed base (0, 1, 2).
    cand = np.array([
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, -1.0],
    ])
    fixed = np.array([0, 1, 2])

    class _Audit:
        def checkpoint(self):
            pass

    repaired, stats = untangle_local(orig, cells, det0, cand, fixed, _Audit(), movement_limit=0.1)
    assert repaired is None
    assert stats["attempted"] is False
    assert stats["reason"] == "hadamard_infeasible_within_movement_limit"


def test_planar_tail_vectorized_distance_matches_shapely():
    from shapely import distance as sp_dist, points as sp_points
    from sn_slicer.config import Settings
    from sn_slicer.support import MaterialSupport

    s = MaterialSupport(Settings(record_state=False), None)
    rng = np.random.default_rng(99)
    for i in range(60):
        x = float(rng.uniform(-5.0, 5.0))
        y = float(rng.uniform(-5.0, 5.0))
        s.add(np.array([x, y, 0.3]), np.array([x + 1.2, y + 0.3, 0.3]), np.array([0., 0., 1.]), 0.3, width=0.45)
    probes = np.column_stack([rng.uniform(-6.0, 7.0, 40), rng.uniform(-6.0, 6.0, 40), np.full(40, 0.6)])
    normals = np.tile([0., 0., 1.], (40, 1))
    got = s.contacts(probes, normals, 0.3)
    # Compare against un-layered exact Shapely distances on the exact same beads.
    layer = s.planar_layers[(0.3, 0.3)]
    tol = s.tolerance + 0.3 * np.tan(np.deg2rad(s.settings.max_overhang))
    expected = np.any(sp_dist(sp_points(probes[:, :2])[:, None], np.asarray(layer["centerlines"], dtype=object)[None, :]) <= tol + np.asarray(layer["radii"])[None, :], axis=1)
    assert np.array_equal(got, expected)
