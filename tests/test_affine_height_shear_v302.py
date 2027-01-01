import numpy as np
import trimesh

from sn_slicer.config import Settings
from sn_slicer.shear_chart import apply_shear, shear_candidates


def settings():
    return Settings(record_state=False, layer_height=0.3, chord_tolerance=0.035)


def overhang_patch(gx, gy, height=2.0):
    # Two triangles whose downward normal is (gx, gy, -1)/norm.
    p0 = (0.0, 0.0, height)
    p1 = (0.0, 1.0, height + gy)
    p2 = (1.0, 0.0, height + gx)
    p3 = (1.0, 1.0, height + gx + gy)
    return trimesh.Trimesh([p0, p1, p2, p3], [[0, 1, 2], [1, 3, 2]], process=False)


def test_horizontal_overhang_ramp_bounds_and_zero_deficit_ranking():
    proposals = shear_candidates(overhang_patch(0.0, 0.0), settings(), bed_z=0.0,
                                 ramp_start=0.0, ramp_end=1.4)
    assert len(proposals) == 48
    first = proposals[0]
    assert first["slope_ratio"] == 1.4
    assert first["ramp_start_mm"] == 0.0
    assert first["ramp_end_mm"] == 1.4
    assert all(item["uncovered_overhang_area_mm2"] == 0.0 for item in proposals)
    # A ramp that starts at the top of the contact cells stays unchanged; a
    # ramp with no room above the contact cells is declined.
    raised = shear_candidates(overhang_patch(0.0, 0.0, height=10.0), settings(), bed_z=0.0,
                              ramp_start=4.0, ramp_end=9.4)
    assert raised and raised[0]["ramp_start_mm"] == 4.0
    assert shear_candidates(overhang_patch(0.0, 0.0, height=10.0), settings(), bed_z=0.0,
                            ramp_start=4.0, ramp_end=3.0) == []


def test_sloped_overhang_candidates_cover_tangent_condition_and_skip_uncoverable():
    config = settings()
    limit = np.tan(np.deg2rad(config.max_overhang))
    slope = np.array([0.8, 0.0])
    proposals = shear_candidates(overhang_patch(*slope), config, bed_z=0.0, ramp_end=2.0)
    assert proposals
    for item in proposals:
        assert np.linalg.norm(slope + np.array([item["p"], item["q"]])) >= limit - 1e-12
    # tan(56.3 deg) underside cannot be covered by any bounded shear within 5%.
    assert shear_candidates(overhang_patch(1.5, 0.0), config, bed_z=0.0, ramp_end=2.0) == []


def test_mesh_without_non_bed_overhang_has_no_shear_candidates():
    box = trimesh.creation.box()
    assert shear_candidates(box, settings(), bed_z=float(box.bounds[0, 2]), ramp_end=1.0) == []


def test_shear_preserves_fixed_vertices_and_positive_det_ratios():
    n = 8
    xs = np.linspace(-0.5, 0.5, n + 1)
    ys = np.linspace(-0.25, 0.25, n + 1)
    zs = np.linspace(0.0, 0.5, n + 1)
    points = np.array([[x, y, z] for z in zs for y in ys for x in xs])

    def index(i, j, k):
        return (k * (n + 1) + j) * (n + 1) + i

    tets = []
    for k in range(n):
        for j in range(n):
            for i in range(n):
                v = [index(i + a, j + b, k + c) for c in (0, 1) for b in (0, 1) for a in (0, 1)]
                tets += [[v[0], v[1], v[2], v[4]], [v[1], v[2], v[3], v[7]],
                         [v[1], v[4], v[5], v[7]], [v[2], v[4], v[6], v[7]],
                         [v[1], v[2], v[4], v[7]]]
    cells = np.array(tets, dtype=int)

    def determinants(array):
        edges = np.transpose(array[cells[:, 1:]] - array[cells[:, 0, None]], (0, 2, 1))
        return np.linalg.det(edges)

    # Give every synthetic cell a positive reference orientation.
    original = determinants(points)
    if not np.all(original > 0):
        negative = original < 0
        cells[negative, 2], cells[negative, 3] = cells[negative, 3].copy(), cells[negative, 2].copy()
        original = determinants(points)
    assert np.all(original > 0)
    proposal = {"p": 0.67, "q": 1.617, "ramp_start_mm": 0.0, "ramp_end_mm": 1.4}
    warped = apply_shear(points, np.array([0]), points[[0]], proposal)
    assert np.array_equal(warped[0], points[0])
    assert warped[:, 2].min() >= 0.0
    ratios = determinants(warped) / original
    assert ratios.min() > 0.05
