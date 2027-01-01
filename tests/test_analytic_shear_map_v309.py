"""Exact smooth inverse mapping for accepted affine height-shear charts."""
import numpy as np
from scipy.spatial import Delaunay
from sn_slicer.field_spacing import LayerDomain, LayerSpacing
from sn_slicer.shear_chart import (analytic_gradient, analytic_map_point,
                                   apply_shear, chart_parameters,
                                   _warped_height_component)


def box_domain():
    corners = np.array([[x, y, z] for x in (0., 4.) for y in (0., 4.) for z in (3., 9.)])
    cells = Delaunay(corners).simplices
    edges = np.transpose(corners[cells[:, 1:]] - corners[cells[:, 0, None]], (0, 2, 1))
    if np.any(np.linalg.det(edges) < 0):
        bad = np.linalg.det(edges) < 0
        cells = cells.copy()
        cells[bad, 2], cells[bad, 3] = cells[bad, 3].copy(), cells[bad, 2].copy()
    return corners, cells


def test_analytic_chart_round_trips_shear_vertices_and_smooth_layer():
    corners, cells = box_domain()
    proposal = {'p': .2, 'q': .3, 'ramp_start_mm': 4.0, 'ramp_end_mm': 24.9}
    chart = chart_parameters(proposal, corners)
    fixed = np.array([], dtype=int)
    warped = apply_shear(corners, fixed, np.empty((0, 3)), proposal)
    for index in range(len(corners)):
        original, normal, scale, gradient, inverse = analytic_map_point(warped[index], chart)
        np.testing.assert_allclose(original, corners[index], atol=1e-10)
    layer = 6.6
    samples = [analytic_map_point(np.array([x, 2.5, layer]), chart)
               for x in (1.2, 1.8, 2.4, 2.9)]
    heights = np.array([sample[0][2] for sample in samples])
    scales = np.array([sample[2] for sample in samples])
    assert np.ptp(heights) < 0.02
    assert np.ptp(scales) < 0.01
    for original, normal, scale, gradient, inverse in samples:
        assert np.allclose(normal, gradient / np.linalg.norm(gradient))
        spec = analytic_gradient(original, chart)
        assert np.allclose(gradient, spec[0]) and abs(scale * spec[1] - 1.) < 1e-10
    source = np.array([1.2, 2.5, layer])
    h_value = .2 * 1.2 + .3 * 2.5 - chart['c']
    before = _warped_height_component(samples[0][0][2], h_value, 4.0, 20.9)[0]
    assert abs(before - layer) < 1e-9


def test_analytic_layer_spacing_matches_smooth_normal_spacing():
    corners, cells = box_domain()
    proposal = {'p': .2, 'q': .3, 'ramp_start_mm': 4.0, 'ramp_end_mm': 24.9}
    chart = chart_parameters(proposal, corners)
    warped = apply_shear(corners, np.array([], dtype=int), np.empty((0, 3)), proposal)
    edges = np.transpose(warped[cells[:, 1:]] - warped[cells[:, 0, None]], (0, 2, 1))
    old_edges = np.transpose(corners[cells[:, 1:]] - corners[cells[:, 0, None]], (0, 2, 1))
    jacobians = old_edges @ np.linalg.inv(edges)
    spacing = LayerSpacing(corners, warped, cells, jacobians,
                           gap_allowance=.035, domain=LayerDomain(corners, cells),
                           overhang_gap=.3, shear_chart=chart)
    source = np.array([2., 2., 6.6])
    original, normal, _, gradient, _ = analytic_map_point(source, chart)
    height = spacing.height(original, normal, source, .3)
    expected = .3 / float(gradient @ normal)
    assert abs(height - expected) < 2e-3
    assert spacing.cache
    # Neighbouring points on the same warped layer get nearly the same smooth
    # spacing instead of the coarse-tetrahedron height collapse.
    other = analytic_map_point(np.array([2.15, 2., 6.6]), chart)
    other_height = spacing.height(other[0], other[1], np.array([2.15, 2., 6.6]), .3)
    assert abs(other_height - height) < 2e-3
