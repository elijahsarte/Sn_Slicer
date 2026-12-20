"""Stress 03 .268 layout 6, 20261220T005512-3034dcfb, 47 parent misses.
Closest points independently minimized over all parent triangles in v297.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
from shapely.geometry import box

from sn_slicer import field_substrate
from sn_slicer.config import Settings


def test_rigid_parent_miss_reports_both_coordinate_frames():
    with np.load(Path(__file__).parent / 'fixtures/stress03_parent_frames_v272.npz') as data:
        assert len(data['sequence']) == 47 and 326 in data['sequence']
        for matrix, point, normal, closest, distance in zip(
                *(data[key] for key in ('matrix', 'point', 'normal', 'closest', 'distance'))):
            report = field_substrate._parent_miss_coordinates(point, normal, matrix)
            np.testing.assert_array_equal(report['underside_in_chart_mm'], point)
            np.testing.assert_array_equal(report['build_normal_in_chart'], normal)
            np.testing.assert_allclose(np.linalg.norm(report['underside_in_chunk_mm'] - closest),
                                       distance, rtol=0., atol=1e-11)
            np.testing.assert_allclose(report['build_normal'], matrix[:3, :3] @ normal, atol=1e-14)


def test_contact_failure_uses_chart_transform_only_for_diagnostics():
    vertices = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [0., 0., 2.]])
    parent = trimesh.creation.box(extents=[4., 4., .2])
    parent.apply_translation([0., 0., -1.1])
    with np.load(Path(__file__).parent / 'fixtures/stress03_parent_frames_v272.npz') as data:
        matrix = data['matrix'][np.flatnonzero(data['sequence'] == 326)[0]]
    reports = []
    for frame in (None, matrix):
        diagnostics = {}
        contact = field_substrate.parent_witness(
            vertices, vertices, np.array([[0, 1, 2, 3]]), np.eye(3)[None],
            np.tile([0., 0., 1.], (4, 1)), parent, Settings(layer_height=.4),
            SimpleNamespace(checkpoint=lambda: None), diagnostics, chart_to_chunk=frame)
        assert not contact(.4, .4, box(.125, .125, .25, .25))
        reports.append(diagnostics['first_parent_miss'])
    local, moved = reports
    assert local['nearest_surface_distance_mm'] == moved['nearest_surface_distance_mm']
    np.testing.assert_array_equal(local['underside_in_chunk_mm'], moved['underside_in_chart_mm'])
    np.testing.assert_allclose(moved['underside_in_chunk_mm'],
                               (matrix @ np.r_[local['underside_in_chunk_mm'], 1.])[:3])
