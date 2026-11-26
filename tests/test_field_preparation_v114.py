from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings
from sn_slicer.field import _TetrahedralBoundary
from sn_slicer.field_charts import prepare_field_chart
from sn_slicer.field_spacing import cell_index
from sn_slicer.field_substrate import _parent_inverse_rows
from sn_slicer.geometry import HorizontalSections, section


def test_large_horizontal_section_filter_preserves_native_geometry():
    mesh = trimesh.creation.icosphere(subdivisions=5)
    scan = HorizontalSections(mesh)
    assert scan.depths is not None
    heights = [-1.00001, -1., -.75, -.01, 0., .01, .45, 1., 1.00001]
    for height in heights:
        assert scan(height).wkb == section(mesh, height).wkb


def test_reused_tetrahedral_boundary_keeps_exact_native_vertices_and_faces():
    pv = pytest.importorskip('pyvista')
    points = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 0.], [0., 0., 1.], [0., 0., -1.]])
    cells = np.array([4, 2, 0, 1, 3, 4, 2, 1, 0, 4])
    types = np.full(2, int(pv.CellType.TETRA), dtype=np.uint8)
    boundary = _TetrahedralBoundary(pv.UnstructuredGrid(cells, types, points))
    for candidate in (points, points + [1., 5., -3.], points*np.array([2., 1., .3])):
        native = pv.UnstructuredGrid(cells, types, candidate).extract_surface(algorithm='dataset_surface').triangulate()
        expected = trimesh.Trimesh(native.points, native.faces.reshape(-1, 4)[:, 1:])
        if expected.volume < 0:
            expected.invert()
        actual = boundary.mesh(candidate)
        assert boundary.remap is not None
        np.testing.assert_array_equal(actual.vertices, expected.vertices)
        np.testing.assert_array_equal(actual.faces, expected.faces)
        assert actual.volume == expected.volume


def test_bulk_inverse_preserves_single_query_ties_and_ambiguity():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    # Two tetrahedra share a face. Add an overlapping volume to force a
    # strict-interior ambiguity alongside that exact face tie and a miss.
    lower = points.copy()
    lower[3, 2] = -1.
    shifted = points + [.2, .2, 0.]
    cells = np.array([points, lower, shifted])
    tree = cell_index(cells)
    serial = SimpleNamespace(intersection=tree.intersection)
    base = cells[:, 0]
    inverse = np.linalg.inv((cells[:, 1:]-base[:, None]).transpose(0, 2, 1))
    query = np.tile([[.1, .1, 0.], [.1, .1, -.2], [.3, .3, .1], [1., 1., 1.]], (4, 1))
    expected = list(_parent_inverse_rows(serial, inverse, base, query))
    found = list(_parent_inverse_rows(tree, inverse, base, query))
    assert expected[0] is not None and expected[1] is not None
    assert expected[2] is None and expected[3] is None
    for direct, bulk in zip(expected, found, strict=True):
        if direct is None:
            assert bulk is None
        else:
            assert bulk[0] == direct[0]
            np.testing.assert_array_equal(bulk[1], direct[1])


@pytest.mark.parametrize('cheap_alternative', [True, False])
def test_large_repairs_are_deferred_then_retried_if_necessary(tmp_path, monkeypatch, cheap_alternative):
    mesh = trimesh.creation.box()
    chunk = Chunk('branch', mesh, np.eye(4), parent='base', substrate=mesh,
                  support_points=np.array([[-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5]]))
    settings = Settings(record_state=False, allow_planar_fallback=False)
    audit = Audit(settings, tmp_path)
    calls = []
    answer = SimpleNamespace(mesh=mesh, active=True)

    def build(*args, **kwargs):
        mode = kwargs.get('_contact_mode', 'auto')
        defer = kwargs.get('_defer_large_repairs', False)
        calls.append((mode, defer))
        if (mode == 'preserve' and cheap_alternative) or not defer:
            return answer
        raise PlanningError('FIELD_FOLD', 'Candidate requires dense repair', deferred_large_repairs=mode == 'auto')

    monkeypatch.setattr('sn_slicer.field_charts.RotationField', build)
    monkeypatch.setattr('sn_slicer.field_charts.chart_frames', lambda chunk: [(np.eye(4), 0.)])
    monkeypatch.setattr('sn_slicer.field_charts.attachment_frames', lambda *args: [])
    try:
        result = prepare_field_chart(chunk, settings, audit)
    finally:
        audit.close()
    assert calls[:2] == [('auto', True), ('preserve', True)]
    if cheap_alternative:
        assert result.field is answer and len(calls) == 2
    else:
        assert result is answer and calls[2:] == [('auto', False)]
