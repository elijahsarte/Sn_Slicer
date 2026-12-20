"""Stress 03 .273 run 20261220T011055-62dd2d35 event 1002.
Chart 05 child 02, second cyclic domain. Rebuilt .274 v304 before scaling.
Only a section-order witness, independent of path and motion acceptance.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sn_slicer.chunks import _support_transition
from sn_slicer.config import Settings
from sn_slicer.deformation import untangle_local
from sn_slicer.field import _TetrahedralBoundary
from sn_slicer.field_normals import coherent_vertex_normals


def test_repaired_geodesic_sections_keep_the_actual_overlap_threshold():
    pv = pytest.importorskip('pyvista')
    settings = Settings(layer_height=.4, line_width=.45, max_overhang=45., chord_tolerance=.04)
    with np.load(Path(__file__).parent / 'fixtures/stress03_geodesic_v274.npz') as data:
        x, cells, det, fixed, positions, base = (data[k] for k in ('x', 'c', 'd', 'f', 'pos', 'base'))
    grid = pv.UnstructuredGrid(np.c_[np.full(len(cells), 4), cells].ravel(),
                               np.full(len(cells), int(pv.CellType.TETRA), dtype=np.uint8), x)
    boundary = _TetrahedralBoundary(grid)
    low = positions[:, 2].min()
    source = x[cells[:, 1:]] - x[cells[:, 0, None]]
    for scale in (1.25, 10.):
        w = base.copy()
        w[:, 2] = low + (base[:, 2] - low) * scale
        w[fixed] = positions
        w, _ = untangle_local(x, cells, det, w, fixed, SimpleNamespace(checkpoint=lambda: None),
                              .4, max_bad_cells=128, max_vertices=256, max_affected=12000,
                              minimum_z=low-.04, defer_large_solve=True)
        assert w is not None and w[:, 2].min() >= low-.04
        np.testing.assert_array_equal(w[fixed], positions)
        edges = w[cells[:, 1:]] - w[cells[:, 0, None]]
        assert np.all(np.linalg.det(edges) / det > .05)
        gradient = np.linalg.solve(source, edges[:, :, 2, None])[..., 0]
        normals = gradient / np.linalg.norm(gradient, axis=1)[:, None]
        _, stats = coherent_vertex_normals(x, cells, normals, abs(det))
        assert stats['minimum_forward_normal_cosine'] > 1e-6
        report = {}
        failure = _support_transition(boundary.mesh(w), settings, initial_bed=True, diagnostics=report)
        if scale == 1.25:
            assert failure is not None and failure[0] == pytest.approx(13.2)
            assert report['excess_area_mm2'] == pytest.approx(.21830284455533663, abs=1e-7)
            assert report['excess_area_mm2'] > settings.line_width**2
        else:
            assert failure is None
