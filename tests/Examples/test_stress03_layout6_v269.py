"""Stress 03 chunk 002 layout 6, first piece, strength .125, .268 run
20261220T005512-3034dcfb. Captured again on .269 in artifacts/v292.
"""
from pathlib import Path

import numpy as np
import pytest

from sn_slicer.chunks import _support_transition
from sn_slicer.config import Settings
from sn_slicer.field import _TetrahedralBoundary
from sn_slicer.field_normals import coherent_vertex_normals, propose_forward_heights


def test_repaired_forward_conflict_still_fails_layer_overlap():
    pv = pytest.importorskip("pyvista")
    settings = Settings(layer_height=.4, line_width=.45, chord_tolerance=.04, max_overhang=45.)
    with np.load(Path(__file__).parent / "fixtures/stress03_layout6_v269.npz") as data:
        x, c, w, f, det = (data[k] for k in ("original", "cells", "warped", "fixed", "old_det"))
    source = x[c[:, 1:]] - x[c[:, 0, None]]

    def check(p):
        edges = p[c[:, 1:]] - p[c[:, 0, None]]
        assert np.all(np.linalg.det(edges) / det > .05)
        g = np.linalg.solve(source, edges[:, :, 2, None])[..., 0]
        normals = g / np.linalg.norm(g, axis=1)[:, None]
        return coherent_vertex_normals(x, c, normals, abs(det))[1]

    stats = check(w)
    assert stats["unresolved_vertices"] == [8669]
    rooted, info = propose_forward_heights(x, c, w, f, stats["forward_conflicts"],
                                           0., settings.chord_tolerance, anchor=True)
    assert info["affected_cells"] == 122
    rooted[:, 2] *= 8.
    np.testing.assert_array_equal(rooted[f], w[f])
    assert check(rooted)["minimum_forward_normal_cosine"] > 1e-6
    grid = pv.UnstructuredGrid(np.c_[np.full(len(c), 4), c].ravel(),
                               np.full(len(c), int(pv.CellType.TETRA), dtype=np.uint8), x)
    report = {}
    transition = _support_transition(_TetrahedralBoundary(grid).mesh(rooted), settings,
                                     diagnostics=report)
    assert transition is not None and transition[0] == pytest.approx(.8)
    assert report["excess_area_mm2"] == pytest.approx(.23602488541908143, abs=1e-6)
    assert report["excess_area_mm2"] > settings.line_width**2
