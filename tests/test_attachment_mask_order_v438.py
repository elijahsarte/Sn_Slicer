"""Regression tests for revision 2027-01-01.438 vertex-first _attachment_mask."""
from types import SimpleNamespace
import numpy as np
import trimesh

from sn_slicer.config import Settings
import sn_slicer.chunks as chunks_mod


def _audit():
    return SimpleNamespace(checkpoint=lambda: None, emit=lambda *a, **k: None)


def test_attachment_mask_queries_only_vertex_touching_centers(monkeypatch):
    # Two adjacent boxes sharing z=0 face: most faces of `branch` do NOT touch `core`.
    core = trimesh.creation.box(extents=(10.0, 10.0, 5.0))
    core.apply_translation((0.0, 0.0, -2.5))
    branch = trimesh.creation.box(extents=(10.0, 10.0, 5.0))
    branch.apply_translation((0.0, 0.0, 2.5))
    # Subdivide branch so it has many faces away from z=0.
    branch = branch.subdivide().subdivide()
    settings = Settings(layer_height=0.3, line_width=0.45, chord_tolerance=0.035, smoothing=True)

    calls = []
    real_sc = chunks_mod.surface_contacts

    def spy(mesh, points, tolerance, *args, **kwargs):
        calls.append(len(points))
        return real_sc(mesh, points, tolerance, *args, **kwargs)

    monkeypatch.setattr(chunks_mod, "surface_contacts", spy)
    mask = chunks_mod._attachment_mask(core, branch, settings, _audit())
    # Must call vertex check first, then a strictly smaller center check!
    assert len(calls) == 2
    assert calls[0] == len(branch.vertices)
    assert calls[1] < len(branch.faces)
    assert mask.any()
    # Every selected face must lie on z=0 with normal pointing -Z.
    assert np.allclose(branch.triangles_center[mask, 2], 0.0, atol=1e-6)
    assert np.all(branch.face_normals[mask, 2] < -0.99999)
