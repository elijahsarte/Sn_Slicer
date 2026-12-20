"""The recovery must prove closure without connecting endpoints by distance."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import PlanningError
from sn_slicer.geometry import section


def force_open_path(monkeypatch, mesh):
    # Simulate a disconnected coordinate-based path on a real surface.
    path = SimpleNamespace(discrete=[np.array([[0., 0., 0.], [1., 0., 0.]])])
    monkeypatch.setattr(mesh, 'section', lambda **kwargs: path)


@pytest.mark.parametrize('damage', ['missing', 'duplicate', 'reverse'])
def test_inconsistent_crossing_edge_graph_stays_rejected(monkeypatch, damage):
    mesh = trimesh.creation.box([4., 4., 2.])
    faces = mesh.faces.copy()
    cut = np.flatnonzero(np.ptp(mesh.vertices[faces, 2], axis=1) > 0)[0]
    if damage == 'missing':
        mesh.faces = np.delete(faces, cut, axis=0)
    elif damage == 'duplicate':
        mesh.faces = np.vstack([faces, faces[cut]])
    else:
        faces[cut] = faces[cut, ::-1]
        mesh.faces = faces
    force_open_path(monkeypatch, mesh)
    with pytest.raises(PlanningError) as failure:
        section(mesh, 0.)
    assert failure.value.code == 'OPEN_CONTOUR'


def test_edge_cycles_keep_holes_and_positive_side(monkeypatch):
    outer = trimesh.creation.box([4., 4., 4.])
    inner = trimesh.creation.box([2., 2., 2.])
    inner.invert()
    mesh = trimesh.util.concatenate([outer, inner])
    force_open_path(monkeypatch, mesh)
    for height in (-1., 0.):
        cut = section(mesh, height)
        assert cut.area == 12 and len(cut.interiors) == 1
    assert section(mesh, 1.).area == 16
