"""Fallback membership proof must distinguish cavities and ambiguous solids."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.field_substrate import _parent_contains


def singular(points):
    raise FloatingPointError('unresolved ray')


def test_singular_ray_fallback_distinguishes_parent_cavity_and_open_boundary(monkeypatch):
    outer = trimesh.creation.box([6., 6., 6.])
    inner = trimesh.creation.box([2., 2., 2.])
    inner.invert()
    shell = trimesh.util.concatenate((outer, inner))
    monkeypatch.setattr(shell, 'contains', singular)
    probes = np.array([[0.,0.,0.], [2.,0.,0.], [4.,0.,0.], shell.vertices[0]])
    audit = SimpleNamespace(checkpoint=lambda: None)
    np.testing.assert_array_equal(_parent_contains(shell, probes, audit), [False, True, False, False])
    shell.update_faces(np.arange(len(shell.faces)-1))
    assert not _parent_contains(shell, probes, audit).any()


def test_fallback_honors_cancellation_and_keeps_unrelated_errors(monkeypatch):
    mesh = trimesh.creation.box()
    def cancel():
        raise RuntimeError('cancelled')
    audit = SimpleNamespace(checkpoint=cancel)
    monkeypatch.setattr(mesh, 'contains', singular)
    with pytest.raises(RuntimeError, match='cancelled'):
        _parent_contains(mesh, np.zeros((1,3)), audit)
    def unrelated(points):
        raise ValueError('invalid probe')
    monkeypatch.setattr(mesh, 'contains', unrelated)
    with pytest.raises(ValueError, match='invalid probe'):
        _parent_contains(mesh, np.zeros((1,3)), audit)
