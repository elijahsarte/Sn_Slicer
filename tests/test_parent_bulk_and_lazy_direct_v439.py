"""Tests for revision 2027-01-01.439 bulk intersection_v and lazy DirectLeastSquares."""
from types import SimpleNamespace
import numpy as np

from sn_slicer.field_substrate import _parent_inverse_rows
from sn_slicer.deformation import GradientDeformation


def test_parent_inverse_rows_uses_intersection_v_for_batch_64():
    called = []

    class FakeTree:
        def intersection_v(self, lo, hi):
            called.append(len(lo))
            return np.zeros(len(lo), dtype=np.intp), np.ones(len(lo), dtype=np.intp)

        def intersection(self, bounds):
            return iter([0])

    inverse = np.array([np.eye(3)])
    base = np.array([[0.0, 0.0, 0.0]])
    pts = np.full((64, 3), [0.1, 0.1, 0.1])
    rows = list(_parent_inverse_rows(FakeTree(), inverse, base, pts))
    assert called == [64]
    assert len(rows) == 64
    assert all(r is not None and r[0] == 0 for r in rows)


def test_gradient_deformation_lazily_attempts_direct_on_second_solve(monkeypatch):
    import sn_slicer.field_operators as fops

    attempts = []

    class SpyDirect:
        def __init__(self, op):
            attempts.append(op.shape)
            self.factor = None

        def solve(self, rhs):
            return None

    monkeypatch.setattr(fops, "DirectLeastSquares", SpyDirect)
    original = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ])
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    edges = np.transpose(original[cells[:, 1:]] - original[cells[:, 0, None]], (0, 2, 1))
    det = np.linalg.det(edges)
    fixed = np.array([0, 1, 2])
    solver = GradientDeformation(original, cells, edges, det, fixed, original[fixed], direct=False)
    rot = np.broadcast_to(np.eye(3), (len(cells), 3, 3))
    audit = SimpleNamespace(checkpoint=lambda: None)

    w1, _ = solver.solve(rot, audit)
    assert w1 is not None and attempts == []
    w2, _ = solver.solve(rot, audit)
    assert w2 is not None and len(attempts) == 1
    w3, _ = solver.solve(rot, audit)
    assert w3 is not None and len(attempts) == 1
