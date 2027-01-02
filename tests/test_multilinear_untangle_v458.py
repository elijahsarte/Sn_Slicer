import numpy as np

from sn_slicer.deformation import untangle_local


class _Audit:
    def checkpoint(self):
        pass


def test_exact_multilinear_bound_rejects_infeasible_1_and_2_vertex_cells_without_slsqp(monkeypatch):
    # Force any SLSQP call to raise so we prove early exact rejection fires.
    def fail_minimize(*args, **kwargs):
        raise AssertionError("SLSQP must not run on a provably infeasible cell")

    import sn_slicer.deformation as deformation
    monkeypatch.setattr(deformation, "minimize", fail_minimize)

    original = np.array([
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
    ])
    cells = np.array([[0, 1, 2, 3]])
    det = np.array([np.linalg.det((original[cells[0, 1:]] - original[cells[0, 0]]).T)])

    # 1 movable vertex (vertex 0): moving it by 0.01 in each axis cannot restore det >= 0.0509.
    cand_1 = original.copy()
    cand_1[3, 2] = 0.0
    repaired, stats = untangle_local(original, cells, det, cand_1, fixed=np.array([1, 2, 3]), audit=_Audit(), movement_limit=0.01)
    assert repaired is None
    assert stats["attempted"] is False
    assert stats["reason"] == "hadamard_infeasible_within_movement_limit"

    # 2 movable vertices (vertices 0 and 3) with negative sign cell: cannot reach target within 0.005.
    cand_2 = original.copy()
    cand_2[3, 2] = -0.02
    repaired2, stats2 = untangle_local(original, cells, det, cand_2, fixed=np.array([1, 2]), audit=_Audit(), movement_limit=0.005)
    assert repaired2 is None
    assert stats2["attempted"] is False
    assert stats2["reason"] == "hadamard_infeasible_within_movement_limit"


def test_exact_multilinear_bound_allows_feasible_repair():
    original = np.array([
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
    ])
    cells = np.array([[0, 1, 2, 3]])
    det = np.array([np.linalg.det((original[cells[0, 1:]] - original[cells[0, 0]]).T)])
    cand = original.copy()
    cand[3, 2] = 0.01
    repaired, stats = untangle_local(original, cells, det, cand, fixed=np.array([0, 1, 2]), audit=_Audit(), movement_limit=0.1)
    assert repaired is not None
    assert stats["success"] is True
    new_det = np.linalg.det((repaired[cells[0, 1:]] - repaired[cells[0, 0]]).T)
    assert new_det / det[0] >= 0.0509
