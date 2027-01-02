"""Tests for revision 2027-01-01.436 Hadamard infeasibility precheck and deferral threshold."""
from types import SimpleNamespace
import numpy as np

from sn_slicer import deformation
from sn_slicer.deformation import untangle_local


def _audit():
    return SimpleNamespace(checkpoint=lambda: None)


def test_hadamard_precheck_skips_provably_unrecoverable_bad_cell():
    # Reference cell has |det| = 100.0; collapsed candidate sits near zero with
    # tiny movement_limit=0.01 so Hadamard upper bound << 0.05 * 100 = 5.0.
    original = np.array([
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    cells = np.array([[0, 1, 2, 3]])
    det = np.array([100.0])
    candidate = original.copy()
    candidate[3, 2] = 0.0  # degenerate zero-volume tetrahedron; edges length <= 10.0
    # Make edges small enough that even with movement_limit=0.01, (L1*L2*L3) < 5.0.
    candidate = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
    fixed = np.array([0, 1, 2])
    repaired, stats = untangle_local(
        original, cells, det, candidate, fixed, _audit(), movement_limit=0.01,
    )
    assert repaired is None
    assert stats["attempted"] is False
    assert stats["reason"] == "hadamard_infeasible_within_movement_limit"


def test_hadamard_precheck_allows_feasible_repair():
    original = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.1],
    ])
    cells = np.array([[0, 1, 2, 3]])
    det = np.array([0.1])
    candidate = original.copy()
    candidate[3, 2] = -0.02
    fixed = np.array([0, 1, 2])
    repaired, stats = untangle_local(
        original, cells, det, candidate, fixed, _audit(), movement_limit=0.1,
    )
    assert repaired is not None
    assert stats["success"] is True


def test_large_repair_matrix_threshold_is_tuned():
    assert deformation._LARGE_REPAIR_MATRIX == 45_000
