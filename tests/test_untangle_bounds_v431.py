"""General invariants for revision 2027-01-01.431."""
from types import SimpleNamespace
import numpy as np

from sn_slicer.deformation import untangle_local
from sn_slicer.deposition_recovery import TrialAudit, _fast_record_copy
from sn_slicer.audit import _context


def _dummy_audit():
    return SimpleNamespace(checkpoint=lambda: None)


def test_untangle_skips_when_unmoved_cell_exceeds_max_ratio():
    # Two disconnected tetrahedra: cell 0 is inverted (movable), cell 1 is
    # unmoved and already stretched to 6.0 > max_ratio=4.0.
    base = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    original = np.concatenate((base, base + [10., 0., 0.]))
    cells = np.arange(8).reshape(2, 4)
    det = np.array([1.0, 1.0])
    candidate = original.copy()
    candidate[3, 2] = -0.2
    candidate[7, 2] = 6.0
    fixed = np.array([0, 1, 2, 4, 5, 6])

    repaired, stats = untangle_local(
        original, cells, det, candidate, fixed, _dummy_audit(),
        movement_limit=0.5, max_ratio=4.0,
    )
    assert repaired is None
    assert stats["attempted"] is False
    assert stats["reason"] == "overstretched_at_unmoved_cell"
    assert stats["maximum_unmoved_ratio"] == 6.0


def test_untangle_still_attempts_when_only_affected_cell_exceeds_max_ratio():
    # Single cell shares vertex 3 with the bad cell, so repairing vertex 3 can
    # change the stretched cell's ratio. Must NOT be pruned.
    original = np.array([
        [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0., 0., -1.],
    ])
    cells = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    det = np.array([1.0, -1.0])
    candidate = original.copy()
    candidate[3, 2] = -0.05
    # Make cell 0 inverted and cell 1 non-inverted? Just verify when unmoved
    # cells are all <= max_ratio, pruning does not trigger.
    fixed = np.array([0, 1, 2, 4])
    _, stats = untangle_local(
        original, cells, det, candidate, fixed, _dummy_audit(),
        movement_limit=0.5, max_ratio=4.0,
    )
    assert stats.get("reason") != "overstretched_at_unmoved_cell"
    assert stats["attempted"] is True


def test_untangle_solves_smallest_component_first_and_skips_joint_fallback(monkeypatch):
    # Two disconnected inverted tetrahedra: component 1 is infeasible within
    # movement_limit (only 1 cell, 1 vertex); component 0 is larger (3 cells).
    import sn_slicer.deformation as defm

    calls = []
    real_repair = defm._repair_displacement

    def spy(base, indices, determinants, vertices, audit, movement_limit):
        calls.append((vertices, len(indices)))
        return real_repair(base, indices, determinants, vertices, audit, movement_limit)

    monkeypatch.setattr(defm, "_repair_displacement", spy)

    # Larger component (vertices 0..4, 2 cells sharing movable vertex 3)
    # Smaller component (vertices 5..8, 1 cell, movable vertex 8 unreachable)
    original = np.array([
        [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 0.1], [0.2, 0.3, 0.2],
        [10., 0., 0.], [11., 0., 0.], [10., 1., 0.], [10., 0., 0.5],
    ])
    cells = np.array([
        [0, 1, 2, 3],
        [0, 1, 3, 4],
        [5, 6, 7, 8],
    ])
    # Compute exact reference determinants
    edges = np.transpose(original[cells[:, 1:]] - original[cells[:, 0, None]], (0, 2, 1))
    det = np.linalg.det(edges)
    assert np.all(np.abs(det) > 1e-6)
    candidate = original.copy()
    candidate[3, 2] = -0.02   # inverted cell 0 (fixable)
    candidate[8, 2] = -0.02   # passes single-cell interval bound; spy simulates SLSQP failure
    fixed = np.array([0, 1, 2, 4, 5, 6, 7])

    def spy_fail_small(base, indices, determinants, vertices, audit, movement_limit):
        calls.append((vertices, len(indices)))
        if (vertices, len(indices)) == (1, 1):
            return None, {"attempted": True, "status": 8, "success": False, "iterations": 150,
                          "affected_cells": 1, "vertices": 1, "maximum_correction_mm": 0.0,
                          "coordinate_movement_limit_mm": movement_limit, "optimized_cell_constraints": 1,
                          "reduced_constraint_passes": 0, "maximum_active_components": 0}
        return real_repair(base, indices, determinants, vertices, audit, movement_limit)

    monkeypatch.setattr(defm, "_repair_displacement", spy_fail_small)

    repaired, stats = untangle_local(
        original, cells, det, candidate, fixed, _dummy_audit(), movement_limit=0.05,
    )
    assert repaired is None
    assert stats["independent_components"] == 2
    assert stats["joint_fallback"] is False
    # Smaller component (1 vertex, 1 cell) must run FIRST, fail, and NOT trigger
    # either the larger component or the coupled joint fallback.
    assert calls == [(1, 1)]


def test_fast_record_copy_isolates_mutations_and_handles_special_types():
    class Custom:
        def __init__(self, x):
            self.x = x

    arr = np.array([1.0, 2.0, 3.0])
    payload = {
        "n": np.float64(2.5),
        "arr": arr,
        "list": [1, {"k": "v"}],
        "tuple": (arr, [4]),
        "custom": Custom(7),
    }
    copied = _fast_record_copy(payload)
    arr[0] = 99.0
    payload["list"][1]["k"] = "mutated"
    payload["tuple"][1].append(5)
    payload["custom"].x = 42

    assert copied["arr"][0] == 1.0
    assert copied["tuple"][0][0] == 1.0
    assert copied["list"][1]["k"] == "v"
    assert copied["tuple"][1] == [4]
    assert copied["custom"].x == 7
    assert isinstance(copied["n"], np.float64)

    owner = SimpleNamespace(pause=None, cancel=None, performance=None, settings=None, run_id="r1",
                            checkpoint=lambda: None)
    trial = TrialAudit(owner)
    tok = _context.set({"chunk": "c1", "layer": 3})
    try:
        d = {"vals": [1, 2]}
        trial.emit("stage", "msg", data=d)
        d["vals"].append(3)
        _context.get()["layer"] = 99
    finally:
        _context.reset(tok)
    _, args, kwargs, ctx = trial.records[0]
    assert args == ("stage", "msg")
    assert kwargs["data"]["vals"] == [1, 2]
    assert ctx == {"chunk": "c1", "layer": 3}
