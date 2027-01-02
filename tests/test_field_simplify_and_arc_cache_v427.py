"""Regression tests for .427 boundary cleanup guards and cached affine arc preflight."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import field as field_mod
from sn_slicer import field_charts
from sn_slicer.audit import PlanningError
from sn_slicer.circle_path import affine_arc_excluded, affine_arc_gap_exceeded
from sn_slicer.config import Settings, default_machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.planner import Planner


class _RecordingAudit:
    def __init__(self):
        self.events = []

    def checkpoint(self):
        pass

    def emit(self, stage, message, level="INFO", data=None, **kwargs):
        self.events.append((stage, message, level, data))

    def set_state(self, *args, **kwargs):
        pass


def test_self_intersection_cleanup_rejects_topology_change_or_large_displacement(monkeypatch):
    box = trimesh.creation.box(extents=(4.0, 4.0, 4.0))
    # Two separated small boxes simulate a split/pinched result with tiny volume delta.
    # First test topology change (euler 2 -> 4, components 1 -> 2).
    split_mesh = trimesh.util.concatenate([
        box,
        trimesh.creation.box(extents=(1e-3, 1e-3, 1e-3)).apply_translation([5.0, 0.0, 0.0]),
    ])
    # Second test same topology/components and tiny volume delta, but > tolerance shift.
    shifted = box.copy()
    shifted.apply_translation([1e-3, 0.0, 0.0])

    calls = {"count": 0}

    def fake_tet(mesh, settings, audit, permutation, remaining, **kwargs):
        calls["count"] += 1
        raise RuntimeError("The input surface mesh contain self-intersections.")

    monkeypatch.setattr("sn_slicer.meshing.tetrahedralize_variant", fake_tet)
    monkeypatch.setattr("sn_slicer.solid_boolean.simplify_boundary", lambda m, t: split_mesh)

    settings = Settings(instruction_shortcut_version=5)
    audit = _RecordingAudit()
    with pytest.raises(PlanningError) as exc_info:
        field_mod.RotationField(box, settings, audit)
    err = exc_info.value
    assert err.code == "FIELD_DOMAIN_INTERSECTION"
    assert err.details["euler_before"] == 2
    assert err.details["euler_after"] == 4
    assert err.details["components_before"] == 1
    assert err.details["components_after"] == 2

    monkeypatch.setattr("sn_slicer.solid_boolean.simplify_boundary", lambda m, t: shifted)
    with pytest.raises(PlanningError) as exc_info2:
        field_mod.RotationField(box, settings, audit)
    err2 = exc_info2.value
    assert err2.code == "FIELD_DOMAIN_INTERSECTION"
    assert err2.details["euler_before"] == err2.details["euler_after"] == 2
    assert err2.details["components_before"] == err2.details["components_after"] == 1
    assert err2.details["max_surface_displacement_mm"] > err2.details["tolerance"]


def test_field_substrate_unresolved_is_recoverable_in_chart_search():
    assert "FIELD_SUBSTRATE_UNRESOLVED" in field_charts.RECOVERABLE


def test_affine_arc_gap_exceeded_and_per_edge_cache(monkeypatch):
    curve = {
        "center": np.array([0.0, 0.0, 0.0]),
        "normal": np.array([0.0, 0.0, 1.0]),
        "radius": 10.0,
        "direction": 1.0,
        "fit_error_mm": 0.005,
    }
    start = np.array([10.0, 0.0, 0.0])
    end = np.array([0.0, 10.0, 0.0])
    limit = 0.035

    assert affine_arc_gap_exceeded(curve, start, end, limit) is True
    assert affine_arc_excluded(curve, start, end, limit, np.zeros(6), np.array([1., 0., 0., 0., 0., 0.]), (0, 1, 2)) is True
    assert affine_arc_excluded(curve, start, end, limit, np.zeros(6), np.array([0., 0., 0., 1., 0., 0.]), (0, 1, 2)) is False

    # Build a minimal Planner stub using a real wrist-sequenced machine.
    from sn_slicer.config import load_machine
    machine = load_machine("examples/stress_15/profiles/01.json")
    kin = Kinematics(machine)
    assert kin.wrist_sequence
    settings = Settings(chord_tolerance=0.04, position_tolerance=0.08)
    audit = _RecordingAudit()
    planner = object.__new__(Planner)
    planner.machine = machine
    planner.kinematics = kin
    planner.settings = settings
    planner.audit = audit
    planner._curve = curve
    planner.current_point = start.copy()
    planner.q = kin.home.copy()

    # Track calls to affine_arc_gap_exceeded and ensure frames are never even touched.
    import sn_slicer.circle_path as cp_mod
    real_fn = cp_mod.affine_arc_gap_exceeded
    gap_calls = {"n": 0}

    def counted(*args, **kwargs):
        gap_calls["n"] += 1
        return real_fn(*args, **kwargs)

    monkeypatch.setattr(cp_mod, "affine_arc_gap_exceeded", counted)

    class _BoomPose:
        q = kin.home.copy()

        @property
        def frames(self):
            raise AssertionError("frames must not be accessed when affine arc is already excluded")

    cache = {}
    cand = SimpleNamespace(pose=_BoomPose())
    for _ in range(5):
        assert planner._align_clearance_pose(
            cand, start, source_endpoint=end, support_cache=cache
        ) is False

    assert gap_calls["n"] == 1
    rejected = [e for e in audit.events if e[0] == "alignment_preflight_rejected"]
    assert len(rejected) == 1
    assert rejected[0][3] == {"affine_arc_bound": True}

    # Verify arbitrary non-wrist machines also reuse the cached midpoint test and dedup events.
    non_wrist = default_machine()
    nw_kin = Kinematics(non_wrist)
    assert not nw_kin.wrist_sequence
    nw_audit = _RecordingAudit()
    nw_planner = object.__new__(Planner)
    nw_planner.machine = non_wrist
    nw_planner.kinematics = nw_kin
    nw_planner.settings = settings
    nw_planner.audit = nw_audit
    nw_planner._curve = curve
    nw_planner.current_point = start.copy()
    nw_planner.q = nw_kin.home.copy()
    nw_planner._actual_point = lambda: start.copy()

    nw_q = nw_kin.home.copy()
    nw_q[0] += 1.0  # pure affine translation
    nw_pose = nw_kin.forward(nw_q)
    nw_cand = SimpleNamespace(pose=nw_pose)
    gap_calls["n"] = 0
    nw_cache = {}
    for _ in range(4):
        assert nw_planner._align_clearance_pose(
            nw_cand, start, source_endpoint=end, support_cache=nw_cache
        ) is False
    assert gap_calls["n"] == 1
    nw_rejected = [e for e in nw_audit.events if e[0] == "alignment_preflight_rejected"]
    assert len(nw_rejected) == 1
    assert nw_rejected[0][3] == {"affine_arc_bound": True}
