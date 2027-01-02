"""Tests for zero-TetGen planar_chart recovery after FIELD_MESHER_PROCESS (.446)."""
import numpy as np
import pytest
import trimesh

from sn_slicer import preparation
from sn_slicer.audit import Audit, PlanningError
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings
from sn_slicer.field_charts import RigidChartField


def _box_on_substrate():
    parent = trimesh.creation.box(extents=(10.0, 10.0, 4.0))
    parent.apply_translation((0.0, 0.0, 2.0))
    child = trimesh.creation.box(extents=(6.0, 6.0, 4.0))
    child.apply_translation((0.0, 0.0, 6.0))
    support = np.array([[-2.0, -2.0, 4.0], [2.0, -2.0, 4.0], [2.0, 2.0, 4.0], [-2.0, 2.0, 4.0]])
    return Chunk(
        id="chunk-002",
        mesh=child,
        to_part=np.eye(4),
        parent="chunk-001",
        substrate=parent,
        support_points=support,
        classification={"field": True, "reason": "test"},
    )


def test_preparation_recovers_planar_chart_after_mesher_crash(tmp_path, monkeypatch):
    chunk = _box_on_substrate()
    settings = Settings(allow_planar_fallback=True, record_state=False)
    audit = Audit(settings, tmp_path)

    def _crash(*_args, **_kwargs):
        raise PlanningError("FIELD_MESHER_PROCESS", "Simulated native exit", exit_code=-6)

    monkeypatch.setattr("sn_slicer.field_charts.prepare_field_chart", _crash)
    monkeypatch.setattr(preparation, "conventional_paths", lambda *_a, **_k: iter(()))
    try:
        list(preparation._chunk_paths(chunk, settings, audit, None, allow_partition=False))
    finally:
        audit.close()
    events = (audit.directory / "events.jsonl").read_text(encoding="utf-8")
    assert "planar chart after a native mesher exit" in events


def test_preparation_propagates_mesher_crash_when_planar_fallback_disabled(tmp_path, monkeypatch):
    chunk = _box_on_substrate()
    settings = Settings(allow_planar_fallback=False, record_state=False)
    audit = Audit(settings, tmp_path)

    def _crash(*_args, **_kwargs):
        raise PlanningError("FIELD_MESHER_PROCESS", "Simulated native exit", exit_code=-6)

    monkeypatch.setattr("sn_slicer.field_charts.prepare_field_chart", _crash)
    try:
        with pytest.raises(PlanningError) as exc:
            list(preparation._chunk_paths(chunk, settings, audit, None, allow_partition=False))
        assert exc.value.code == "FIELD_MESHER_PROCESS"
    finally:
        audit.close()
