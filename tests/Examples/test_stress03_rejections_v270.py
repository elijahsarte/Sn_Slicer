"""Stress 03 .268 20261220T005512-3034dcfb layout 6 first chart.
Replay the 44 recorded decision rows, then substitute two fold rejections
to exercise preservation of the first failure across cyclic retries.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.field import RotationField
from sn_slicer.field_charts import _chart_rejection


def test_repaired_candidates_keep_support_failures_across_retries(monkeypatch):
    rows = json.loads((Path(__file__).parent / "fixtures/stress03_rejections_v270.json").read_text())

    def initialize(self, mesh, settings, audit, support, substrate, radial, fixed,
                   permutation, remaining):
        if permutation == (0, 1, 2):
            raise PlanningError("FIELD_NORMAL_CHART", "mixed rejection", candidates=rows)
        raise PlanningError("FIELD_FOLD", "later variant")

    monkeypatch.setattr(RotationField, "_initialize", initialize)
    audit = SimpleNamespace(checkpoint=lambda: None, emit=lambda *a, **kw: None)
    with pytest.raises(PlanningError) as failure:
        RotationField(None, Settings(), audit)
    assert failure.value.code == "FIELD_FOLD"
    first, second, third = _chart_rejection("original", failure.value)["mesh_variants"]
    assert first["code"] == "FIELD_NORMAL_CHART"
    assert first["candidate_rejections"] == {"volume": 38, "forward_normal": 1, "layer_overlap": 5}
    assert "candidates" not in first
    assert "candidate_rejections" not in second and "candidate_rejections" not in third
