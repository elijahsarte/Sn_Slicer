"""Stress 03 .273 run 20261220T011055-62dd2d35, nested piece 05/05, layout 3.
Replay recorded gate results in chart 5, cyclic order (1,2,0), before motion.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.field import RotationField
from sn_slicer.field_charts import _chart_rejection


def test_nested_chart_retains_smallest_observed_overlap_failure(monkeypatch):
    rows = json.loads((Path(__file__).parent / 'fixtures/stress03_overlap_v281.json').read_text())

    def reject(self, *args):
        candidates = rows if args[7] == (1, 2, 0) else []
        raise PlanningError('FIELD_REQUIRES_SUPPORT' if candidates else 'FIELD_NORMAL_CHART', 'mixed gates', candidates=candidates)

    monkeypatch.setattr(RotationField, '_initialize', reject)
    with pytest.raises(PlanningError) as error:
        RotationField(None, Settings(), SimpleNamespace(checkpoint=lambda: None, emit=lambda *a, **k: None))
    variants = _chart_rejection(5, error.value)['mesh_variants']
    assert 'minimum_excess_witness' not in variants[0]
    assert variants[1]['candidate_rejections'] == dict(substrate=8, volume=18, layer_overlap=18)
    witness = variants[1]['minimum_excess_witness']
    original = rows[witness['candidate_index']]
    assert original['sequence'] == 10693
    assert witness['unsupported_section'] == original['unsupported_section']
    assert witness['unsupported_section']['excess_area_mm2'] == .20521698901717755 > .45**2
    assert witness['distance_smoothing'] == .01
    assert witness['build_coordinate_scale'] == 2.
    assert 'repair' not in witness
