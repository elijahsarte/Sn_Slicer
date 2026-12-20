"""Stress 03 .273 run 20261220T011055-62dd2d35 events 11881, 13681, 15187."""
import json
from pathlib import Path
from types import SimpleNamespace

from sn_slicer.audit import PlanningError
from sn_slicer.preparation import _layout_decline


def test_parent_report_keeps_both_failed_child_layouts():
    core, complementary, parent = json.loads(
        (Path(__file__).parent / 'fixtures/stress03_nested_v276.json').read_text())
    assert core['code'] == 'FIELD_CHART_SEARCH'
    assert complementary['code'] == 'FIELD_SEARCH_TIME_LIMIT'
    assert parent['piece'] == 'chunk-002-chart-05'
    core['layout_kind'] = 'continuation_core'
    complementary['layout_kind'] = 'continuation_complementary'
    prior = dict(complementary, primary_layout_trials=[core, complementary])
    error = PlanningError(parent['code'], parent['message'], attachment_piece=parent['piece'],
                          rigid_chart_attempts=parent['chart_attempts'], earlier_layout_decline=prior)
    events = []
    audit = SimpleNamespace(emit=lambda *args, **kwargs: events.append(kwargs['data']))
    result = _layout_decline(error, parent['layout'], audit)
    saved = json.loads(json.dumps(result))
    assert saved.pop('earlier_layout_decline') == prior
    assert saved == parent
    assert events == [result]
