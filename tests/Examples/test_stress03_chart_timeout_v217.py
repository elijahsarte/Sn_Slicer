"""Geometry search deadline in .214 run 20261219T062055-5aedc478 event 23743."""
import json
from pathlib import Path

import pytest

from sn_slicer.audit import PlanningError
from sn_slicer import field_charts


def test_deadline_reports_the_active_geometry_proposal(monkeypatch):
    """Replay recorded clock and proposal indices, without inventing prior codes."""
    data = json.loads((Path(__file__).parent / 'fixtures' / 'stress03_chart_timeout_v217.json').read_text())
    now = [0.]
    monkeypatch.setattr(field_charts, 'monotonic', lambda: now[0])
    # No native meshing or motion. Only the deadline predicate is replayed.
    class Owner:
        def checkpoint(self):
            pass

    scoped = field_charts._ChartAudit(Owner(), data['details']['limit_s'])
    scoped.active_frame = data['frames'][-1]['proposal']
    now[0] = data['details']['limit_s'] - .01
    scoped.checkpoint()
    now[0] = data['details']['elapsed_s']
    with pytest.raises(PlanningError) as error:
        scoped.checkpoint()
    assert error.value.code == data['failure']
    assert error.value.details['active_frame'] == 10
    assert error.value.details['phase'] == data['details']['phase']
    assert error.value.details['bounded_search']
    assert error.value.details['machine_printability'] == 'undetermined'
    assert not error.value.details['kinematics_evaluated']
