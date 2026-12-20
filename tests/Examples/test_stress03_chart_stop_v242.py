"""Replay the .233 diagnostic chart stop on the verified Stress 03 shell."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn_slicer import attachment_partition, preparation
from sn_slicer.audit import PlanningError
from sn_slicer.layer_schedule import SiblingScheduler


def test_later_layout_remains_available_after_piece_chart_timeout(monkeypatch):
    witness = json.loads((Path(__file__).parent/'fixtures/stress03_chart_stop_v242.json').read_text())
    chunk = SimpleNamespace(id='chunk-002')
    events = []
    audit = SimpleNamespace(emit=lambda *a,**k:events.append(k.get('data')),checkpoint=lambda:None)
    original = PlanningError('FIELD_MESHER_TIME_LIMIT','Unsplit chart exhausted')
    calls = []
    def prepare(chunk,settings,audit,pieces,layout,preformed_shell):
        calls.append(layout)
        if layout == 1:
            raise PlanningError(witness['code'],witness['message'],attachment_piece=witness['piece'],
                                rigid_chart_attempts=witness['chart_attempts'])
        raise PlanningError('FIELD_DOMAIN_INTERSECTION','Independent second rejection')
    monkeypatch.setattr(attachment_partition,'attachment_layouts',lambda *a:iter([[],[]]))
    monkeypatch.setattr(preparation,'_prepare_chart_pieces',prepare)
    with pytest.raises(PlanningError) as failure:
        next(preparation._partitioned_chunk_paths(chunk,None,audit,original,preformed_shell=True))
    assert failure.value is original
    assert calls == [1,2]
    assert original.details['partition_trials'][0] == witness
    assert original.details['partition_failure']['code'] == 'FIELD_DOMAIN_INTERSECTION'
    assert events == original.details['partition_trials']


def test_sibling_timeout_is_retained_and_unrelated_error_propagates():
    problem = PlanningError('FIELD_SEARCH_TIME_LIMIT','Chart exhausted')
    def fill(count):
        raise problem
    audit = SimpleNamespace(emit=lambda *a,**k:None)
    scheduler = SimpleNamespace(geometry_failures={},p=SimpleNamespace(audit=audit),
                                stream=lambda chunk:SimpleNamespace(fill=fill))
    chunk = SimpleNamespace(id='chunk-003')
    assert not SiblingScheduler._fill_option(scheduler,chunk,1)
    assert scheduler.geometry_failures[chunk.id] is problem
    problem = PlanningError('FIELD_MESHER_PROCESS','Abnormal worker exit')
    with pytest.raises(PlanningError) as failure:
        SiblingScheduler._fill_option(scheduler,chunk,1)
    assert failure.value is problem
