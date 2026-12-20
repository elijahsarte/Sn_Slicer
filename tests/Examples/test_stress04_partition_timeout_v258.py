"""Stress 04 .255 production event 2469. Replay the fallback boundary only."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import annular_chart, field_charts, hollow, hollow_solid, preparation
from sn_slicer.audit import PlanningError
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings


@pytest.mark.parametrize('expired', [False, True])
def test_chart_deadline_preserves_attempts_and_respects_owner(monkeypatch, expired):
    record = json.loads((Path(__file__).parent / 'fixtures/stress04_partition_timeout_v258.json').read_text())
    details = record['data'].copy()
    mesh = trimesh.creation.box()
    chunk = Chunk(details.pop('chunk'), mesh, np.eye(4), substrate=mesh, classification={'field': True})
    settings = Settings(hollow=True, chunking=True, backend='builtin')
    timeout = PlanningError('FIELD_SEARCH_TIME_LIMIT', 'Initial chart expired', **details)
    owner = PlanningError('FIELD_SEARCH_TIME_LIMIT', 'Owner expired')
    events = []
    shell = mesh.copy()

    def stop(*args):
        raise timeout

    def checkpoint():
        if expired:
            raise owner

    def partition(part, settings, audit, error, *, preformed_shell):
        assert error is timeout and preformed_shell
        assert part.mesh is shell and chunk.mesh is mesh
        yield 'partition reached'

    audit = SimpleNamespace(checkpoint=checkpoint, emit=lambda stage, *a, **kw: events.append((stage, kw['data'])))
    monkeypatch.setattr(annular_chart, 'prepare_annular', lambda *args: None)
    monkeypatch.setattr(field_charts, 'prepare_field_chart', stop)
    monkeypatch.setattr(hollow, 'sampled_shell_is_solid', lambda *args: False)
    monkeypatch.setattr(hollow_solid, 'prepare_hollow_solid', lambda *args: shell)
    monkeypatch.setattr(preparation, '_partitioned_chunk_paths', partition)
    paths = preparation._chunk_paths(chunk, settings, audit, None)
    if expired:
        with pytest.raises(PlanningError) as error:
            next(paths)
        assert error.value is owner
        assert not events
    else:
        assert list(paths) == ['partition reached']
        assert events == [(record['stage'], record['data'])]
        assert details['active_frame'] == 15
        assert len(details['rigid_chart_attempts']) == 16
        assert not details['kinematics_evaluated']
