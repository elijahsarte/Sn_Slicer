"""Hollow chunks with a skin context keep the checked shell partition fallback."""
from types import SimpleNamespace

import numpy as np
import trimesh

from sn_slicer import hollow, hollow_solid, preparation
from sn_slicer.audit import PlanningError
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings


def test_hollow_skin_context_reaches_preformed_shell_partition(monkeypatch):
    settings = Settings(hollow=True, chunking=True, backend='builtin',
                        record_state=False, record_replay=False, visual_enabled=False)
    mesh = trimesh.creation.box([4., 4., 6.])
    chunk = Chunk('chunk-004', mesh, np.eye(4), substrate=mesh.copy(),
                  classification={'field': True}, skin_context=mesh.copy())
    hollow_mesh = mesh.copy()
    audit = SimpleNamespace(checkpoint=lambda: None, emit=lambda *a, **k: None)

    def fail_chart(*args):
        raise PlanningError('FIELD_CHART_SEARCH', 'No chart')

    def partition(part, values, owner, error, *, preformed_shell):
        assert preformed_shell and part.mesh is hollow_mesh
        yield 'checked partition'

    monkeypatch.setattr('sn_slicer.field_charts.prepare_field_chart', fail_chart)
    monkeypatch.setattr('sn_slicer.annular_chart.prepare_annular', lambda *a, **k: None)
    monkeypatch.setattr(hollow, 'sampled_shell_is_solid', lambda *a: False)
    monkeypatch.setattr(hollow_solid, 'prepare_hollow_solid', lambda *a: hollow_mesh)
    monkeypatch.setattr(preparation, '_partitioned_chunk_paths', partition)

    paths = preparation._chunk_paths(chunk, settings, audit, None)
    assert list(paths) == ['checked partition']
