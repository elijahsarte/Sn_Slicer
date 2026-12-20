"""Stress 04 .220 run 20261219T065905-e5c68824, chunk-003 frame 15."""
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from sn_slicer import field_charts, preparation
from sn_slicer.audit import Audit, PlanningError
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings


def test_expired_initial_search_can_try_checked_partition(tmp_path, monkeypatch):
    base = Path(__file__).parent/'fixtures'
    with np.load(base/'stress04_chart_v236.npz') as data:
        mesh = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
        meta = json.loads(str(data['metadata']))
    with np.load(base/'stress04_parent_v232.npz') as data:
        parent = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
    settings = Settings.model_validate(meta['settings']).model_copy(update={
        'record_state':False, 'record_replay':False, 'visual_enabled':False})
    chunk = Chunk('chunk-003', mesh, np.eye(4), parent='chunk-002', substrate=parent,
                  classification={'field':True})
    audit = Audit(settings,tmp_path)
    info = meta['details']
    now = [0.]
    monkeypatch.setattr(field_charts, 'monotonic', lambda: now[0])

    def replay(chunk, settings, scoped):
        scoped.active_frame = info['active_frame']
        scoped.completed_attempts = info['rigid_chart_attempts']
        now[0] += info['elapsed_s']
        scoped.checkpoint()

    # Stop at the shell gate. No native erosion or fabricated accepted paths.
    calls = []
    def shell(source, settings, audit):
        calls.append(source)
        raise PlanningError('FIELD_SHELL_GEOMETRY', 'diagnostic stop')

    monkeypatch.setattr(field_charts, '_search_field_chart', replay)
    monkeypatch.setattr('sn_slicer.hollow.sampled_shell_is_solid', shell)
    try:
        for eligible in (False, True):
            with pytest.raises(PlanningError) as error:
                next(preparation._chunk_paths(chunk, settings, audit, preparation._LayerControl(),
                                              allow_partition=eligible))
            assert error.value.code == 'FIELD_SEARCH_TIME_LIMIT'
            assert error.value.details['active_frame'] == 15
            assert error.value.details['rigid_chart_attempts'] == info['rigid_chart_attempts']
            assert len(calls) == int(eligible)
        assert calls[0] is mesh
        assert error.value.details['partition_shell']['code'] == 'FIELD_SHELL_GEOMETRY'
    finally:
        audit.close()
