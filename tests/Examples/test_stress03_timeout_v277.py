"""Stress 03 .273 run 20261220T011055-62dd2d35, event 29580.
Actual worker boundary and timeout allowance. A simulated clock replaces
the timed-out normalized-quality worker to test its evidence deterministically.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings


def test_normalized_retry_timeout_carries_replay_settings(tmp_path, monkeypatch):
    with np.load(Path(__file__).parent / 'fixtures/stress03_timeout_v277.npz') as data:
        mesh = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
        holes = data['holes']
    assert len(mesh.faces) == 25418 and len(mesh.vertices) == 12703
    now = [0.]
    limit = 10.130091052498756
    audit = SimpleNamespace(directory=tmp_path, checkpoint=lambda: None)
    monkeypatch.setattr(meshing, 'time', SimpleNamespace(monotonic=lambda: now[0]))

    def worker(command, **kwargs):
        assert command[-3:] == ['50000', '10000', 'normalized-quality']
        now[0] = limit + .01
        return SimpleNamespace(returncode=0, poll=lambda: 0)

    monkeypatch.setattr(meshing.subprocess, 'Popen', worker)
    with pytest.raises(PlanningError) as caught:
        meshing.tetrahedralize(mesh, Settings(), audit, _normalized_quality=True,
                               _deadline=limit, _tried={'unrefined': {}})
    assert caught.value.code == 'FIELD_MESHER_TIME_LIMIT'
    details = caught.value.details
    assert details['seconds'] == limit and details['worker_started']
    assert details['mode'] == 'normalized-quality'
    assert details['cell_limit'] == 50000 and details['steiner_limit'] == 10000
    with np.load(details['input_mesh']) as saved:
        np.testing.assert_array_equal(saved['vertices'], mesh.vertices)
        np.testing.assert_array_equal(saved['faces'], mesh.faces)
        np.testing.assert_array_equal(saved['holes'], holes)
