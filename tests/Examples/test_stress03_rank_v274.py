"""Stress 03 .273 20261220T011055-62dd2d35 event 23, cell 1283.
Native normalized retry recovered. Repeat the actual first rejected worker
output to check the separate exhausted-mode diagnostic.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings


def test_repeated_rank_failure_announces_only_real_retry(tmp_path, monkeypatch):
    with np.load(Path(__file__).parent / 'fixtures/stress03_rank_v274.npz') as data:
        mesh = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
        points, cells = data['points'], data['cells']
    calls, messages = [], []

    def worker(command, **kwargs):
        calls.append(command)
        folder = Path(kwargs['cwd'])
        np.savez(folder / 'output.npz', points=points, cells=cells)
        (folder / 'response.json').write_text(json.dumps(dict(status='ok')))
        return SimpleNamespace(returncode=0, poll=lambda: 0)

    monkeypatch.setattr(meshing.subprocess, 'Popen', worker)
    audit = SimpleNamespace(directory=tmp_path, checkpoint=lambda: None,
                            emit=lambda stage, message, **kw: messages.append(message))
    with pytest.raises(PlanningError) as failure:
        meshing.tetrahedralize(mesh, Settings(), audit)
    assert failure.value.code == 'FIELD_DOMAIN_CONDITIONING'
    assert len(calls) == 2 and calls[-1][-1] == 'normalized-quality'
    assert sum(message.startswith('Retrying') for message in messages) == 1
    details = failure.value.details
    assert details['attempted_modes'] == ['normalized-quality', 'quality']
    assert details['kinematics_evaluated'] is False
    assert details['bad_cells'] == 1
    with np.load(details['diagnostic']) as saved:
        np.testing.assert_array_equal(saved['bad_cells'], [1283])
        sigma = saved['singular_values'][1283]
        assert sigma[-1] <= details['rank_relative_threshold'] * sigma[0]
