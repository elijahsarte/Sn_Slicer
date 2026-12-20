"""Stress 03 .273 run 20261220T011055-62dd2d35, frame 7, event 29574.
Actual first worker result, quality overflow and v320 reordered native result.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing
from sn_slicer.config import Settings
from sn_slicer.field import _check_source_inverse


def test_zero_volume_retry_is_a_new_checked_domain(tmp_path, monkeypatch):
    fixtures = Path(__file__).parent / 'fixtures'
    with np.load(fixtures / 'stress03_timeout_v277.npz') as data:
        vertices = data['vertices'][:, [2, 0, 1]]
        mesh = trimesh.Trimesh(vertices, data['faces'], process=False)
    with np.load(fixtures / 'stress03_zero_volume_v280.npz') as data:
        recorded = dict(data)
    calls = []

    def replay(command, **kwargs):
        folder = Path(kwargs['cwd'])
        mode = command[6] if len(command) > 6 else 'quality'
        calls.append(mode)
        if mode == 'quality':
            result = dict(status='cell_limit', count=63553, limit=50000)
        else:
            with np.load(folder / 'input.npz') as sent:
                expected = vertices if len(calls) == 1 else vertices[np.lexsort(vertices.T)]
                np.testing.assert_array_equal(sent['vertices'], expected)
                np.testing.assert_array_equal(sent['vertices'][sent['faces']], mesh.triangles)
            prefix = '' if len(calls) == 1 else 'retry_'
            np.savez(folder/'output.npz', points=recorded[prefix+'points'], cells=recorded[prefix+'cells'])
            result = dict(status='ok')
        (folder/'response.json').write_text(json.dumps(result))
        return SimpleNamespace(returncode=0, poll=lambda: 0)

    monkeypatch.setattr(meshing.subprocess, 'Popen', replay)
    audit = SimpleNamespace(directory=tmp_path, checkpoint=lambda: None, emit=lambda *a, **kw: None)
    budget = meshing.MeshingAllowance(24.98026721199676)
    budget.quality_overflowed = True
    budget.variant_slots = 3
    points, cells = meshing.tetrahedralize_variant(mesh, Settings(), audit, (0, 1, 2), budget)
    assert calls == ['unrefined', 'unrefined']
    with np.load(next(tmp_path.glob('tetgen-invalid-domain-*.npz'))) as rejected:
        x, c = rejected['points'], rejected['cells']
        det = np.linalg.det(x[c[:, 1:]] - x[c[:, 0, None]])
        np.testing.assert_array_equal(np.flatnonzero(det == 0), [32514])
    assert len(cells) == 32949
    edges = points[cells[:, 1:]] - points[cells[:, 0, None]]
    _check_source_inverse(edges)
    assert np.all(np.linalg.det(edges) > 0)
    assert np.linalg.det(edges).sum()/6 == pytest.approx(mesh.volume, rel=1e-6)
