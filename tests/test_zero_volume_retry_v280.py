"""Conserved zero-cell domains may retry once. Other failures keep the original fallback."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial import Delaunay

from sn_slicer import meshing
from sn_slicer.config import Settings


@pytest.mark.parametrize('slots,conserved,expected', [
    (3, True, ['unrefined', 'unrefined', 'quality']),
    (1, True, ['unrefined', 'quality']),
    (3, False, ['unrefined', 'quality']),
])
def test_zero_cells_do_not_bypass_volume_or_consume_last_slot(tmp_path, monkeypatch, slots, conserved, expected):
    mesh = trimesh.creation.box()
    points = np.asarray(mesh.vertices)
    valid = Delaunay(points).simplices
    calls = []

    def worker(command, **kwargs):
        folder = Path(kwargs['cwd'])
        mode = command[6] if len(command) > 6 else 'quality'
        calls.append(mode)
        cells = valid
        if mode == 'unrefined':
            cells = np.vstack((valid if conserved else valid[:-1], [0, 1, 2, 3]))
        np.savez(folder/'output.npz', points=points, cells=cells)
        (folder/'response.json').write_text(json.dumps(dict(status='ok')))
        return SimpleNamespace(returncode=0, poll=lambda: 0)

    monkeypatch.setattr(meshing.subprocess, 'Popen', worker)
    allowance = meshing.MeshingAllowance(120.)
    allowance.variant_slots = slots
    allowance.quality_overflowed = True
    audit = SimpleNamespace(directory=tmp_path, checkpoint=lambda: None, emit=lambda *a, **kw: None)
    actual, cells = meshing.tetrahedralize_variant(mesh, Settings(), audit, (0, 1, 2), allowance)
    assert calls == expected
    np.testing.assert_array_equal(actual, points)
    np.testing.assert_array_equal(cells, valid)
