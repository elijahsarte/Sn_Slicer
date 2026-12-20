"""Stress 03 .273 20261220T011055-62dd2d35 events 29579–29580.
Replay the native worker frame before undoing the cyclic permutation.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.config import Settings
from sn_slicer.field import _check_source_inverse
from sn_slicer.meshing import MeshingAllowance, tetrahedralize_variant


def test_native_overflow_then_rank_loss_can_reindex_the_same_boundary(tmp_path):
    pytest.importorskip('tetgen')
    with np.load(Path(__file__).parent / 'fixtures/stress03_timeout_v277.npz') as data:
        vertices, faces = data['vertices'], data['faces']
    source = vertices[:, [2, 0, 1]]
    mesh = trimesh.Trimesh(source, faces, process=False)
    budget = MeshingAllowance(60.)
    budget.quality_overflowed = True
    budget.variant_slots = 2
    events = []
    audit = SimpleNamespace(directory=tmp_path, checkpoint=lambda: None,
                            emit=lambda *a, **kw: events.append(kw['data']))
    points, cells = tetrahedralize_variant(mesh, Settings(), audit, (1, 2, 0), budget)
    assert 0 < len(cells) <= 50000 and 0 < budget[0] < 60.
    edges = points[cells[:, 1:]] - points[cells[:, 0, None]]
    _check_source_inverse(edges)
    assert np.abs(np.linalg.det(edges)).sum()/6 == pytest.approx(mesh.volume, rel=1e-6)
    np.testing.assert_array_equal(mesh.vertices, source)
    np.testing.assert_array_equal(mesh.faces, faces)
    assert any(row.get('vertex_order') == 'zyx' and not row['boundary_changed'] for row in events)
