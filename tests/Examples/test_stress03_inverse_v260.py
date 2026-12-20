"""Stress 03 .258 layout 3 run 20261219T235721-9bb4bd16, event 60."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.field import RotationField


def test_unstable_full_rank_cell_retries_before_field_construction(monkeypatch):
    import pyvista as pv

    points = np.load(Path(__file__).parent / 'fixtures/stress03_cell_25437_v260.npy')
    cells = np.arange(4)[None]
    edges = points[1:] - points[0]
    singular = np.linalg.svd(edges, compute_uv=False)
    assert singular[-1] > 3 * np.finfo(float).eps * singular[0]
    inverse = np.linalg.inv(edges.T)
    tail = np.einsum('ij,nj->ni', inverse, edges)
    assert np.max(np.abs(tail - np.eye(3))) > 1e-4
    tried = []

    def replay(mesh, settings, audit, permutation, remaining, **options):
        tried.append(permutation)
        return points.copy(), cells.copy()

    def unexpected(*args, **kwargs):
        pytest.fail('Unusable source inverse reached field construction')

    monkeypatch.setattr(meshing, 'tetrahedralize_variant', replay)
    monkeypatch.setattr(pv, 'UnstructuredGrid', unexpected)
    audit = SimpleNamespace(checkpoint=lambda: None, emit=lambda *args, **kwargs: None)
    cache = {}
    with pytest.raises(PlanningError) as error:
        RotationField(trimesh.creation.box(), Settings(), audit, _domain_cache=cache)
    assert error.value.code == 'FIELD_DOMAIN_CONDITIONING'
    assert error.value.details['machine_printability'] == 'undetermined'
    assert tried == [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    assert not cache
    for variant in error.value.details['mesh_variants']:
        np.testing.assert_array_equal(variant['inverse_witness']['edges'], edges)


def test_transformed_cached_cell_falls_back_to_fresh_meshing(monkeypatch):
    points = np.load(Path(__file__).parent / 'fixtures/stress03_cell_25437_v260.npy')
    mesh = trimesh.creation.box()
    cache = {(0, 1, 2): (mesh, points, np.arange(4)[None], None)}
    events = []

    class FreshMeshRequested(Exception):
        pass

    def fresh(*args, **kwargs):
        raise FreshMeshRequested

    monkeypatch.setattr(meshing, 'tetrahedralize_variant', fresh)
    audit = SimpleNamespace(checkpoint=lambda: None,
                            emit=lambda *args, **kw: events.append(kw.get('data', {})))
    with pytest.raises(FreshMeshRequested):
        RotationField(mesh, Settings(), audit, _domain_cache=cache, _chart_to_source=np.eye(4))
    assert any(event.get('cells') == [0] for event in events)


def test_rejected_inverse_preserves_replayable_source_edges():
    """A variant number and cell ID alone cannot reconstruct the failed inverse."""
    from sn_slicer.field import _check_source_inverse

    vertices = np.load(Path(__file__).parent / 'fixtures/stress03_cell_25437_v260.npy')
    edges = vertices[1:] - vertices[0]
    with pytest.raises(PlanningError) as caught:
        _check_source_inverse(np.stack([np.eye(3), edges]))
    witness = caught.value.details['inverse_witness']
    assert witness['cell'] == 1
    np.testing.assert_array_equal(witness['edges'], edges)
    with pytest.raises(PlanningError) as replay:
        _check_source_inverse(np.array([witness['edges']]))
    assert replay.value.details['inverse_witness']['maximum_error'] == witness['maximum_error']
    assert witness['maximum_error'] > caught.value.details['barycentric_tolerance']
