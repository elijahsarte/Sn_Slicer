from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.field import _nearest_field_faces


@pytest.mark.parametrize('count', [None, 1000, 33000])
def test_dense_queries_and_legacy_index_preserve_each_point(monkeypatch, count):
    tree = SimpleNamespace()
    if count is not None:
        tree.count = lambda box: count
    mesh = SimpleNamespace(vertices=np.zeros((1, 3)), referenced_vertices=[True],
                           faces=range(40000), triangles_tree=tree)
    calls = []

    def closest(mesh, points):
        calls.append(len(points))
        return None, None, points[:, 0]

    monkeypatch.setattr(trimesh.proximity, 'closest_point', closest)
    points = np.arange(257 * 3.).reshape(-1, 3)
    result = _nearest_field_faces(mesh, points, SimpleNamespace(checkpoint=lambda: None))
    np.testing.assert_array_equal(result, points[:, 0])
    assert max(calls) == {None: 16, 1000: 32, 33000: 1}[count]


def test_ties_and_shared_edges_retain_face_order():
    mesh = trimesh.creation.box()
    points = np.tile(np.vstack((mesh.vertices, mesh.triangles_center, [0., 0., 0.])), (14, 1))
    expected = np.concatenate([trimesh.proximity.closest_point(mesh, points[i:i+16])[2]
                               for i in range(0, len(points), 16)])
    actual = _nearest_field_faces(mesh, points, SimpleNamespace(checkpoint=lambda: None))
    np.testing.assert_array_equal(actual, expected)
