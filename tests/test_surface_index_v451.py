import numpy as np
import trimesh

from sn_slicer.field import _nearest_field_faces
from sn_slicer.proximity import SurfaceIndex


class _Audit:
    def checkpoint(self):
        pass


def _sample_points(mesh):
    rng = np.random.default_rng(444)
    triangles = mesh.triangles
    face_ids = rng.integers(0, len(triangles), 96)
    weights = rng.random((96, 3))
    weights /= weights.sum(axis=1, keepdims=True)
    on_surface = np.einsum('ij,ijk->ik', weights, triangles[face_ids])
    vertices = mesh.vertices[rng.integers(0, len(mesh.vertices), 32)].copy()
    expanded = rng.uniform(mesh.bounds[0] - 0.5, mesh.bounds[1] + 0.5, (128, 3))
    return np.vstack((on_surface, vertices, expanded))


def test_surface_index_matches_trimesh_closest_point():
    mesh = trimesh.creation.icosphere(subdivisions=3)
    points = _sample_points(mesh)
    expected = trimesh.proximity.closest_point(mesh, points)
    index = SurfaceIndex(mesh)
    first = index.closest_point(points)
    second = index.closest_point(points)
    for actual in (first, second):
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        np.testing.assert_array_equal(actual[2], expected[2])


def test_nearest_field_faces_matches_trimesh_with_cached_index():
    mesh = trimesh.creation.icosphere(subdivisions=4)
    rng = np.random.default_rng(445)
    faces = rng.integers(0, len(mesh.faces), 400)
    centers = (mesh.triangles_center[faces]
               + mesh.face_normals[faces] * rng.uniform(-0.2, 0.2, (len(faces), 1))
               + rng.uniform(-0.05, 0.05, (len(faces), 3)))
    expected = trimesh.proximity.closest_point(mesh, centers)[2]
    actual = _nearest_field_faces(mesh, centers, _Audit())
    np.testing.assert_array_equal(actual, expected)
