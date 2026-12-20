"""A centroid rank and a too-small planar search box can hide a real hit."""
import numpy as np
import pytest
import trimesh

from sn_slicer.field_substrate import _tilted_parent_support


class Audit:
    def checkpoint(self):
        pass


def contact(faces):
    vertices = np.asarray(faces, dtype=float).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=False)
    return _tilted_parent_support(np.array([0., 0., .4]), np.array([0., 0., 1.]),
                                  .4, .02, mesh, Audit())


def test_long_face_survives_dense_nearer_centroids():
    # The nearby triangles lie in the corners of the query square outside
    # the valid radius. The large face reaches the disk at (0.8, 0, 0).
    corners = [[[1., 1., 0.], [1.+i/1000, 1., 0.], [1., 1.01, 0.]]
               for i in range(1, 66)]
    long_face = [[.8, 0., 0.], [12., 0., 0.], [12., .1, 0.]]
    assert not contact(corners)
    assert contact([long_face])
    assert contact(corners + [long_face])


@pytest.mark.parametrize('offset, expected', [(-.0002, True), (.0002, False)])
def test_planar_radius_includes_full_length_tolerance(offset, expected):
    x = np.sqrt((3*.4+.02)**2-.4**2) + offset
    assert contact([[[x, 0., 0.], [x+.1, 0., 0.], [x, .1, 0.]]]) is expected
