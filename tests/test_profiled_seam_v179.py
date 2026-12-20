"""Reconstructed synthetic profile fixture for the surviving seam tests."""
import numpy as np

from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.path_arrival import closed_wall_starts


def closed_profile():
    points = np.array([[0.,0.,0.],[1.,0.,0.],[1.,0.,2.],[0.,0.,2.],[0.,0.,0.]])
    path = PathSegment(points, 1, 'wall', .2, thickness=.2)
    mapped = MappedPath(points.copy(), np.tile([0.,1.,0.], (5,1)),
                        np.array([1.,1.1,1.2,.9,1.]), points.copy(),
                        np.array([1.,.9,1.05,1.,1.]))
    return path, mapped


def test_requested_seam_keeps_profile_pairs():
    path, mapped = closed_profile()
    options = list(closed_wall_starts(path, mapped, source_vertices=[2,1,2]))
    assert [o[0] for o in options] == [2,1]
    for vertex, _, values in options:
        indices = (np.arange(5)+vertex)%4
        for name in ('points', 'normals', 'source_points', 'volume_scales', 'thickness_scales'):
            assert np.array_equal(getattr(values,name), getattr(mapped,name)[indices])
