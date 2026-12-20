"""Block pruning must retain inclusive native sphere hits at rounded tangency."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from sn_slicer.collision import CollisionWorld


@pytest.mark.parametrize('sign', [-1., 1.])
@pytest.mark.parametrize('count', [1, 256])
@pytest.mark.parametrize('many', [False, True])
def test_block_box_never_discards_native_tangency(sign, count, many):
    # 1.8 - 2.3 rounds four ULPs away from -1.5 + 1.0, although
    # 1.8 - (-1.5) and 1.0 + 2.3 round to identical distances.
    center = np.array([-1.5 * sign, 0., 0.])
    bead = np.array([1.8 * sign, 0., 0.])
    assert cKDTree([bead]).query_ball_point(center, 1.+2.3) == [0]
    w = CollisionWorld.__new__(CollisionWorld)
    w._index_blocks, w._block_extrema = {}, {}
    w.index_build_points = w._indexed = 0
    w.centers = [bead] + [np.full(3, 20.*sign)]*(count-1)
    w.radii = [2.3] + [.2]*(count-1)
    w.maximum_bead_radius = 2.3
    def nearby(radius):
        if many:
            return w._nearby_many([center, [99.,99.,99.]], [radius, .1], material_padding=True)
        return w._nearby(center, radius, material_padding=True)
    points, sizes = nearby(1.)
    np.testing.assert_array_equal(points, [bead])
    np.testing.assert_array_equal(sizes, [2.3])
    assert len(nearby(.999)[0]) == 0
