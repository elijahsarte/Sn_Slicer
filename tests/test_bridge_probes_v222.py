import numpy as np
import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.support import MaterialSupport


@pytest.mark.parametrize('role,span', [('solid', 5.), ('solid', 0.), ('wall', 5.)])
def test_missing_anchor_coordinates_follow_local_height_and_normal(role, span):
    support = MaterialSupport(Settings(max_bridge_span=span, line_width=.5, layer_height=.4), None)
    points = np.array([[1., 2., 3.], [4., 2., 3.]])
    normals = np.array([[0., 0., 1.], [.6, 0., .8]])
    heights = np.array([.2, .4])
    with pytest.raises(PlanningError) as failure:
        support.check_path(points, normals, heights, role, None)
    assert failure.value.code == 'UNSUPPORTED_DEPOSITION'
    data = failure.value.details
    if role == 'wall' or span == 0:
        assert 'missing_bridge_anchors' not in data
        return
    assert data['rejected_spans'][0]['reason'] == 'missing_both_anchors'
    for i, name in enumerate(('start', 'end')):
        probe = data['missing_bridge_anchors'][name]
        np.testing.assert_allclose(probe['point_mm'], points[i] - normals[i]*heights[i]/2)
        assert probe['lateral_limit_mm'] == pytest.approx(.27)
        assert probe['axial_limit_mm'] == pytest.approx(.02)
