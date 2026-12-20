"""Side planes must certify the entire prism at the configured clearance."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sn_slicer.material_collision import _batch_separated


@pytest.mark.parametrize('rotvec', [[0., 0., 0.], [.5, -.6, 1.1]])
@pytest.mark.parametrize('cut', [0., .6])
@pytest.mark.parametrize('distances,expected', [([1.3], True), ([1.3, 1.2], False), ([.98], False)])
def test_side_plane_needs_full_clearance_for_every_bead(rotvec, cut, distances, expected):
    # Halfway along a cone of slope 1/2, the local surface radius is 1.
    # The prism has circular radius .05 and axial half-height .05. Its
    # closest side gap is (distance - 1 - .05 - .5*.05) / hypot(1, .5).
    rotation = Rotation.from_rotvec(rotvec).as_matrix()
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = [12., -2., 5.]
    geometry = SimpleNamespace(kind='cone', height=4., radius=2., offset=[0., 0., 4.])
    component = SimpleNamespace(geometry=geometry)
    angle = .734
    centers = np.array([[r*np.cos(angle), r*np.sin(angle), 2.] for r in distances])
    middle = matrix[:3, 3] + 2*rotation[:, 2]
    arrays = (centers @ rotation.T + matrix[:3, 3],
              np.tile(rotation, (len(centers), 1, 1)),
              np.tile([0., .05, .05], (len(centers), 1)))
    material = SimpleNamespace(geometry_arrays=lambda ids: arrays)
    bounds = np.array([[-2., -2., 0.], [2., 2., 4.]])
    assert _batch_separated(component, matrix, bounds, middle, .15, material,
                            list(range(len(centers))), tip_cut=cut) is expected
