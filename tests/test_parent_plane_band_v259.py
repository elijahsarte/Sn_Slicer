"""The length residual applies to nearby real faces on both sides of a plane."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.field_substrate import _tilted_parent_support
from sn_slicer.quality import deposition_height


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("offset,expected", [(-.004, True), (.004, True), (-.014, False), (.014, False)])
def test_near_plane_contact_uses_actual_length_not_axial_error(sign, offset, expected):
    # A parallel face misses both nominal planes. At its nearest edge
    # midpoint the exact length residual is L * abs(offset) / abs(z).
    z = sign * (.4 + offset)
    vertices = np.array([[.8, -.25, z], [.8, .25, z], [.91, 0., z]])
    mesh = trimesh.Trimesh(vertices, [[0, 1, 2]], process=False)
    length = np.hypot(.8, z)
    angle = np.degrees(np.arccos(-z / length))
    assert bool(abs(length - deposition_height(.4, angle)) <= .02) is expected
    hit = _tilted_parent_support(np.zeros(3), np.array([0., 0., 1.]), .4, .02,
                                 mesh, SimpleNamespace(checkpoint=lambda: None))
    assert hit is expected


def test_rotated_face_only_passes_inside_edge():
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_rotvec([.7, -.4, 1.3]).as_matrix()
    top = np.array([17., -4., 12.])
    z = .409
    relative = np.array([[.8, -.4, z], [.8, .4, z], [.91, 0., z]])
    # All vertices miss, but the projected midpoint is within tolerance.
    assert np.all(np.linalg.norm(relative, axis=1) * (z - .4) / z > .02)
    assert np.hypot(.8, z) * (z - .4) / z < .02
    mesh = trimesh.Trimesh(top + relative @ rotation.T, [[0, 1, 2]], process=False)
    assert _tilted_parent_support(top, rotation[:, 2], .4, .02, mesh,
                                  SimpleNamespace(checkpoint=lambda: None))
