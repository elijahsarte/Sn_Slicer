"""Stress 03 .272 layout 6, piece 1, original frame, v299 capture."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh

from sn_slicer.field import _nearest_field_faces


def test_nearest_ids_match_original_sixteen_center_batches():
    with np.load(Path(__file__).parent / 'fixtures/stress03_nearest_v273.npz') as data:
        mesh = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
        points = data['centers']
        expected = data['near']
    assert len(mesh.faces) == 27376
    old = np.concatenate([trimesh.proximity.closest_point(mesh, points[i:i+16])[2]
                          for i in range(0, len(points), 16)])
    np.testing.assert_array_equal(old, expected)
    actual = _nearest_field_faces(mesh, points, SimpleNamespace(checkpoint=lambda: None))
    np.testing.assert_array_equal(actual, expected)
