"""Stress 04 .220 run 20261219T065905-e5c68824, chunk-003 preflight.

Reconstruct the chunk-002 substrate in child coordinates from both journal
frames. Probe either side of seven thin triangles at 0.05 mm offsets.
These are targeted probes, not a recording of a planner's queried points.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh

from sn_slicer import field_substrate


def test_skinny_parent_faces_have_resolved_inside_and_outside_probes():
    with np.load(Path(__file__).parent/'fixtures/stress04_parent_v232.npz') as f:
        mesh = trimesh.Trimesh(f['vertices'], f['faces'], process=False)
        points = f['points']
    assert mesh.is_volume and len(mesh.faces) == 1490
    audit = SimpleNamespace(checkpoint=lambda: None)
    with np.errstate(divide='raise', invalid='raise'):
        query = field_substrate._parent_contains
        actual = query(mesh, points, audit)
    # Independent axial plane sections at the probes, with even-odd
    # membership. A point across a narrow rim can still be outside.
    from sn_slicer.geometry import section
    from shapely import contains_xy
    expected = [contains_xy(section(mesh, z), x, y) for x, y, z in points]
    assert 0 < sum(expected) < len(points)
    np.testing.assert_array_equal(actual, expected)
