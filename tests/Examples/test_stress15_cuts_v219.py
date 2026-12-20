"""All .214 dense-scan OPEN_CONTOUR heights, reproduced on .218.

Source stress_15/15.stl, SHA256
02be170fd3e6b1df51875e2c3bf44ab85ceec230992019cfdc32d9b54fd16eb0.
Each fixture retains active faces in order, original face indices and
the incident vertices from load_document, with vertex IDs compacted.
"""
from pathlib import Path

import numpy as np
import pytest
import trimesh

from sn_slicer.geometry import section
from tools.Examples.check_stress_sections import oriented_area


@pytest.mark.parametrize('z', [23., 25.4, 29., 35., 43.4, 49.4, 53., 57.8, 59., 60.2])
def test_crossing_face_cycles(z):
    path = Path(__file__).parent / 'fixtures' / 'stress15_cuts_v219' / f'{z}.npz'
    with np.load(path) as data:
        mesh = trimesh.Trimesh(data['v'], data['f'], process=False)
    region = section(mesh, z)
    # Triangle cut endpoints vary affinely up to the next vertex level.
    # Extrapolate the quadratic signed area integral from three regular
    # transverse cuts to the positive-side limit at the original plane.
    vertices = mesh.vertices
    vertices[np.abs(vertices[:, 2] - z) <= 1e-8, 2] = z
    step = min(1e-4, (vertices[vertices[:, 2] > z, 2].min() - z) / 4)
    a, b, c = (oriented_area(mesh, z + i * step) for i in (1, 2, 3))
    assert region.is_valid
    assert region.area == pytest.approx(3 * a - 3 * b + c, abs=1e-7)
