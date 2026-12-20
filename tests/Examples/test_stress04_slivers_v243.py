"""Captured .239 and .241 boundaries, Stress 04 chunk-003 layouts 2 and 3."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from sn_slicer import meshing
from sn_slicer.config import Settings
from sn_slicer.field import RotationField


@pytest.mark.parametrize('fixture',['stress04_layout_v241','stress04_layout3_v243'])
def test_tighter_conditioning_retains_cavity_and_coordinates(monkeypatch,fixture):
    with np.load(Path(__file__).parent/'fixtures'/(fixture+'.npz')) as data:
        mesh = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
    before = mesh.vertices.copy()
    audit = SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)
    class Captured(Exception):
        pass
    def dispatch(domain,*args,**kwargs):
        assert domain.is_volume and domain.euler_number == mesh.euler_number
        assert len(domain.split()) == len(mesh.split()) == 2
        assert abs(mesh.volume-domain.volume) <= 1e-6
        assert cKDTree(mesh.vertices).query(domain.vertices)[0].max() <= 1e-12
        assert domain.nondegenerate_faces(height=1e-9).all()
        assert len(domain.faces) < len(mesh.faces)
        raise Captured()
    monkeypatch.setattr(meshing,'tetrahedralize_variant',dispatch)
    with pytest.raises(Captured):
        RotationField(mesh,Settings(),audit)
    np.testing.assert_array_equal(before,mesh.vertices)
