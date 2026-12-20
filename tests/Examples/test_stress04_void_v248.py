"""Stress 04 chunk-003 layout 2 boundary from the .239 replay of .238
run 20261219T075628-e1878428. Inject an unresolved first cavity batch.
The original failure was a mesher abort, not an observed empty batch.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh

from sn_slicer import meshing, proximity


def test_smaller_offset_witness_on_real_cavity(monkeypatch):
    with np.load(Path(__file__).parent/'fixtures/stress04_layout_v241.npz') as data:
        mesh = trimesh.Trimesh(data['vertices'],data['faces'],process=False)
    audit = SimpleNamespace(checkpoint=lambda:None)
    original = proximity.closed_membership
    batches = []
    def membership(shell,points,audit):
        if shell is not mesh:
            batches.append(shell)
            if len(batches)==1:
                return np.zeros(len(points),bool),np.zeros(len(points),bool)
        return original(shell,points,audit)
    monkeypatch.setattr(proximity,'closed_membership',membership)
    seeds = meshing.closed_void_points(mesh,audit)
    assert len(batches)>=2 and seeds.shape==(1,3)
    # Independently integrate solid angles. Direct ray casting on the
    # sliver faces can divide by zero in the barycentric calculation.
    for shell,expected in ((batches[0],1.),(mesh,0.)):
        rays = shell.triangles-seeds[0]
        unit = rays/np.linalg.norm(rays,axis=-1,keepdims=True)
        dots = (unit*np.roll(unit,1,axis=1)).sum(axis=(1,2))
        winding = np.arctan2(np.linalg.det(unit),1.+dots).sum()/(2*np.pi)
        np.testing.assert_allclose(winding,expected,atol=1e-8,rtol=0.)
    _,distance,_ = trimesh.proximity.closest_point(mesh,seeds)
    assert distance.min()>max(1e-8,mesh.extents.max()*1e-10)
