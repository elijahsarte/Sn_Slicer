"""Unknown membership must not silently transfer a cavity to another shell."""
from types import SimpleNamespace

import numpy as np
import trimesh

from sn_slicer import attachment_partition as partition
from sn_slicer.proximity import closed_membership


def test_unresolved_owner_rejects_whole_partition(monkeypatch):
    outer = trimesh.creation.box([10.,10.,10.])
    inner = trimesh.creation.box([4.,4.,4.])
    inner.invert()
    body = trimesh.util.concatenate([outer,inner])
    audit = SimpleNamespace(checkpoint=lambda:None)
    pieces = partition._material_components(body,audit)
    assert len(pieces) == 1 and pieces[0].volume == 936.
    monkeypatch.setattr(partition,'closed_membership',
                        lambda *a: (np.array([False]),np.array([False])))
    assert partition._material_components(body,audit) == []


def test_winding_distinguishes_resolved_outside_from_ambiguous(monkeypatch):
    mesh = trimesh.creation.box()
    def singular(points):
        raise FloatingPointError()
    monkeypatch.setattr(mesh,'contains',singular)
    probes = np.array([[0.,0.,0.],[2.,0.,0.],mesh.vertices[0]])
    inside, resolved = closed_membership(mesh,probes,SimpleNamespace(checkpoint=lambda:None))
    np.testing.assert_array_equal(inside,[True,False,False])
    np.testing.assert_array_equal(resolved,[True,True,False])
