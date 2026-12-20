"""Unresolved cavity probes cannot certify either side of a shell."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing, proximity
from sn_slicer.audit import PlanningError


@pytest.mark.parametrize('recover',[False,True])
def test_empty_cavity_probe_batch_retries_at_smaller_offset(monkeypatch,recover):
    outer = trimesh.creation.box([8.,8.,8.])
    cavity = trimesh.creation.box([2.,2.,2.])
    cavity.invert()
    mesh = trimesh.util.concatenate((outer,cavity))
    original = proximity.closed_membership
    batches = []
    def membership(candidate,points,audit):
        assert len(points)
        if candidate is not mesh:
            batches.append(points.copy())
            if not recover or len(batches)==1:
                return np.zeros(len(points),bool),np.zeros(len(points),bool)
        return original(candidate,points,audit)
    monkeypatch.setattr(proximity,'closed_membership',membership)
    audit = SimpleNamespace(checkpoint=lambda:None)
    if recover:
        seeds = meshing.closed_void_points(mesh,audit)
        assert len(batches)==2 and seeds.shape==(1,3)
        assert np.all(np.abs(seeds)<1.)
        assert not mesh.contains(seeds).any()
    else:
        with pytest.raises(PlanningError) as caught:
            meshing.closed_void_points(mesh,audit)
        assert caught.value.code=='FIELD_VOID_WITNESS'
        assert len(batches)==6
