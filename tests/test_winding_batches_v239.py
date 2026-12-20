from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.proximity import closed_membership


@pytest.mark.parametrize('copies', [1, 4, 8, 9])
def test_winding_keeps_duplicate_order_and_handles_unused_vertex(monkeypatch,copies):
    body = trimesh.creation.icosphere(subdivisions=2)
    mesh = trimesh.Trimesh(np.vstack([body.vertices, [0.,0.,0.]]),body.faces,process=False)
    def fail(points):
        raise FloatingPointError()
    monkeypatch.setattr(mesh,'contains',fail)
    audit = SimpleNamespace(checkpoint=lambda:None)
    for p in ([0.,0.,0.],[.2,0.,0.]):
        probes = np.tile([p,[2.,0.,0.]],(copies,1))
        inside, resolved = closed_membership(mesh,probes,audit)
        np.testing.assert_array_equal(inside,[True,False]*copies)
        assert resolved.all()
