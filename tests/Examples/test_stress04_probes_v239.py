"""Stress 04 chunk-003, probes from the .236 field replay of .220 geometry."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh

from sn_slicer.proximity import closed_membership


def test_batched_winding_matches_single_point_decisions(monkeypatch):
    with np.load(Path(__file__).parent/'fixtures/stress04_probes_v239.npz') as data:
        mesh = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
        probes = np.split(data['points'], np.cumsum(data['sizes'])[:-1])
    assert len(probes) == 27 and sum(map(len,probes)) == 381
    audit = SimpleNamespace(checkpoint=lambda:None)
    # Force the fallback for both paths even on hosts with different ray libraries.
    def singular(points):
        raise FloatingPointError()
    monkeypatch.setattr(mesh,'contains',singular)
    for points in probes:
        inside, resolved = closed_membership(mesh,points,audit)
        expected = [closed_membership(mesh,p[None],audit) for p in points]
        np.testing.assert_array_equal(inside,[row[0][0] for row in expected])
        np.testing.assert_array_equal(resolved,[row[1][0] for row in expected])
