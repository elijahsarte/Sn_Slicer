"""Stress 04 .220 chunk-003, native .236 shell, first coarse pair cut.

The .236 trial warned in cavity containment. The .238 diagnostic directory
retains a repeat of that same cut with NumPy warnings promoted to errors.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.attachment_partition import _material_components


def test_cavity_stays_inside_certified_component():
    with np.load(Path(__file__).parent/'fixtures/stress04_cavity_v237.npz') as data:
        body = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
    assert body.is_volume and len(body.faces) == 7980
    surfaces = body.split(only_watertight=False, repair=False)
    inward = [s for s in surfaces if s.volume < 0.]
    assert inward
    with np.errstate(divide='raise', invalid='raise'):
        pieces = _material_components(body, SimpleNamespace(checkpoint=lambda:None))
    assert len(pieces) == len(surfaces)-len(inward)
    assert all(p.is_volume for p in pieces)
    assert sum(len(p.faces) for p in pieces) == len(body.faces)
    assert sum(p.volume for p in pieces) == pytest.approx(body.volume, abs=1e-9)
    for void in inward:
        owners = [p for p in pieces if any(np.array_equal(s.bounds,void.bounds)
                  and s.volume < 0. for s in p.split(only_watertight=False,repair=False))]
        assert len(owners) == 1
        assert (owners[0].bounds[0] < void.bounds[0]).all()
        assert (owners[0].bounds[1] > void.bounds[1]).all()
