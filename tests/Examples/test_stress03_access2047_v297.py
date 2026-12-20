"""Stress 03 .297 replay 20261220T082638-a217823d, chunk 002 layer 155.

From the 86367-command prefix, contour 2047's deferred private trial
encountered target 11 of 2048 on the direct move and its first half.
Replay the sampled material only. Rotated normals are a geometry control
without evidence of machine reach, support, collision clearance or travel.
"""
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sn_slicer.future_access import preserves_future_access
from sn_slicer.planner import Planner
from sn_slicer.support import MaterialSupport


@pytest.mark.parametrize('edge', [1, 2])
def test_direct_and_split_material_enclose_next_contour(edge):
    source = Path(__file__).parent/'fixtures'/f'stress03_access2047_edge{edge}_v297.npz'
    with np.load(source, allow_pickle=False) as data:
        trace, normals = data['trace'], data['normals']
        height, width = float(data['height']), float(data['width'])
        targets = tuple((2048, p, r) for p, r in zip(data['targets'], data['radii']))
        assert not data['affine']
    records = []
    owner = NS(_future_access_targets=targets, audit=NS(
        emit=lambda stage, message, **kw: records.append(kw['data'])))
    for degrees in (0., 3.):
        support = MaterialSupport.__new__(MaterialSupport)
        support.beads, support._bead_limit, support.bulk_loading = [], None, True
        trial = NS(b=0, planner=NS(support=support, world=NS(
            material_geometry=None, deposit_many=lambda *a, **kw: None)))
        directions = normals.copy()
        if degrees:
            axes = np.diff(trace, axis=0)
            axes /= np.linalg.norm(axes, axis=1)[:,None]
            a = np.deg2rad(degrees)
            n = normals[1:]
            directions[1:] = (n*np.cos(a) + np.cross(axes,n)*np.sin(a)
                              + axes*np.sum(n*axes,axis=1)[:,None]*(1-np.cos(a)))
        Planner._deposit_trace(trial.planner, trace, directions, height, width)
        assert len(support.beads) == 4
        assert preserves_future_access(owner, trial) == bool(degrees)
    assert len(records) == 1
    np.testing.assert_array_equal(records[0]['point'], targets[11][1])
