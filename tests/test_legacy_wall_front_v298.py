"""Legacy direct edge replay with and without optional lateral front metadata."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sn_slicer import height_profile
from sn_slicer.planner import Planner


@pytest.mark.parametrize('metadata, count', [({}, 1), ({'front': None}, 1),
                                             ({'front': np.array([1.,0.,0.])}, 0)])
def test_legacy_wall_still_screens_return(monkeypatch, metadata, count):
    class Observed(Exception):
        pass

    def observe(owner, *args):
        targets = owner._local_future_access_targets
        assert len(targets) == count
        if count:
            assert targets[0][0] == 7
            np.testing.assert_array_equal(targets[0][1], points[2])
        raise Observed

    monkeypatch.setattr(height_profile, 'print_height_profile', observe)
    points = np.array([[0.,0.,0.],[1.,0.,0.],[1.,.1,0.]])
    edges = np.diff(points, axis=0)
    owner = NS(_curve=None, audit=NS(scope=lambda **kw: nullcontext()),
               plan=NS(instructions=[]), settings=NS(instruction_math=False,
               line_width=.4, position_tolerance=.01), _source_calculation=None)
    path = NS(role='wall', **metadata)
    with pytest.raises(Observed):
        Planner._execute_path_edges(
            owner, NS(), path, NS(thickness_scales=np.ones(3)),
            points, np.tile([0.,0.,1.], (3,1)), edges, np.linalg.norm(edges, axis=1),
            np.array([1,2]), np.zeros(2, dtype=bool), np.full(3,.2), .2,
            np.ones(2), np.ones(2), np.array([1.,.1]), np.ones(3), {}, {}, 7)
    assert owner._local_future_access_targets == ()
