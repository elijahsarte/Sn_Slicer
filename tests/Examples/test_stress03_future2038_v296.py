"""Stress 03 .295 checkpoint 12611 at command 85028, contour 2038.

Actual next mapped contour and frame. Inject a bead around one of its
targets to check screening without claiming an observed collision.
"""
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from sn_slicer import future_access
from sn_slicer.instruction_shortcuts import PathCursor


@pytest.mark.parametrize('whole', [True, False])
def test_next_contour_guard_restores_cursor_and_cleans_up_on_exception(whole):
    with np.load(Path(__file__).parent/'fixtures/stress03_future2038_v296.npz') as data:
        points = data['points']
        frame = data['frame']
        mapped = NS(thickness_scales=data['thickness_scales'])
        index = int(data['index'])
    following = (object(), NS(points=points))
    cursor = PathCursor([following])
    cursor.index = index + 1
    planner = NS(settings=NS(position_tolerance=.01), audit=NS(emit=lambda *a, **kw:None))
    target = frame[:3,:3] @ points[0] + frame[:3,3]
    bead = (target, np.eye(3), np.full(3,.2))
    trial = NS(planner=NS(support=NS(beads=[bead])), b=0)
    with pytest.raises(InterruptedError):
        with future_access.contour_access_scope(planner, cursor, NS(to_part=frame), NS(), mapped, whole):
            targets = planner._future_access_targets
            assert len(targets) == (16 if whole else 0)
            if whole:
                assert targets[0][0] == 2039
                np.testing.assert_allclose(targets[0][1], target, rtol=0., atol=1e-12)
            assert future_access.preserves_future_access(planner, trial) == (not whole)
            raise InterruptedError
    assert planner._future_access_targets == ()
    position, item = next(cursor)
    assert position == 2039 and item is following
    assert next(cursor, None) is None
