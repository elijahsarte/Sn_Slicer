from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from sn_slicer.audit import PlanningError
from sn_slicer.planner import Planner


class FakeAudit:
    def __init__(self):
        self.remaining = [0.10, 0.08]
        self.deadlines = []
        self.checkpoints = 0

    def remaining_deadline(self):
        return self.remaining.pop(0) if self.remaining else 0.0

    @contextmanager
    def deadline(self, seconds, **kwargs):
        self.deadlines.append(seconds)
        raise PlanningError('SEGMENT_TIME_LIMIT', 'test deadline')

    def checkpoint(self):
        self.checkpoints += 1


def test_bounded_clearance_slice_caps_to_remaining_parent_deadline():
    audit = FakeAudit()
    def candidate_groups(*args, **kwargs):
        raise AssertionError('generator body must not run after deadline failure')
        yield

    planner = SimpleNamespace(
        audit=audit,
        _context={},
        _normal_clearance_groups=candidate_groups,
    )
    point = np.zeros(3)
    groups = Planner._bounded_normal_clearance_groups(
        planner, point, point, point, True, 'rotary')
    assert list(groups) == []
    assert audit.deadlines == [0.08]
    assert audit.checkpoints == 1
