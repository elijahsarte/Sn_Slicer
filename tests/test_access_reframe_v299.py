"""Isolate a whole-wall trial's private reorientation search and publication."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sn_slicer import deposition_recovery as recovery
from sn_slicer.audit import PlanningError
from sn_slicer.kinematics import Candidate


@pytest.mark.parametrize('stop', ['success', 'overlap', 'collision', 'cancel', 'budget', 'live'])
def test_private_access_reframe_preserves_source_and_rolls_back(monkeypatch, stop):
    owner = NS(optional_search_deadline=lambda seconds: nullcontext(),
               deadline=lambda *a, **kw: nullcontext(), checkpoint=lambda: None)
    axis = np.array([1.,0.,0.])
    source = np.array([0.,0.,1.])
    bead = (np.zeros(3), np.eye(3), np.full(3,.2))
    support = NS(beads=[bead])
    world = NS(material_geometry=support, assumed_solids=[], has_material_geometry=lambda: True,
               check_pose=lambda *a: NS(clear=stop != 'collision'))
    calls, published = [], []

    def candidates(point, guide, tangent, rotary, expand):
        np.testing.assert_array_equal(point, axis)
        assert rotary and not expand
        pose = NS(up=guide, frames={'fixture':np.eye(4)})
        # Prefer the second proposal geometrically, despite its longer time.
        score = (0., 0., 0., 10.) if guide[1] < 0 else (0., 1., 0., 1.)
        return [Candidate(pose,score,0.,0.,0.,True)]

    p = NS(current_point=np.zeros(3), audit=owner if stop=='live' else recovery.TrialAudit(owner),
           machine=NS(bed='fixture'), _verify_prefix=None, support=support, world=world,
           settings=NS(segment_time_limit=20., orientation_tolerance=1.),
           _future_access_targets=((2, np.ones(3), .01),), _candidates=candidates)

    def trial(parent):
        def align(c, start, n0, limit, point, n1):
            np.testing.assert_array_equal(n0, source)
            np.testing.assert_array_equal(n1, source)
            assert c.orientation_error == pytest.approx(3.)
            calls.append(c.pose.up[1])
            return True

        def deposit(point, normal, tangent, rotary, extrusion, depth, work):
            assert work['fixed_contour_only'] and work['remaining'] == 1
            assert extrusion == .05 and rotary and depth == 0
            np.testing.assert_array_equal(normal, source)
            if stop == 'cancel':
                raise PlanningError('CANCELLED','cancel')
            # First trial deposits around the protected target, next one
            # either overlaps the seam or leaves a real gap.
            center = np.ones(3) if len(calls)==1 else np.array([3. if stop=='overlap' else .4,0.,0.])
            t.support.beads.append((center, bead[1], bead[2]))

        t = NS(audit=recovery.TrialAudit(parent.audit), support=NS(beads=[bead]),
               _align_clearance_pose=align, _print_segment=deposit)
        return NS(planner=t, b=1, commit=lambda: published.append(t.support.beads[-1]))

    monkeypatch.setattr(recovery, 'EdgeTrial', trial)
    budget = dict(remaining=2 if stop=='budget' else 10)

    def run():
        return recovery.try_access_reframe(p, axis, source, axis, True, .05, source, 4., budget)

    if stop == 'cancel':
        with pytest.raises(PlanningError) as exc:
            run()
        assert exc.value.code == 'CANCELLED'
    else:
        assert run() == (stop == 'success')
    assert len(published) == int(stop == 'success')
    assert len(support.beads) == 1 and budget['remaining'] >= 1
    if stop == 'success':
        assert len(calls)==2 and calls[0]<0<calls[1]
        assert budget['remaining']==8
