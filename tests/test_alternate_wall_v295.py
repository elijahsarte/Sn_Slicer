"""Atomicity and unchanged physical gates for a rotated arrival proposal."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sn_slicer import sharp_return_wall as wall
from sn_slicer.audit import PlanningError
from test_deposition_recovery_v130 import add_trial
from test_independent_profiled_wall_v187 import setup_case


@pytest.mark.parametrize('outcome', ['success', 'collision', 'volume', 'endpoint', 'future', 'physical'])
def test_alternate_keeps_arrival_cap_and_private_proof_checks(monkeypatch, outcome):
    points = np.array([[0.,0.,0.],[.8,0.,0.],[.8,0.,.1],[.8,0.,2.],[0.,0.,2.],[0.,0.,0.]])
    owner, path, mapped, normals, _ = setup_case(points)
    normals[1] = [1.,0.,0.]
    owner.audit.optional_search_deadline = owner.audit.deadline
    owner.world.check_pose = lambda *a: NS(clear=outcome != 'collision')
    monkeypatch.setattr(wall, 'preserves_future_access', lambda *a: outcome != 'future')
    expected = np.linalg.norm(np.diff(points, axis=0),axis=1).sum()*path.thickness*owner.settings.line_width
    calls = []

    class Planner(NS):
        def _plan_path_impl(self, chunk, proposal, values, area, index, *, arrival_limit):
            assert proposal is path and values is mapped
            assert self._in_profiled_seam_trial and arrival_limit == 7.
            assert len(owner.support.beads) == 1
            calls.append(self._defer_local_access_in_complete_trial)
            add_trial(NS(planner=self))
            if not calls[-1]:
                code = 'POST_DEPOSITION_COLLISION' if outcome == 'physical' else 'LOCAL_FUTURE_ACCESS_BLOCKED'
                raise PlanningError('NO_DEPOSITION_ROUTE', 'Declined', causes=[dict(code=code)])
            self.current_point = points[-1] + int(outcome == 'endpoint')
            self.plan.instructions[-1] = NS(kind='extrude', extrusion=expected*(.5 if outcome == 'volume' else 1.))
            return True

    planner = Planner(**vars(owner))
    ok = wall.try_sharp_return_seams(planner, NS(to_part=np.eye(4)), path, mapped, 1., 5,
                                     alternate=(3, 7.))
    assert calls == ([False] if outcome == 'physical' else [False, True])
    assert ok == (outcome == 'success')
    assert len(planner.plan.instructions) == len(planner.support.beads) == 1 + int(ok)
