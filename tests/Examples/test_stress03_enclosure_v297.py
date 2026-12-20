"""Stress 03, chunk 002 layer 155 contour 2047 after command count 86367.

Replay the strict and deferred private rejections with the bead and target
from each native trial. No physical route or bed/arm clearance is inferred.
"""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from sn_slicer import future_access, sharp_return_wall as wall
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.deposition_recovery import TrialAudit


def test_rolled_back_wall_retains_each_enclosure(monkeypatch):
    rows = json.loads((Path(__file__).parent/'fixtures/stress03_enclosure_v297.json').read_text())
    events = []
    audit = NS(_deadline=wall.time.monotonic()+300, checkpoint=lambda: None,
               optional_search_deadline=lambda *a: nullcontext(),
               emit=lambda stage, message, **kw: events.append((stage, kw['data'])))
    support = object()
    planner = NS(settings=Settings(), audit=audit, support=support, _context={},
                 world=NS(material_geometry=support, assumed_solids=[], has_material_geometry=lambda: True))
    path = NS(thickness=.4)
    mapped = NS(volume_scales=np.ones(2), source_points=np.array([[0.,0.,0.],[1.,0.,0.]]))
    monkeypatch.setattr(wall, 'sharp_return_traversals', lambda *args: [(0, False, path, mapped)])
    attempts = iter(rows)

    def trial(owner):
        row = next(attempts)
        log = TrialAudit(audit)
        log.deadline = lambda *a, **kw: nullcontext()
        child = NS(audit=log, plan=NS(instructions=range(row['private_commands'])))

        def decline(*args):
            deferred = child._defer_local_access_in_complete_trial
            assert deferred == row['deferred_local_advisory']
            key = 'future_access_declined' if deferred else 'local_future_access_declined'
            w = row['last_access_witnesses'][key]
            assert w['contour'] == (2048 if deferred else 2047)
            bead = tuple(np.array(w[k]) for k in ('bead_center','bead_axes','bead_half'))
            point = np.array(w['point'])
            test = NS(planner=NS(support=NS(beads=[bead])), b=0)
            targets = ((w['contour'], point, w['radius_mm']),)
            assert not future_access._preserves(child, test, targets, key)
            assert future_access._preserves(child, test, ((w['contour'], point, 10.),), key)
            reason = row['reason']
            raise PlanningError(reason['code'], reason['message'], causes=reason['causes'], **reason['details'])

        child._plan_path_impl = decline
        return NS(planner=child, n=0)

    monkeypatch.setattr(wall, 'EdgeTrial', trial)
    assert not wall.try_sharp_return_seams(planner, NS(), path, mapped, 1., 2047)
    declined = [data for stage, data in events if stage == 'sharp_return_seam_declined']
    assert len(declined) == len(rows) == 2
    for data, row in zip(declined, rows):
        assert data['reason'] == row['reason']
        assert data['private_commands'] == row['private_commands']
        for key, witness in row['last_access_witnesses'].items():
            for field, value in witness.items():
                np.testing.assert_array_equal(data['last_access_witnesses'][key][field], value)
