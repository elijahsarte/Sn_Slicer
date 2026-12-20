"""Stress 03 chunk 002, layer 152, contour 2013, .293 replay
20261220T080201-e6a0ffbc of .290 checkpoint 367663.

Feed the observed nested exception through production seam handling.
A stand-in trial raises before commit. There is no motion proof here.
"""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from sn_slicer import sharp_return_wall as wall
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings


def test_declined_seam_retains_nested_access_reasons_and_private_progress(monkeypatch):
    witness = json.loads((Path(__file__).parent/'fixtures/stress03_seam_v294.json').read_text())
    reason = witness['reason']
    events = []
    audit = NS(_deadline=wall.time.monotonic()+300, checkpoint=lambda: None, records=[],
               optional_search_deadline=lambda *a: nullcontext(),
               deadline=lambda *a, **kw: nullcontext(),
               emit=lambda stage, message, **kw: events.append((stage, kw['data'])))
    support = object()
    planner = NS(settings=Settings(), audit=audit, support=support,
                 world=NS(material_geometry=support, assumed_solids=[], has_material_geometry=lambda: True),
                 _context=witness['context'])
    path = NS(thickness=.4)
    mapped = NS(volume_scales=np.ones(2), source_points=np.array([[0.,0.,0.],[1.,0.,0.]]))
    monkeypatch.setattr(wall, 'sharp_return_traversals', lambda *args: [(0, False, path, mapped)])

    def decline(*args):
        raise PlanningError(reason['code'], reason['message'], causes=reason['causes'], **reason['details'])

    def trial(owner):
        child = NS(audit=audit, plan=NS(instructions=range(witness['commands'])), _plan_path_impl=decline)
        return NS(planner=child, n=79180)

    monkeypatch.setattr(wall, 'EdgeTrial', trial)
    assert not wall.try_sharp_return_seams(planner, NS(), path, mapped, 1., 2013)
    rows = [data for stage, data in events if stage == 'sharp_return_seam_declined']
    assert len(rows) == 2
    assert [row['deferred_local_advisory'] for row in rows] == [False, True]
    for row in rows:
        assert row['reason'] == reason
        assert row['private_commands'] == 254
        assert row['code'] == 'NO_DEPOSITION_ROUTE'
