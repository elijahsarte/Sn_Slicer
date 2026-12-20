"""Stress 03 .290 run 20261220T074321-c07cf2fd, chunk 002, layer 154.

Replay the exact path and arrival trigger after checkpoint 445365. The
planner spy models the two observed failures and a private proof result.
Physical validation is separately exercised by full-prefix native replay.
"""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from sn_slicer import sharp_return_wall as wall
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.path_arrival import plan_with_arrival_recovery


@pytest.mark.parametrize('accepted', [True, False])
def test_alternate_seam_offered_before_partial_material(monkeypatch, accepted):
    fixtures = Path(__file__).parent/'fixtures'
    with gzip.open(fixtures/'stress03_seam2037_v295.json.gz', 'rt') as f:
        record = json.load(f)
    settings = Settings.model_validate(json.loads(
        (fixtures/'stress03_native_settings_v107.json').read_text())['settings'])
    path = PathSegment(**{k:np.asarray(v) if isinstance(v,list) else v
                          for k,v in record['path'].items()})
    mapped = MappedPath(**{k:np.asarray(v) for k,v in record['mapped'].items()})
    state, ctx = record['state'], record['context']
    assert state['ends'][44] == ctx['point'] == 45
    assert state['points'][45] == record['details']['point']
    calls = []
    commands = []

    def plan(chunk, proposal, values, area, index, **kw):
        if not calls:
            calls.append('first')
            commands.append(NS(kind='travel'))
            raise PlanningError(record['trigger']['trigger'], 'First edge declined')
        calls.append('live')
        commands.append(NS(kind='extrude'))
        raise PlanningError('NO_DEPOSITION_ROUTE', 'Local access declined', **record['details'])

    def proof(owner, chunk, proposal, values, area, index, *, alternate):
        assert [c.kind for c in commands] == ['travel']
        assert alternate == (29, 12.) and index == 2037
        assert wall.has_local_access_candidates(proposal, values, settings)
        np.testing.assert_array_equal(values.source_points, state['source_points'])
        calls.append('proof')
        return accepted

    monkeypatch.setattr(wall, 'try_sharp_return_seams', proof)
    p = NS(plan=NS(instructions=commands), settings=settings, _plan_path_impl=plan,
           audit=NS(checkpoint=lambda:None, emit=lambda *a, **kw:None))
    args = p, NS(id=ctx['chunk']), path, mapped, 1., ctx['contour']
    if accepted:
        assert plan_with_arrival_recovery(*args)
        assert calls == ['first', 'proof']
    else:
        with pytest.raises(PlanningError) as error:
            plan_with_arrival_recovery(*args)
        assert error.value.details['causes'][0]['code'] == 'LOCAL_FUTURE_ACCESS_BLOCKED'
        assert calls == ['first', 'proof', 'live']
