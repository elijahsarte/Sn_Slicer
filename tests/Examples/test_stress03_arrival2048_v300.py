"""Stress 03 .299 run 20261220T083322-b5e20703, chunk 002 layer 155.

Replay checkpoint 6195 and the observed first-edge errors. Restart
20261220T083934-5778d32c stopped after three nonextruding commands.
Use spies for motion and the private proof, retaining the real seam search.
"""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sn_slicer import sharp_return_wall
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.planner import Planner


@pytest.mark.parametrize('code, mode, expected', [
    ('NO_DEPOSITION_ROUTE', 'accepted', 1),
    ('SEGMENT_TIME_LIMIT', 'accepted', 1),
    ('SEGMENT_TIME_LIMIT', 'declined', 1),
    ('SEGMENT_TIME_LIMIT', 'extruded', 0),
    ('NO_DEPOSITION_ROUTE', 'later', 0),
    ('NO_DEPOSITION_ROUTE', 'verifying', 0),
    ('CANCELLED', 'cancelled', 0),
])
def test_first_edge_resume_keeps_exact_seam_alternative(monkeypatch, code, mode, expected):
    fixtures = Path(__file__).parent/'fixtures'
    with gzip.open(fixtures/'stress03_arrival2048_v300.json.gz', 'rt') as f:
        record = json.load(f)
    state, cp = record['state'], record['cp']
    assert state['path_begin'] == cp['instructions'] == 86744 and cp['edge_position'] == 0
    if mode == 'later':
        cp['edge_position'] = 1
    path = PathSegment(**{k:np.asarray(v) if isinstance(v,list) else v
                          for k,v in record['path'].items()})
    mapped = MappedPath(**{k:np.asarray(v) for k,v in record['mapped'].items()})
    p = Planner.__new__(Planner)
    p._context, p._path_support = {}, None
    p._verify_prefix = [] if mode == 'verifying' else None
    p.settings = Settings.model_validate(json.loads(
        (fixtures/'stress03_native_settings_v107.json').read_text())['settings'])
    p.support = NS(beads=range(state['support_limit']), frozen=NS)
    p.plan = NS(instructions=[None]*cp['instructions'])
    p.audit = NS(checkpoint=lambda:None, emit=lambda *a, **kw:None)
    calls = []
    error = PlanningError(code, 'Recorded first edge declined')

    def fail(*args, **kw):
        assert kw['position_start'] == cp['edge_position']
        assert p._path_support._bead_limit == state['support_limit']
        for kind in ('retract', 'transform', 'unretract'):
            p.plan.instructions.append(NS(kind=kind))
        if mode == 'extruded':
            p.plan.instructions.append(NS(kind='extrude'))
        raise error

    def proof(owner, chunk, proposal, values, area, index, *, alternate):
        assert alternate == (31, 12.) and index == 2048
        assert len(owner.plan.instructions) == 86747
        assert owner._path_support._bead_limit == state['support_limit']
        np.testing.assert_array_equal(proposal.points[0], path.points[31])
        assert len(values.points) == len(mapped.points)
        calls.append(alternate)
        return mode == 'accepted'

    monkeypatch.setattr(sharp_return_wall, 'try_sharp_return_seams', proof)
    p._execute_path_edges = fail
    p._plan_path_impl = lambda *a, **kw: pytest.fail('unexpected live replanning')
    resume = NS(path_state=state, checkpoint=cp, beads={})

    def run():
        return p._continue_saved_edges(NS(), resume, 2048, prepared=(path, mapped, 1.))

    if mode == 'accepted':
        assert run()
    else:
        with pytest.raises(PlanningError) as exc:
            run()
        assert exc.value is error
    assert len(calls) == expected and p._path_support is None
