"""Stress 03 .283, 20261220T070713-781f646f, chunk 002, layer 61.

Path event 379086 and checkpoint 379277. Isolate edge dispatch using a
stand-in for frozen material with the actual 51511-bead prefix length.
"""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.planner import Planner


def recorded():
    data = json.loads((Path(__file__).parent/'fixtures/stress03_contour783_v288.json').read_text())
    resume = NS(path_state=data['state'], checkpoint=data['checkpoint'], beads={})
    assert resume.checkpoint['instructions'] == 41022
    planner = Planner.__new__(Planner)
    planner._context = {}
    planner._path_support = None
    planner.support = NS(beads=range(51511), frozen=NS)
    return planner, resume


@pytest.mark.parametrize('position', [0, 6, 19])
def test_dispatch_remaining_edges_only(position):
    planner, resume = recorded()
    resume.checkpoint['edge_position'] = position
    def dispatch(*args, position_start, path_state_id):
        assert path_state_id == resume.path_state['id']
        assert planner._path_support._bead_limit == 51476
        return list(args[7][position_start:])
    planner._execute_path_edges = dispatch
    assert planner._continue_saved_edges(NS(), resume, 783) == list(range(position+1, 21))
    assert planner._path_support is None


@pytest.mark.parametrize('position', [20, 21, -1, 6.5, True, '6'])
def test_invalid_cursor_cannot_complete_or_repeat_a_contour(position):
    planner, resume = recorded()
    resume.checkpoint['edge_position'] = position
    with pytest.raises(PlanningError) as exc:
        planner._continue_saved_edges(NS(), resume, 783)
    assert exc.value.code == 'RESUME_GEOMETRY_MISMATCH'
    assert planner._context == {} and planner._path_support is None


@pytest.mark.parametrize('key,value', [
    ('support_limit', 51512), ('support_limit', 51476.5), ('id', 'wrong'),
    ('ends', [1, 2, 3, 4, 5, 6, 6] + list(range(8, 21))),
    ('ends', list(range(1, 20)) + [21]), ('ends', list(range(1, 19))),
])
def test_invalid_edge_state_rejected_before_dispatch(key, value):
    planner, resume = recorded()
    resume.path_state[key] = value
    planner._execute_path_edges = lambda *a, **kw: pytest.fail('dispatched damaged state')
    with pytest.raises(PlanningError) as exc:
        planner._continue_saved_edges(NS(), resume, 783)
    assert exc.value.code == 'RESUME_GEOMETRY_MISMATCH'
    assert planner._context == {} and planner._path_support is None
