"""Stress 03 .283 20261220T070713-781f646f, chunk 002, layer 2, contour 13.

State 159268, checkpoint 159278. Isolate the real edge dispatcher and
local lookahead. Replace deposition and checkpoint publication with spies.
"""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace as NS

from sn_slicer import future_access, height_profile
from sn_slicer.planner import Planner


def test_profiled_wall_restarts_with_local_access_screen(monkeypatch):
    data = json.loads((Path(__file__).parent/'fixtures/stress03_wall13_v290.json').read_text())
    state, cp = data['state'], data['checkpoint']
    assert cp['instructions'] == 20286 and cp['edge_position'] == 1
    resume = NS(path_state=state, checkpoint=cp, beads={i:(h,w) for i,h,w in cp['beads']})
    p = Planner.__new__(Planner)
    p._context = {}
    p._path_support = None
    p.support = NS(beads=range(data['bead_count']), frozen=NS)
    p.audit = NS(scope=lambda **kwargs: nullcontext())
    p.plan = NS(instructions=range(cp['instructions']))
    p.settings = NS(line_width=.45, position_tolerance=.01, instruction_math=False)
    p.current_point = data['command']['point']
    checked, deposited, boundaries = [], [], []
    screen = future_access.local_short_targets

    def observe(points, ends, position, settings, path_index):
        checked.append((position, path_index))
        return screen(points, ends, position, settings, path_index)

    def deposit(planner, start, end, *args):
        assert planner._path_support._bead_limit == 21891
        deposited.append(end.tolist())

    monkeypatch.setattr(future_access, 'local_short_targets', observe)
    monkeypatch.setattr(height_profile, 'print_height_profile', deposit)
    p._save_edge_boundary = lambda sid, pos: boundaries.append((sid, pos))
    assert p._continue_saved_edges(NS(id=cp['chunk']), resume, cp['contour'])
    assert checked == [(1, 13), (2, 13)]
    assert deposited == state['points'][2:]
    assert boundaries == [(state['id'], 2)]
    assert p._path_support is None
