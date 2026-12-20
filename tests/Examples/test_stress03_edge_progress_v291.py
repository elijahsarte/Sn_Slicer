"""Stress 03 .283, chunk 002, layer 2, contour 13, checkpoint 159278.

Use the actual final extrusion and path metadata from trial
20261220T070713-781f646f. Earlier commands are placeholders because
only the boundary and its final nominal endpoint are under test.
"""
from pathlib import Path
import json
from types import SimpleNamespace as NS

import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.planner import Instruction, Planner


@pytest.mark.parametrize('position', [0, 1, 2])
def test_cursor_agrees_with_committed_source_endpoint(position):
    data = json.loads((Path(__file__).parent/'fixtures/stress03_wall13_v290.json').read_text())
    state, checkpoint = data['state'], data['checkpoint']
    assert checkpoint['edge_position'] == 1 and len(state['ends']) == 3
    commands = [NS(kind='travel')] * state['path_begin'] + [Instruction(**data['command'])]
    resume = NS(instructions=commands, path_state=state,
                checkpoint=dict(checkpoint, edge_position=position),
                beads={i:(h, w) for i, h, w in checkpoint['beads']})
    calls = []
    planner = NS(_restore_material_pages=lambda r: calls.append(r) or True,
                 _finish_prefix_restore=lambda r: None)
    if position == 1:
        Planner._restore_prefix(planner, resume)
        assert calls == [resume]
    else:
        with pytest.raises(PlanningError) as exc:
            Planner._restore_prefix(planner, resume)
        assert exc.value.code == 'RESUME_GEOMETRY_MISMATCH'
        assert not calls
