"""Stress 03 trial 20261220T070713-781f646f (.283), contour 783.

Use the recorded last checkpoint metadata with a minimal command stream
and empty material deltas to isolate boundary selection. No motion replay.
"""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from sn_slicer.recovery import SavedSlice


@pytest.mark.parametrize('damage', ['absent', 'null', 'id_only', 'runtime_only', 'intact'])
def test_interrupt_with_incomplete_cursor_never_becomes_completed_contour(tmp_path, damage):
    data = json.loads((Path(__file__).parent/'fixtures/stress03_contour783_v288.json').read_text())
    cp = data['checkpoint']
    state = data['state']
    assert cp['edge_position'] == 6 and len(state['ends']) == 20
    page = dict(sphere_start=0, bead_start=0, centers=[], bead_centers=[])
    cp['material_page'] = page
    prior = dict(cp, instructions=41020, edge_position=5)
    if damage != 'intact':
        del cp['edge_position']
    if damage == 'null':
        cp['edge_position'] = None
    if damage == 'id_only':
        del cp['path_runtime']
    if damage == 'runtime_only':
        del cp['path_state_id']
    commands = [NS(kind='travel')] * 41023
    saved = SavedSlice(tmp_path/'copy.snlog', None, None, None, commands,
                       [prior, cp], {}, path_states={state['id']: state})
    resume = saved.at()
    assert resume.checkpoint is (cp if damage == 'intact' else prior)
    assert resume.verification_prefix == commands
    assert resume.path_state is state
