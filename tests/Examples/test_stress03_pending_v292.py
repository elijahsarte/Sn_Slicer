"""Stress 03 .283 trial 20261220T070713-781f646f, layer 61, contour 783.

Rebase commands 41005–41023 to the current path. Use an empty material
page for selection only. Native replay uses the full original prefix.
"""
from pathlib import Path
import json
import numpy as np
import pytest
from sn_slicer.recovery import load_saved_slice
from sn_slicer.snapshot import StateLog


@pytest.mark.parametrize('pending', [True, False])
def test_second_interruption_preserves_selected_verification_target(tmp_path, pending):
    fixtures = Path(__file__).parent/'fixtures'
    source = json.loads((fixtures/'stress03_native_settings_v107.json').read_text())
    commands = json.loads((fixtures/'stress03_pending_v292.json').read_text())
    record = json.loads((fixtures/'stress03_contour783_v288.json').read_text())
    state = dict(record['state'], path_begin=0, support_limit=0)
    cp = dict(record['checkpoint'], version=3, instructions=18)
    assert commands[17]['point'] == state['points'][state['ends'][5]]
    path = tmp_path/'interrupted.snlog'
    log = StateLog(path)
    try:
        with np.load(fixtures/'stress03_model_v106.npz') as mesh:
            log.set_state('document', dict(vertices=mesh['vertices'], faces=mesh['faces'],
                          source=source['source'], sha256=source['source_sha256'], translation=[0.]*3))
        for key in ('machine', 'settings'):
            log.set_state(key, source[key])
        log.set_state('inherited_resume', dict(
            instructions=commands[:18], checkpoint=cp, path_state=state,
            beads=[[i,c['bead_height'],.45] for i,c in enumerate(commands[:18]) if c['kind']=='extrude'],
            material_page=dict(sphere_start=0, bead_start=0, centers=[], bead_centers=[]),
            verification_prefix=commands if pending else None,
            requested_instruction_count=19 if pending else 18))
    finally:
        log.close()
    saved = load_saved_slice(path)
    assert saved.pending_verification is pending
    if pending:
        # Even matching failure coordinates cannot turn the inherited
        # verification target into a discarded child trial.
        saved.checkpoints[0]['material_page']['complete_geometry'] = True
        saved.terminal_result = dict(stage='failure', data=dict(
            code='SEGMENT_TIME_LIMIT', context=dict(chunk=cp['chunk'], contour=783,
            layer=61, point=7, instruction=18)))
        assert saved.failed_edge_retry() is None
    retry = saved.retry()
    assert len(retry.instructions) == 18 and retry.checkpoint['edge_position'] == 6
    assert saved.at(18).verification_prefix is None
    assert retry.requested_instruction_count == (19 if pending else 18)
    if pending:
        assert len(retry.verification_prefix) == 19
        assert retry.verification_prefix[-1].point == commands[-1]['point']
        assert 18 not in retry.beads
    else:
        assert retry.verification_prefix is None
