"""Stress 03 .221 run 20261219T070352-ae3e4deb, chunk-002 shell timeout."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import hollow_solid
from sn_slicer.__main__ import _failure_summary
from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Settings


def test_whole_shell_allowance_keeps_both_stops(tmp_path, monkeypatch):
    # Use the exact worker input. Model a still-busy child and elapsed time
    # independently of this host's native geometry speed.
    with np.load(Path(__file__).parent/'fixtures/stress03_shell_v226.npz') as source:
        data = json.loads(str(source['metadata']))
        mesh = trimesh.Trimesh(source['vertices'], source['faces'], process=False)
    settings = Settings.model_validate(data['settings']).model_copy(update={
        'record_state':False, 'record_replay':False, 'visual_enabled':False})
    events = []
    audit = Audit(settings, tmp_path, events.append, background=True,
                  callback_mode='progress', progress_interval=0)
    now = [10.]
    calls = []

    class Worker:
        def __init__(self, command, **kwargs):
            with np.load(Path(kwargs['cwd'])/'input.npz') as saved:
                np.testing.assert_array_equal(saved['vertices'], mesh.vertices)
                np.testing.assert_array_equal(saved['faces'], mesh.faces)
            calls.append('started')

        def poll(self):
            return None

        def kill(self):
            calls.append('killed')

        def wait(self, timeout):
            calls.append('waited')

    def sleep(seconds):
        calls.append('slept')
        now[0] += settings.field_meshing_time_limit

    monkeypatch.setattr(hollow_solid, 'time', SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    monkeypatch.setattr(hollow_solid, 'subprocess', SimpleNamespace(Popen=Worker, STDOUT=hollow_solid.subprocess.STDOUT))
    try:
        with pytest.raises(PlanningError) as caught:
            hollow_solid.prepare_hollow_solid(mesh, settings, audit)
    finally:
        audit.close()
    assert calls == ['started','slept','killed','waited']
    exc = caught.value
    assert exc.code == data['details']['partition_shell']['code'] == 'FIELD_SHELL_TIME_LIMIT'
    assert exc.details['elapsed_s'] == exc.details['seconds'] == 120
    assert exc.details['machine_printability'] == 'undetermined'
    assert not exc.details['kinematics_evaluated']
    start, = [event for event in events if event['stage']=='field_shell_begin']
    assert '120 s' in start['message']
    original = PlanningError(data['code'], data['error'], **data['details'])
    assert original.code == 'FIELD_MESHER_TIME_LIMIT'
    summary = _failure_summary(original)
    assert data['error'] in summary and str(exc) in summary
    assert _failure_summary(ValueError('unrelated')) == 'unrelated'
