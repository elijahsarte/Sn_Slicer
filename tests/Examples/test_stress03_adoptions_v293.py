"""Stress 03 .283 events 4825 and 157371, run 20261220T070713-781f646f.

Interrupt the production journal before, between and after certificate
installations. No paths or physical commands are required for this test.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Machine, Settings
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner
from sn_slicer.recovery import ResumePoint, load_saved_slice


@pytest.mark.parametrize('installed', [0, 1, 2, 'conflict', 'later'])
def test_keep_ordered_certificates_across_interruption(tmp_path, monkeypatch, installed):
    fixtures = Path(__file__).parent/'fixtures'
    source = json.loads((fixtures/'stress03_native_settings_v107.json').read_text())
    events = json.loads((fixtures/'stress03_adoptions_v293.json').read_text())
    replayed = events[:installed] if isinstance(installed, int) else list(events)
    if installed == 'conflict':
        replayed[0] = dict(events[0], first_available_layer=5)
    elif installed == 'later':
        replayed.append(dict(events[-1], path_index=100))
    with np.load(fixtures/'stress03_model_v106.npz') as data:
        mesh = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
    document = Document(mesh, source['source'], source['source_sha256'], np.zeros(3))
    machine = Machine.model_validate(source['machine'])
    settings = Settings.model_validate(source['settings'])
    resume = ResumePoint(tmp_path/'parent.snlog', [], None, {}, shortcut_adoptions=events)
    audit = Audit(settings, tmp_path/'child')
    emit = audit.emit

    def interrupt(stage, *args, **kwargs):
        result = emit(stage, *args, **kwargs)
        if stage == 'machine':
            for event in replayed:
                emit('shortcut_adoption', 'Replayed certificate', data=event)
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(audit, 'emit', interrupt)
    try:
        planner = Planner(document, machine, settings, audit)
        with pytest.raises(KeyboardInterrupt):
            planner._run(resume=resume)
    finally:
        audit.close()
    if installed == 'conflict':
        with pytest.raises(PlanningError) as error:
            load_saved_slice(audit.state_path)
        assert error.value.code == 'RESUME_GEOMETRY_MISMATCH'
    else:
        expected = replayed if installed == 'later' else events
        assert load_saved_slice(audit.state_path).at().shortcut_adoptions == expected
