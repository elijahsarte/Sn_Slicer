"""Stress 15 .228, command 4175. Replay _append against the exact saved travel."""
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Machine, Settings
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner, Instruction

FIX = Path(__file__).parent / 'fixtures'


@pytest.mark.parametrize('change', ['travel', 'height', 'missing', 'legacy', 'same'])
def test_reproduction_checks_before_appending(tmp_path, change):
    data = json.loads((FIX/'stress15_prefix_v230.json').read_text())
    with np.load(FIX/'stress15_anchor_v222.npz') as f:
        source = json.loads(str(f['metadata']))
    settings = Settings.model_validate(source['settings']).model_copy(update={
        'record_state':False, 'record_replay':False, 'visual_enabled':False})
    audit = Audit(settings, tmp_path)
    try:
        # Earlier slots only provide the command number for this predicate.
        p = Planner(Document(trimesh.Trimesh(), 'prefix', source['model_sha256'], np.zeros(3)),
                    Machine.model_validate(source['machine']), settings, audit)
        if change == 'travel':
            expected, actual = (Instruction(**data['details'][key]) for key in ('expected','actual'))
            previous = data['previous']
            index = data['details']['instruction']-1
        else:
            expected, actual = Instruction(**data['extrude']), Instruction(**data['extrude'])
            previous = data['preceding_extrude']
            index = 4180
            if change == 'height':
                actual.bead_height *= .9
            if change == 'missing':
                actual.bead_height = None
            if change == 'legacy':
                expected.bead_height = None
        p.q = np.array(previous['joints'])
        p.current_point = np.array(previous['point'])
        p._context.update(chunk=actual.chunk,layer=actual.layer,role=actual.role)
        p.plan.instructions = [None]*index
        p._verify_prefix = [None]*index + [expected]
        p._verification_boundary = data['boundary']
        def append():
            p._append(np.array(actual.joints), np.array(actual.point), np.array(actual.normal),
                      actual.kind, actual.mode, actual.extrusion, actual.seconds, bead_height=actual.bead_height)
        if change in ('legacy', 'same'):
            append()
            assert p._verify_prefix is None
        else:
            with pytest.raises(PlanningError) as failure:
                append()
            assert failure.value.code == data['code']
            assert failure.value.details['instruction'] == index+1
            assert failure.value.details['checkpoint_instructions'] == 4173
            assert len(p.plan.instructions) == index
            np.testing.assert_array_equal(p.q, previous['joints'])
    finally:
        audit.close()
