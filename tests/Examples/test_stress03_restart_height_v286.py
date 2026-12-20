"""Stress 03 .283 trial 20261220T070713-781f646f, command 20617."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.planner import Planner, Instruction


@pytest.mark.parametrize('damage', ['half', 'nan', 'negative_width', 'missing', 'intact', 'legacy'])
def test_preflight_before_material_or_command_mutation(damage):
    record = json.loads((Path(__file__).parent/'fixtures/stress03_restart_height_v286.json').read_text())
    cmd = Instruction(**record['command'])
    height, width = record['dimensions']
    assert cmd.bead_height == height == 0.3977050181361219
    altered = dict(half=height/2, nan=float('nan'), legacy=None).get(damage, height)
    beads = {} if damage == 'missing' else {0: (height, -width if damage == 'negative_width' else width)}
    trial = SimpleNamespace(instructions=[replace(cmd, bead_height=altered)], beads=beads)
    calls = []
    planner = SimpleNamespace(_restore_material_pages=lambda r: calls.append(r) or True,
                              _finish_prefix_restore=lambda r: None)
    if damage in ('intact', 'legacy'):
        Planner._restore_prefix(planner, trial)
        assert calls == [trial]
    else:
        with pytest.raises(PlanningError) as error:
            Planner._restore_prefix(planner, trial)
        assert error.value.code == 'RESUME_INSTRUCTION'
        assert error.value.details['instruction'] == 1
        assert not calls
