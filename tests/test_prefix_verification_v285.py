"""Checkpoint-free commands are verification targets, even with shortcuts off."""
from dataclasses import replace
import pytest

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.planner import Planner
from sn_slicer.recovery import load_saved_slice
from test_resume_slicing import fixture_job


@pytest.mark.parametrize('fast', [False, True])
def test_changed_fill_height_is_rejected_during_prefix_reproduction(tmp_path, fast):
    document, machine, settings = fixture_job(record_replay=False, fast_slicing=fast,
                                               parallel_slicing=False)
    audit = Audit(settings, tmp_path/'original')
    try:
        plan = Planner(document, machine, settings, audit).run()
    finally:
        audit.close()
    if fast:
        assert plan.stats['inplane_shortcut_rows'] > 0
    saved = load_saved_slice(audit.state_path)
    saved.checkpoints = []
    index = next(i for i, cmd in enumerate(saved.instructions)
                 if cmd.role == 'solid' and cmd.kind == 'extrude')
    saved.instructions[index] = replace(saved.instructions[index], bead_height=0.25)
    target = saved.at(index + 1)
    recovered = Audit(settings, tmp_path/'verification')
    try:
        with pytest.raises(PlanningError) as failure:
            Planner(document, machine, settings, recovered).run(resume=target)
        assert failure.value.code == 'RESUME_PREFIX_MISMATCH'
        assert failure.value.details['instruction'] == index + 1
        assert failure.value.details['checkpoint_instructions'] == 0
        assert failure.value.details['bead_height_changed']
        assert len(target.instructions) == index + 1
        assert target.checkpoint is None and not target.material_pages
    finally:
        recovered.close()
