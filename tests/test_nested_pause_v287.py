"""A pause inside a private segment must also suspend its parent clock."""
import threading
from types import SimpleNamespace as NS

import pytest
from sn_slicer import audit
from sn_slicer.deposition_recovery import TrialAudit


@pytest.mark.parametrize('private', [False, True])
def test_nested_pause_and_overlapping_journal_wait_count_once(monkeypatch, private):
    clock = NS(monotonic=lambda: clock.now, now=100.)
    monkeypatch.setattr(audit, 'time', clock)
    owner = audit.Audit.__new__(audit.Audit)
    owner._background = NS(backpressure_seconds=0.)
    owner._background_progress = owner._apply_runtime_options = lambda: None
    owner._deadline = None
    owner._deadline_details = {}
    owner.cancel, owner.pause = threading.Event(), threading.Event()
    child = TrialAudit(owner) if private else owner
    if private:
        from sn_slicer import deposition_recovery
        monkeypatch.setattr(deposition_recovery, 'time', clock)

    def resume(timeout):
        clock.now += 40.
        owner._background.backpressure_seconds += 7.
        owner.pause.set()
        return True

    original_wait = owner.pause.wait
    monkeypatch.setattr(owner.pause, 'wait', resume)
    with owner.deadline(30., operation='outer'):
        with child.deadline(5., operation='inner'):
            clock.now += 2.
            child.checkpoint()
            assert child._deadline == pytest.approx(145.)
        assert owner._deadline == pytest.approx(170.)
        monkeypatch.setattr(owner.pause, 'wait', original_wait)
        clock.now = 169.
        owner.checkpoint()
        clock.now = 171.
        with pytest.raises(audit.PlanningError) as failure:
            owner.checkpoint()
        assert failure.value.details['operation'] == 'outer'
    assert owner._deadline is None
