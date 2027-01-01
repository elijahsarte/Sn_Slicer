"""Whole-wall proof extensions require finished edges, not failed attempts."""
from types import SimpleNamespace
import pytest
from sn_slicer import sharp_return_wall as wall
from sn_slicer.audit import PlanningError


class ClockAudit:
    def __init__(self, clock, deadline):
        self.clock=clock;self._deadline=deadline;self.events=[]
    def checkpoint(self):
        if self._deadline <= self.clock[0]:
            raise PlanningError('SEGMENT_TIME_LIMIT','Expired')
    def emit(self,*args,**kwargs):self.events.append((args,kwargs))


def test_progress_renews_only_at_completed_edges_and_respects_cap(monkeypatch):
    now=[0.];monkeypatch.setattr(wall.time,'monotonic',lambda:now[0])
    a=ClockAudit(now,60.);progress=wall.WallProofProgress(a,120.,30.)
    now[0]=20.;progress(a);assert a._deadline==60. and progress.completed_edges==1
    now[0]=50.;progress(a);assert a._deadline==90.
    now[0]=80.;progress(a);assert a._deadline==120.
    now[0]=110.;progress(a);assert a._deadline==120.
    assert progress.extensions==2 and len(a.events)==2
    assert progress.completed_edges==4


def test_expired_or_unrelated_trial_cannot_renew(monkeypatch):
    now=[61.];monkeypatch.setattr(wall.time,'monotonic',lambda:now[0])
    a=ClockAudit(now,60.);progress=wall.WallProofProgress(a,120.,30.)
    progress(ClockAudit(now,100.));assert progress.completed_edges==0
    with pytest.raises(PlanningError,match='Expired'):progress(a)
    assert a._deadline==60. and not a.events


def test_enclosing_cap_remains_binding(monkeypatch):
    now=[50.];monkeypatch.setattr(wall.time,'monotonic',lambda:now[0])
    a=ClockAudit(now,60.);progress=wall.WallProofProgress(a,63.,30.)
    progress(a);assert a._deadline==63.
    now[0]=62.;progress(a);assert a._deadline==63. and progress.extensions==1


def test_hard_proof_allowance_scales_with_mapped_wall_size():
    from sn_slicer.config import Settings
    settings=Settings(segment_time_limit=30.,arrival_time_limit=60.)
    assert wall.whole_wall_hard_allowance(settings,4)==pytest.approx(120.)
    assert wall.whole_wall_hard_allowance(settings,182)==pytest.approx(678.75)
    assert wall.whole_wall_hard_allowance(settings,10000)==pytest.approx(720.)


def test_complete_wall_record_allowance_scales_with_the_bounded_envelope():
    from sn_slicer.config import Settings
    settings=Settings(segment_time_limit=30.,arrival_time_limit=60.)
    assert wall.whole_wall_record_allowance(settings,4)==50000
    assert wall.whole_wall_record_allowance(settings,137)==130560
    assert wall.whole_wall_record_allowance(settings,182)==173760
    assert wall.whole_wall_record_allowance(settings,10000)==184320
