"""Planning budgets count computation, not measured lossless journal stalls."""
from types import SimpleNamespace as NS
import threading
import pytest
import sn_slicer.audit as audit_module
from sn_slicer.audit import Audit, PlanningError, Cancelled

@pytest.fixture
def simulated(monkeypatch):
    clock=NS(now=100.)
    monkeypatch.setattr(audit_module,'time',NS(monotonic=lambda:clock.now))
    a=Audit.__new__(Audit)
    a._background=NS(backpressure_seconds=0.)
    a._deadline=None
    a._deadline_details={}
    a.pause=threading.Event(); a.pause.set()
    a.cancel=threading.Event(); a._runtime_changes=[]
    a._background_progress=lambda:None
    a._apply_runtime_options=lambda:None
    def advance(active=0.,wait=0.):
        clock.now+=active+wait
        a._background.backpressure_seconds+=wait
    return a,advance

def test_recorded_timeout_scale(simulated):
    a,advance=simulated
    with a.deadline(30):
        advance(active=.005,wait=30.86)
        a.checkpoint()
        advance(active=30.)
        with pytest.raises(PlanningError) as e:a.checkpoint()
        assert e.value.code=='SEGMENT_TIME_LIMIT'

def test_nested_deadlines_do_not_lose_or_double_count_wait(simulated):
    a,advance=simulated
    with a.deadline(30):
        original=a._deadline
        with a.deadline(4):
            advance(active=1,wait=20)
            a.checkpoint()
        assert a._deadline==pytest.approx(original+20)
        with a.optional_search_deadline(2):
            advance(active=1,wait=7)
            a.checkpoint()
        assert a._deadline==pytest.approx(original+27)
        with a.rotary_search_deadline():
            advance(active=1,wait=5)
            a.checkpoint()
        assert a._deadline==pytest.approx(original+32)
        advance(active=28)
        with pytest.raises(PlanningError):a.checkpoint()
    assert a._deadline is None

def test_checkpoint_accounts_wait_inside_progress(simulated):
    a,advance=simulated
    a._background_progress=lambda:advance(wait=31)
    with a.deadline(30):a.checkpoint()

def test_real_elapsed_without_logger_wait_still_expires(simulated):
    a,advance=simulated
    with a.deadline(30):
        advance(active=31)
        with pytest.raises(PlanningError):a.checkpoint()

def test_cancellation_still_propagates(simulated):
    a,advance=simulated
    with a.deadline(30):
        advance(wait=31);a.cancel.set()
        with pytest.raises(Cancelled):a.checkpoint()

def test_real_bounded_queue_wait_is_excluded(tmp_path,monkeypatch):
    import sn_slicer.background_log as bg
    from sn_slicer.config import Settings
    entered, release=threading.Event(),threading.Event()
    def callback(event):
        if event['message']=='hold acknowledgement':
            entered.set()
            assert release.wait(5)
    a=Audit(Settings(),tmp_path,callback=callback,background=True)
    timer=None
    try:
        a.state_log.flush()
        monkeypatch.setattr(bg,'BACKLOG_BYTES',1)
        a.emit('sample','hold acknowledgement')
        a.state_log.publish()
        assert entered.wait(2)
        with a.deadline(.2):
            a.emit('sample','second batch')
            timer=threading.Timer(.5,release.set);timer.start()
            a.state_log.publish()
            assert a.state_log.backpressure_seconds>=.2
            a.checkpoint()
        assert a.state_log.logging_statistics()['backpressure_max_wait_s']>=.2
    finally:
        release.set()
        if timer:timer.join()
        a.close()
