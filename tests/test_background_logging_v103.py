"""The journal must stay in the slicer's own OS process."""
import multiprocessing
import os
import threading
from sn_slicer.audit import Audit
from sn_slicer.config import Settings
from sn_slicer.snapshot import StateLog, StateReader


def test_writer_same_pid_distinct_thread_no_spawn_or_environment_changes(tmp_path, monkeypatch):
    owner = (os.getpid(), threading.get_ident())
    observations = []
    original = StateLog.append
    def observed(self, event):
        observations.append((os.getpid(), threading.get_ident()))
        return original(self, event)
    def forbidden(*args, **kwargs):
        raise AssertionError('Logging must not launch processes')
    monkeypatch.setattr(StateLog, 'append', observed)
    monkeypatch.setattr(multiprocessing.process.BaseProcess, 'start', forbidden)
    env = dict(os.environ)
    priority = os.getpriority(os.PRIO_PROCESS, 0) if hasattr(os, 'getpriority') else None
    a = Audit(Settings(), tmp_path, background=True)
    writer = a.state_log._thread
    try:
        assert isinstance(writer, threading.Thread) and writer.is_alive()
        a.emit('sample', 'same process')
    finally:
        a.close()
    assert len(observations) == 2
    assert set(observations) == {(owner[0], writer.ident)}
    assert writer.ident != owner[1]
    assert dict(os.environ) == env
    if priority is not None:
        assert os.getpriority(os.PRIO_PROCESS, 0) == priority
    assert not writer.is_alive() and not a.state_log._receiver.is_alive()
    stats = a.state_log.logging_statistics()
    assert stats['writer_backend'] == 'thread' and stats['ipc_sender_cpu_s'] == 0
    assert stats['writer_cpu_s'] <= stats['writer_wall_s'] + .001


def test_blocked_writer_does_not_block_normal_producer(tmp_path, monkeypatch):
    original = StateLog.append
    entered, release, submitted = threading.Event(), threading.Event(), threading.Event()
    def blocked(self, event):
        if event['message'] == 'block on storage':
            entered.set()
            if not release.wait(5):
                raise TimeoutError('test gate timed out')
        return original(self, event)
    monkeypatch.setattr(StateLog, 'append', blocked)
    a = Audit(Settings(), tmp_path, background=True)
    error = []
    def producer():
        try:
            a.emit('sample', 'still computing')
            submitted.set()
        except BaseException as exc:
            error.append(exc)
    try:
        a.emit('sample', 'block on storage')
        a.state_log.publish()
        assert entered.wait(2)
        t = threading.Thread(target=producer)
        t.start()
        assert submitted.wait(1), error
        assert not release.is_set()
        assert a.state_log.logging_statistics()['pending_batches'] >= 1
    finally:
        release.set()
        if 't' in locals(): t.join(2)
        a.close()
    r=StateReader(a.state_path)
    try:
        assert r.event(2)['message'] == 'block on storage'
        assert r.event(3)['message'] == 'still computing'
    finally: r.close()


def test_several_writers_close_without_leaking_threads(tmp_path):
    audits=[Audit(Settings(),tmp_path,background=True) for _ in range(3)]
    try:
        for i,a in enumerate(audits):a.emit('sample',str(i))
    finally:
        for a in audits:a.close()
    for i,a in enumerate(audits):
        assert not a.state_log._thread.is_alive()
        assert not a.state_log._receiver.is_alive()
        r=StateReader(a.state_path)
        try: assert r.event(2)['message']==str(i)
        finally:r.close()
