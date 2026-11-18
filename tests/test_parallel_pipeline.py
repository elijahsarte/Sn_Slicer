"""No-GUI tests for the worker/printer handoff and UI status semantics."""
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from sn_slicer.preparation import ParallelPreparation
from sn_slicer.parallel_preview import ParallelPreview


def test_stream_releases_base_before_branch_and_audits_on_owner_thread(tmp_path, monkeypatch):
    owner = threading.get_ident()
    items = []
    audit = SimpleNamespace(
        directory=tmp_path, cancel=threading.Event(), pause=threading.Event(),
        checkpoint=lambda: None,
        emit=lambda *a, **kw: items.append((threading.get_ident(), a, kw)),
        set_state=lambda *a: items.append((threading.get_ident(), a, None)))
    audit.pause.set()
    allow_branch = threading.Event()
    def simulated_preparation(self):
        self._enqueue(('start', 'base', 0))
        self.results['base'] = tmp_path/'base.snpaths'
        self._enqueue(('done', 'base', 0, self.results['base']))
        self._enqueue(('start', 'branch', 1))
        allow_branch.wait(1.)
        if not self._stopping.is_set():
            self.results['branch'] = tmp_path/'branch.snpaths'
            self._enqueue(('done', 'branch', 1, self.results['branch']))
        self._finished.set()
    monkeypatch.setattr(ParallelPreparation, '_produce', simulated_preparation)
    producer = ParallelPreparation([SimpleNamespace(id='base'), SimpleNamespace(id='branch')],
                                   SimpleNamespace(parallel_workers=2), audit)
    try:
        assert producer.wait_for('base').name == 'base.snpaths'
        assert 'branch' not in producer._published
        allow_branch.set()
        assert producer.wait_for('branch').name == 'branch.snpaths'
        assert all(tid == owner for tid, _, _ in items)
    finally:
        allow_branch.set()
        producer.close()


class _Plotter:
    def __init__(self):
        self.text = None
        self.geometry = []
    def add_text(self, value, **kwargs):
        self.text = value
    def remove_actor(self, *args, **kwargs):
        self.text = None
    def add_mesh(self, *args, **kwargs):
        self.geometry.append((args, kwargs))


def test_parallel_status_never_draws_fictitious_nozzle_or_material():
    plotter = _Plotter()
    view = ParallelPreview(plotter)
    view.ingest({'slot': 0, 'chunk': 'core', 'action': 'start'})
    view.ingest({'slot': 1, 'chunk': 'branch', 'action': 'stage', 'stage': 'tetrahedralize'})
    view.ingest({'slot': 0, 'chunk': 'core', 'action': 'progress', 'paths': 48, 'layer': 2})
    view.redraw(None, 0., True)
    assert 'NOT PRINTING' in plotter.text
    assert '48 paths' in plotter.text
    assert 'tetrahedralize' in plotter.text
    assert not plotter.geometry
    view.ingest({'slot': 0, 'chunk': 'core', 'action': 'done'})
    view.redraw(None, 1., True)
    assert 'paths ready' in plotter.text
    view.clear()
    assert plotter.text is None
