"""Work-conserving preparation pool; no printer motion is parallelized.

The process-reuse integration case uses fork in portable POSIX CI to replace
native geometric work with deterministic CPU-only archives; production still
uses Windows-compatible spawn. Independent of the machine's axis topology.
"""
import importlib.util
import multiprocessing as mp
import os
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# The build container doesn't have the optional Manifold native wheel. These
# tests exercise only the preparation coordinator, never boolean geometry.
import pytest
pytest.importorskip("manifold3d", reason="Native dependency required; do not install process-wide test doubles")

from sn_slicer import preparation


def _stub_write_chunk(chunk, settings, audit, target):
    """Test-only, native-library-free chunk writer using a real child PID."""
    for i in range(900):
        audit.emit('synthetic_debug', 'Not actual machine movement', level='DEBUG',
                   data={'tick': i})
    if chunk.id == 'bad':
        raise RuntimeError('intentional geometry-worker error')
    time.sleep(chunk.delay)
    Path(target).write_text(str(os.getpid()), encoding='ascii')


def _chunk(index, delay=0.002):
    return SimpleNamespace(id=f'chunk-{index:03d}', delay=delay,
                           mesh=SimpleNamespace(vertices=np.array([
                               [0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])),
                           to_part=np.eye(4))


def _audit(directory):
    events = []
    audit = SimpleNamespace(directory=directory, cancel=threading.Event(),
                            pause=threading.Event(), checkpoint=lambda: None,
                            emit=lambda name, *args, **kwargs: events.append((name, args, kwargs)),
                            set_state=lambda *args: None)
    audit.pause.set()
    return audit, events


def test_audit_queue_never_blocks_lifecycle_when_full(tmp_path):
    audit, _ = _audit(tmp_path)
    producer = preparation.ParallelPreparation.__new__(preparation.ParallelPreparation)
    producer.audit = audit
    producer._stopping = threading.Event()
    producer._messages = __import__('queue').Queue()
    producer._dropped_diagnostics = 0
    for n in range(8000):
        producer._enqueue(('event', 0, {'chunk': 'a'}, 'solver', 'trace', {'i': n}))
    producer._enqueue(('layer', 'a', 0, 0, tmp_path / 'part.snpaths'))
    producer._enqueue(('done', 'a', 0, tmp_path / 'a.snpaths'))
    assert producer._messages.qsize() <= 2050
    assert producer._dropped_diagnostics >= 5950
    kinds = [producer._messages.get_nowait()[0] for _ in range(producer._messages.qsize())]
    assert kinds[-2:] == ['layer', 'done']


def test_scoped_geometry_failure_preserves_ready_earlier_chunk(tmp_path, monkeypatch):
    from queue import Queue
    from sn_slicer.audit import PlanningError

    audit, events = _audit(tmp_path)
    producer = preparation.ParallelPreparation.__new__(preparation.ParallelPreparation)
    producer.audit = audit
    producer.selected = {"earlier", "later"}
    producer._messages = Queue()
    producer._failure = None
    producer._recovered = {}
    producer._published = set()
    producer._layers = {"earlier": [], "later": []}
    producer._chunk_failures = {}
    producer.results = {"earlier": tmp_path/"earlier.snpaths"}
    earlier_layer = tmp_path/"earlier-layer.snpaths"
    failure = PlanningError("FIELD_CHART_SEARCH", "Rejected local chart", chunk="later")
    producer._messages.put(("chunk_failure", "later", 1, failure))
    producer._messages.put(("layer", "earlier", 0, 0, earlier_layer))
    producer._messages.put(("geometry_done", "earlier", 0, producer.results["earlier"]))
    monkeypatch.setattr(preparation, "read_paths", lambda path: iter([path]))

    assert list(producer.iter_paths("earlier")) == [earlier_layer]
    assert producer.wait_for("earlier") == producer.results["earlier"]
    with pytest.raises(PlanningError) as caught:
        list(producer.iter_paths("later"))
    assert caught.value is failure
    with pytest.raises(PlanningError) as caught:
        producer.wait_for("later")
    assert caught.value is failure
    assert any(stage == "parallel_chunk_failed" for stage, _, _ in events)


def test_worker_mesh_copy_keeps_geometry_without_native_index():
    import pickle
    import trimesh
    from sn_slicer.chunks import Chunk

    mesh = trimesh.creation.box()
    mesh.metadata['native_section'] = {'sha256': 'source-provenance'}
    native_index = mesh.triangles_tree
    chunk = Chunk('branch', mesh, np.eye(4), substrate=mesh, skin_context=mesh)
    packet = preparation._worker_geometry(chunk, ('mesh', 'part_mesh', 'substrate', 'skin_context'))
    restored = pickle.loads(pickle.dumps(packet))
    assert mesh.triangles_tree is native_index
    for copy in (restored.mesh, restored.substrate, restored.skin_context):
        np.testing.assert_array_equal(copy.vertices, mesh.vertices)
        np.testing.assert_array_equal(copy.faces, mesh.faces)
        assert copy.metadata['native_section'] == mesh.metadata['native_section']
        assert len(copy.triangles_tree) == len(mesh.faces)


@pytest.mark.skipif('fork' not in mp.get_all_start_methods(), reason='fork-backed native-free integration test')
def test_freed_workers_immediately_take_next_chunks_without_owner_drain(tmp_path, monkeypatch):
    # Fork keeps the test-only writer without overriding the production pool's
    # spawn policy. Actual worker objects are multiprocessing children.
    original_get_context = mp.get_context
    monkeypatch.setattr(preparation.mp, 'get_context',
                        lambda method: original_get_context('fork'))
    monkeypatch.setattr(preparation, '_write_chunk', _stub_write_chunk)
    audit, events = _audit(tmp_path)
    chunks = [_chunk(i) for i in range(1, 8)]
    producer = preparation.ParallelPreparation(chunks, SimpleNamespace(parallel_workers=2), audit)
    try:
        # Crucial: do not drain owner events while every worker repeatedly
        # finishes tasks. This previously could deadlock at 1024 queued events.
        assert producer._finished.wait(15), 'worker scheduling stalled without GUI/SQLite drainage'
        assert producer._failure is None, repr(producer._failure)
        assert set(producer.results) == {c.id for c in chunks}
        producer.drain(100000)
        lifecycle = [data['parallel_preparation'] for _, _, kw in events
                     if (data := kw.get('visual')) and 'parallel_preparation' in data
                     and data['parallel_preparation']['action'] in ('start', 'done')]
        assert sum(item['action'] == 'start' for item in lifecycle) == len(chunks)
        assert sum(item['action'] == 'done' for item in lifecycle) == len(chunks)
        active = {}
        per_slot = {}
        for item in lifecycle:
            slot = item['slot']
            if item['action'] == 'start':
                assert slot not in active
                active[slot] = item['chunk']
            else:
                assert active.pop(slot) == item['chunk']
                per_slot.setdefault(slot, []).append(item['chunk'])
        assert not active
        assert len(per_slot) == 2
        assert max(len(names) for names in per_slot.values()) >= 4
        # Each *slot* reuses an actual child process, not just the status color.
        for names in per_slot.values():
            assert len({producer.results[name].read_text() for name in names}) == 1
        assert producer._dropped_diagnostics > 0
    finally:
        producer.close()


@pytest.mark.skipif('fork' not in mp.get_all_start_methods(), reason='fork-backed native-free integration test')
def test_worker_error_aborts_pool_instead_of_silently_skipping_chunk(tmp_path, monkeypatch):
    original_get_context = mp.get_context
    monkeypatch.setattr(preparation.mp, 'get_context',
                        lambda method: original_get_context('fork'))
    monkeypatch.setattr(preparation, '_write_chunk', _stub_write_chunk)
    audit, _ = _audit(tmp_path)
    chunks = [_chunk(1), _chunk(2), _chunk(3), _chunk(4)]
    chunks[1].id = 'bad'
    producer = preparation.ParallelPreparation(chunks, SimpleNamespace(parallel_workers=2), audit)
    try:
        with pytest.raises(preparation.PlanningError, match='intentional geometry-worker error'):
            producer.wait_for('bad')
        assert producer._failure is not None
    finally:
        producer.close()


def test_same_frame_independent_chunks_are_available_to_workers_without_motion_test_certificate(tmp_path):
    import trimesh
    from sn_slicer.config import Settings
    left = trimesh.creation.box(extents=[2., 2., 2.])
    right = left.copy()
    right.apply_translation([10., 0., 0.])
    source = trimesh.util.concatenate([left, right])
    chunks = [SimpleNamespace(id='left', mesh=left, part_mesh=None, parent=None,
                              after=[], support_points=np.zeros((0, 3)),
                              to_part=np.eye(4), homogeneity=()),
              SimpleNamespace(id='right', mesh=right, part_mesh=None, parent=None,
                              after=[], support_points=np.zeros((0, 3)),
                              to_part=np.eye(4), homogeneity=())]
    audit, _ = _audit(tmp_path)
    settings = Settings(backend='builtin', chord_tolerance=.04,
                        parallel_slicing=True, parallel_workers=2,
                        fast_slicing=False, instruction_shortcut_version=6)
    report = preparation.certify_chunks(chunks, source, settings, audit)
    assert not any(r['eligible'] for r in report['chunks'])
    assert all(r['preparation_eligible'] for r in report['chunks'])
    # Isolated test certification still excludes these same-frame chunks;
    # independent geometry work nevertheless receives both assignments.
    class FakePool:
        def __init__(self, selection, *_, **options):
            self.selected = {c.id for c in selection}
    original_pool = preparation.ParallelPreparation
    try:
        preparation.ParallelPreparation = FakePool
        pool = preparation.prepare_parallel(chunks, settings, audit, report, stream=True)
        assert pool.selected == {'left', 'right'}
    finally:
        preparation.ParallelPreparation = original_pool
