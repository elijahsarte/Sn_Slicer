from dataclasses import asdict

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Settings, default_machine
from sn_slicer.export import load_replay, save_replay
from sn_slicer.geometry import Document
from sn_slicer.instruction_blocks import recipe, records
from sn_slicer.planner import Instruction, Planner
from sn_slicer.recovery import load_saved_slice
from sn_slicer.snapshot import StateReader
from sn_slicer.support import MaterialSupport
from sn_slicer.ui_data import EventSpool, StateEventStore


def test_instruction_recipe_preserves_commands_and_rejects_invalid_sizes():
    source = Instruction('extrude', [1, 2, .4, 0, 0, 37], [1, 2, .4], [0, 0, 1],
                         .7, .123, 'chunk-001', 0, 'rotary', 'wall')
    block = recipe([source], 3, .8, 1, 2, timing_guard=True)
    commands = list(records(block))
    for i, command in enumerate(commands, 1):
        assert command['joints'][2] == source.joints[2]+i*.8
        assert command['point'][2] == source.point[2]+i*.8
        assert command['layer'] == i*2
        assert command['extrusion'] == source.extrusion
        assert command['normal'] == source.normal
        assert command['seconds'] > source.seconds
    with pytest.raises(ValueError):
        list(records({**block, 'copies': 1_000_001}))


def test_tilted_chunk_recipe_transports_part_and_joint_axes_independently():
    source=Instruction('extrude',[1.,2.,3.,-90.,0.,0.],[1.,-3.,2.],[0.,-1.,0.],
                       .4,.2,'side',2,'conventional','solid',.4)
    block=recipe([source],3,.8,1,2,point_axis=[0.,-1.,0.],joint_axis=[0.,0.,1.,0.,0.,0.])
    for index,record in enumerate(records(block),1):
        np.testing.assert_allclose(record['point'],np.asarray(source.point)+[0.,-.8*index,0.])
        np.testing.assert_allclose(record['joints'],np.asarray(source.joints)+[0.,0.,.8*index,0.,0.,0.])
        assert record['bead_height']==.4 and record['extrusion']==.2
        assert record['normal']==source.normal and record['layer']==2+2*index
    with pytest.raises(ValueError):list(records({**block,'point_axis':[0.,0.,0.]}))


def test_retained_replay_batch_cannot_pin_the_worker_array_buffers():
    from sn_slicer.replay_view import ReplayView
    view=ReplayView()
    for i in range(5):view.motion(i,{'point':[float(i),0.,0.],'kind':'extrude','mode':'conventional','role':'solid'})
    batches=view.batches(0,4,2);first=next(batches)
    points=first[2];saved=points.copy()
    view.motion(5,{'point':[5.,0.,0.],'kind':'extrude','mode':'conventional','role':'solid'})
    np.testing.assert_array_equal(points,saved)
    assert len(view.positions)==6
    assert list(batches)


def test_bulk_shortcut_skips_geometry_and_appears_at_commit_in_all_replays(tmp_path, monkeypatch):
    mesh = trimesh.creation.box([4., 4., 4.]); mesh.apply_translation([0, 0, 2])
    config = Settings(layer_height=.4, walls=1, infill=1., solid_layers=0,
                      record_state=True, record_replay=True, visual_enabled=True,
                      output_directory=str(tmp_path/'output'))
    document = Document(mesh, 'cube', 'cube', np.zeros(3))
    store = EventSpool()
    audit = Audit(config, tmp_path/'run', callback=store.put)
    planner = Planner(document, default_machine(), config, audit)
    generated, appended = [], []
    emit, append = audit.emit, planner._append
    def observe(stage, *args, **kwargs):
        if stage == 'layer_paths': generated.append(kwargs['data']['layer'])
        return emit(stage, *args, **kwargs)
    def ordinary(*args, **kwargs):
        if args[3] == 'extrude':
            appended.append(planner._context['layer'])
        return append(*args, **kwargs)
    monkeypatch.setattr(audit, 'emit', observe)
    monkeypatch.setattr(planner, '_append', ordinary)
    monkeypatch.setattr('sn_slicer.instruction_shortcuts._path_equal',
                        lambda *args: pytest.fail('Copied layers must not be constructed and compared'))
    try:
        plan = planner.run()
    finally:
        audit.close()
    assert plan.complete and plan.stats['shortcut_layers'] > 0
    complete = [i for i in range(len(store)) if store[i]['stage'] == 'chunk_complete']
    assert len(complete) == 1
    assert not any(store[i]['stage'] == 'instruction' and store[i]['context'].get('shortcut_chunk')
                   for i in range(len(store)))
    commit = next(i for i in range(len(store)) if store[i]['stage'] == 'instruction_cycle')
    count = store[commit]['data']['count']
    copied_layers = {record['layer'] for record in records(store[commit]['data']['block'])
                     if record['kind'] == 'extrude'}
    assert copied_layers.difference(generated)
    assert copied_layers.isdisjoint(appended)

    def assert_commit(index, position):
        before, _, first = index.window(position-1, 10000)
        after, _, end = index.window(position, 10000)
        assert before > 0 and after-before == count
        assert 'interpolated' in {style[0] for _, style, *_ in index.batches(first, end, 1024)}

    assert_commit(store.replay_view, commit)
    assert store.replay_view.window(complete[0], 1000) == store.replay_view.window(complete[0]-1, 1000)
    reader = StateReader(audit.state_path)
    try:
        assert [Instruction(**r) for r in reader.instructions()] == plan.instructions
        assert reader.db.execute("SELECT count(*) FROM events WHERE stage='instruction_cycle'").fetchone()[0] == 1
        individual = reader.db.execute("SELECT count(*) FROM events WHERE stage='instruction'").fetchone()[0]
        assert individual == len(plan.instructions)-plan.stats['shortcut_instructions']
        indexed = StateEventStore(reader)
        assert [Instruction(**r) for r in indexed.index_replay()] == plan.instructions
        assert_commit(indexed.replay_view, indexed.sequences.index(store[commit]['sequence']))
    finally:
        reader.close()
    replay = save_replay(tmp_path/'cube.snreplay', document, default_machine(), config,
                         audit.events_path, state_path=audit.state_path)
    assert load_saved_slice(replay).instructions == plan.instructions
    replay_store = EventSpool()
    load_replay(replay, event_sink=replay_store.put)
    assert_commit(replay_store.replay_view, next(
        i for i in range(len(replay_store)) if replay_store[i]['stage'] == 'instruction_cycle'))
    replay_store.close()
    store.close()


def test_bulk_material_support_matches_original_translated_boxes():
    config = Settings(layer_height=.4)
    copied, ordinary = MaterialSupport(config, None), MaterialSupport(config, None)
    segments = [(np.array([-1., y, .4]), np.array([1., y, .4])) for y in (-.2, .2)]
    up = np.array([0., 0., 1.])
    for a, b in segments:
        copied.add(a, b, up, .4)
    copied.copy_material(0, [.8, 1.6])
    for dz in (0., .8, 1.6):
        for a, b in segments:
            ordinary.add(a+[0, 0, dz], b+[0, 0, dz], up, .4)
    ordinary.planar_layers.clear()
    points = np.random.default_rng(32).uniform([-2, -1, .2], [2, 1, 2.6], (700, 3))
    normals = np.tile(up, (len(points), 1))
    np.testing.assert_array_equal(copied.contacts(points, normals, .4), ordinary.contacts(points, normals, .4))
    for actual, expected in zip(copied.beads, ordinary.beads, strict=True):
        # Translating an accepted centre and recomputing a translated bead's
        # midpoint can differ by one floating-point ulp.
        for a, b in zip(actual, expected): np.testing.assert_allclose(a, b, rtol=0, atol=1e-14)


def test_bulk_storage_failure_cannot_fall_back_to_per_instruction_planning(tmp_path, monkeypatch):
    mesh = trimesh.creation.box([4, 4, 4]); mesh.apply_translation([0, 0, 2])
    config = Settings(layer_height=.4, walls=1, solid_layers=0, infill=1., record_state=False,
                      record_replay=False, visual_enabled=False, output_directory=str(tmp_path/'out'))
    audit = Audit(config, tmp_path)
    planner = Planner(Document(mesh, 'cube', 'cube', np.zeros(3)), default_machine(), config, audit)
    emit = audit.emit
    def fail(stage, *args, **kwargs):
        if stage == 'instruction_cycle':
            raise PlanningError('LOG_STORAGE', 'Test block storage failure')
        return emit(stage, *args, **kwargs)
    monkeypatch.setattr(audit, 'emit', fail)
    try:
        with pytest.raises(PlanningError, match='Test block storage failure'):
            planner.run()
    finally:
        audit.close()
    assert not planner.plan.complete
    assert not list((tmp_path/'out').glob('*.snjob'))


def test_gui_colors_copy_and_reslices_same_model_with_shortcut_disabled(qtbot, tmp_path, monkeypatch):
    from sn_slicer.gui import MainWindow
    from PySide6 import QtWidgets
    window = MainWindow(); qtbot.addWidget(window)
    window.machine = default_machine()
    window.settings = Settings(layer_height=.4, walls=1, solid_layers=0, infill=1.,
                               record_state=True, record_replay=False, visual_enabled=True,
                               run_directory=str(tmp_path/'runs'), output_directory=str(tmp_path/'out'))
    window.visual_toggle.setChecked(True)
    monkeypatch.setattr(window, 'save_sidebar_preference', lambda *args: None)
    mesh = trimesh.creation.box([4, 4, 4]); mesh.apply_translation([0, 0, 2])
    window.set_document(Document(mesh, 'cube', 'cube', np.zeros(3)))
    window.show(); window.start_slice()
    qtbot.waitUntil(lambda: window.worker is not None and not window.worker.isRunning(), timeout=60000)
    qtbot.waitUntil(lambda: window.plan is not None, timeout=5000)
    qtbot.waitUntil(lambda: window.events.cursor == len(window.events), timeout=5000)
    assert window.plan.complete and window.plan.stats['shortcut_layers'] > 0
    assert window.viewport.paths.counts()['interpolated'] > 0
    assert any(label.text() == '● Interpolated' for label in window.findChildren(QtWidgets.QLabel))
    assert len(window.events.replay_view.positions) == len(window.plan.instructions)
    assert sum(window.events[i]['stage'] == 'chunk_complete' for i in range(len(window.events))) == 1
    saved = window.last_audit.save_snapshot(tmp_path/'cube.snlog')
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *a, **k: (str(saved), ''))
    original = list(window.plan.instructions)
    window.open_state_log()
    assert window.plan.instructions == original
    assert window.viewport.paths.counts()['interpolated'] > 0
    box = window.sidebar_controls.widgets['fast_slicing']
    assert box.isChecked()
    box.setChecked(False)
    window.slice_button.click()
    qtbot.waitUntil(lambda: not window.worker.isRunning(), timeout=60000)
    qtbot.waitUntil(lambda: window.plan is not None, timeout=5000)
    qtbot.waitUntil(lambda: window.events.cursor == len(window.events), timeout=5000)
    assert window.plan.complete and not window.plan.settings['fast_slicing']
    assert window.viewport.paths.counts()['interpolated'] == 0
    assert not window.plan.stats.get('shortcut_instructions')
    assert {'layer_reuse', 'homogeneity', 'instruction_cycle'}.isdisjoint(
        window.events[i]['stage'] for i in range(len(window.events)))
    window.close()
