import numpy as np

from sn_slicer.config import Settings, default_machine
from sn_slicer.dialogs import MachineDialog, SettingsDialog
from sn_slicer.geometry import Document
from sn_slicer.examples import demo_mesh
from sn_slicer.gui import MainWindow
import trimesh
from PySide6 import QtCore, QtWidgets
from sn_slicer.windowing import fit_window
from sn_slicer.ui_data import EventSpool, EventTableModel, diagnostic_preview
from sn_slicer.chunk_testing import ChunkTestDialog
from sn_slicer.chunks import decompose
from sn_slicer.preparation import certify_chunks
from sn_slicer.audit import Audit


def test_parallel_preparation_reports_workers_without_fake_printing(qtbot):
    from sn_slicer.gui import Viewport
    viewport = Viewport()
    qtbot.addWidget(viewport)
    viewport.set_machine(default_machine())
    viewport.ingest({'visual': {'parallel_preparation':
                               {'slot': 0, 'chunk': 'base', 'action': 'start'}}})
    viewport.ingest({'visual': {'parallel_preparation':
                               {'slot': 1, 'chunk': 'branch', 'action': 'start'}}})
    viewport.ingest({'visual': {'parallel_preparation':
                               {'slot': 1, 'chunk': 'branch', 'action': 'stage', 'stage': 'tetrahedralize'}}})
    viewport.redraw()
    tracks = viewport.parallel_preview.tracks
    assert set(tracks) == {0, 1}
    assert 'nozzle' not in tracks[0] and 'trail' not in tracks[0]
    assert tracks[1]['status'] == 'tetrahedralize'
    assert viewport.actors[viewport.machine.tool].visibility
    viewport.ingest({'visual': {'parallel_preparation':
                               {'slot': 0, 'chunk': 'base', 'action': 'done'}}})
    viewport.redraw()
    assert tracks[0]['state'] == 'ready'
    viewport.clear_paths()
    assert not tracks
    viewport.plotter.close()


def test_machine_builder_roundtrip_and_settings(qtbot):
    machine = default_machine()
    dialog = MachineDialog(machine)
    qtbot.addWidget(dialog)
    assert dialog.build().model_dump() == machine.model_dump()
    dialog.axes.setCurrentCell(3, 0)
    dialog.transforms.item(0, 1).setText("1")
    dialog.transforms.item(0, 2).setText("1")
    built = dialog.build()
    assert built.axes[3].transforms[0].vector == ("1", "1", "0")
    settings = SettingsDialog(Settings()); qtbot.addWidget(settings)
    settings.widgets["layer_height"].setValue(.25)
    settings.validate()
    assert settings.result_settings.layer_height == .25


def test_viewport_model_environment_and_instruction(qtbot, tmp_path):
    window = MainWindow(); qtbot.addWidget(window); window.show()
    mesh = demo_mesh("mushroom")
    window.set_document(Document(mesh, "test mushroom", "test", np.zeros(3)))
    qtbot.wait(150)
    assert window.slice_button.isEnabled()
    window.environment_toggle.setChecked(False)
    assert not any(a.visibility for a in window.viewport.actors.values())
    window.environment_toggle.setChecked(True)
    window.grab().save(str(tmp_path/"window.png"))
    window.close()


def test_worker_slices_while_camera_remains_interactive(qtbot, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    window = MainWindow(); qtbot.addWidget(window); window.show()
    mesh = trimesh.creation.box([2,2,.5]); mesh.apply_translation([0,0,.25])
    window.settings = Settings(layer_height=.5, walls=1, infill=0, solid_layers=0, ik_seeds=3, segment_length=2)
    window.set_document(Document(mesh, "thread-test", "test", np.zeros(3)))
    window.start_slice()
    window.viewport.plotter.camera.azimuth += 12
    qtbot.waitUntil(lambda: window.worker is not None and not window.worker.isRunning(), timeout=60000)
    qtbot.waitUntil(lambda: window.plan is not None, timeout=5000)
    assert window.plan.complete and window.export_button.isEnabled()
    qtbot.waitUntil(lambda: any(window.viewport.lines.values()), timeout=5000)
    assert window.stage_label.text() == "Complete · sliced program saved"
    assert (window.last_audit.directory/"session.snreplay").is_file()
    snapshot = window.last_audit.save_snapshot(tmp_path/"self-contained.snlog", window.interface_state())
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(snapshot), ""))
    window.open_state_log()
    assert window.plan.complete and window.export_button.isEnabled()
    qtbot.waitUntil(lambda: window._seeking is None, timeout=15000)
    assert window.viewport.paths.retained > 0
    window.close()
    assert window.log_model.rowCount() == 0
    qtbot.wait(30)


def test_failed_log_shows_support_proposal_and_rotating_dimensions(qtbot, tmp_path, monkeypatch):
    from sn_slicer.audit import Audit
    from sn_slicer.math3d import transform_points
    from sn_slicer.planner import Planner
    from sn_slicer.support import support_proposal
    settings = Settings(record_replay=False, run_directory=str(tmp_path))
    mesh = demo_mesh('mushroom')
    audit = Audit(settings)
    try:
        Planner(Document(mesh, 'overhang', 'overhang', np.zeros(3)), default_machine(), settings, audit)
        support_proposal(mesh, settings, audit)
    finally:
        audit.close()
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *a, **k: (str(audit.state_path), ''))
    window = MainWindow(); qtbot.addWidget(window); window.show()
    window.open_state_log()
    qtbot.waitUntil(lambda: window._seeking is None, timeout=15000)
    assert 'proposed-supports' in window.viewport.part_actors
    assert not window.export_button.isEnabled()
    q = window.viewport.kinematics.home.copy(); q[-2] = 25
    window.viewport.update_joints(q)
    guides = window.viewport.guides
    matrix = window.viewport.kinematics.forward(q).frames[window.machine.bed]
    expected = transform_points(matrix, np.array(guides.positions))
    for (_, points), position in zip(guides.labels, expected):
        np.testing.assert_allclose(points.points[0], position)
    window.actions['Object dimensions'].setChecked(False)
    assert not guides.outline.visibility
    window.close()


def test_dialogs_keep_buttons_visible_on_small_screen(qtbot):
    for dialog in (SettingsDialog(Settings()), MachineDialog(default_machine())):
        qtbot.addWidget(dialog); dialog.show()
        fit_window(dialog, (1000,800), QtCore.QRect(0,0,800,560))
        qtbot.wait(30)
        assert dialog.width() <= 776 and dialog.height() <= 516
        box = dialog.findChild(QtWidgets.QDialogButtonBox)
        for button in box.buttons():
            assert button.isVisible()
            position = button.mapTo(dialog, button.rect().bottomRight())
            assert dialog.rect().contains(position)
        dialog.resize(520,360); qtbot.wait(30)
        assert dialog.rect().contains(box.mapTo(dialog, box.rect().bottomRight()))
        dialog.close()


def test_menu_layout_resizes_to_small_screen(qtbot):
    window = MainWindow(); qtbot.addWidget(window); window.show()
    window.resize(800,540); qtbot.wait(100)
    assert window.width() <= 800 and window.height() <= 540
    assert window.setup_dock.isHidden()
    assert window._compact_dock
    assert any(a.text() == "&File" for a in window.menuBar().actions())
    assert window.actions["Save full-state log…"].shortcut().toString() == "Ctrl+Shift+S"
    window.close()


def test_native_menus_survive_recycled_offscreen_surfaces(qtbot):
    from PySide6 import QtGui
    import gc

    for _ in range(4):
        surface=QtGui.QOffscreenSurface();surface.create();surface.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None,QtCore.QEvent.Type.DeferredDelete)
        window=MainWindow();qtbot.addWidget(window);window.show()
        def check(parent):
            for action in parent.actions():
                menu=action.menu()
                if menu is not None:
                    assert isinstance(menu,QtWidgets.QMenu)
                    assert menu.actions()
                    check(menu)
        check(window.menuBar())
        assert window.actions['Save full-state log…'].shortcut().toString()=='Ctrl+Shift+S'
        window.close();window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None,QtCore.QEvent.Type.DeferredDelete)
        del window;gc.collect()


def test_virtual_log_unloads_payloads_while_retaining_disk_history(qtbot):
    spool = EventSpool(); model = EventTableModel(spool)
    for i in range(5000):
        event = {"schema":1, "sequence":i, "elapsed":i*.01, "stage":"instruction", "level":"INFO", "message":str(i), "context":{}}
        position = spool.put(event); model.append_position(position)
    assert model.rowCount() == 5000
    for row in range(0,5000,17):
        assert model.data(model.index(row,1)) == str(row)
    assert len(spool.cache) <= 24
    assert spool[0]["message"] == "0"
    spool.close(); assert spool.file.closed


def test_chunk_selector_and_path_visibility(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("SN_SLICER_CONFIG_DIR", str(tmp_path/"config"))
    settings = Settings(record_state=False, record_replay=False, visual_enabled=False)
    audit = Audit(settings, tmp_path)
    try:
        mesh = demo_mesh("mushroom")
        chunks = decompose(mesh, settings, audit)
        report = certify_chunks(chunks, mesh, settings, audit)
        dialog = ChunkTestDialog(chunks, report); qtbot.addWidget(dialog); dialog.show()
        fit_window(dialog, (760,520), QtCore.QRect(0,0,800,560))
        dialog.table.selectRow(1)
        assert dialog.ids() == [chunks[1].id]
        assert dialog.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).isEnabled()
        assert dialog.rect().contains(dialog.buttons.mapTo(dialog, dialog.buttons.rect().bottomRight()))
        window = MainWindow(); qtbot.addWidget(window)
        window.set_document(Document(mesh, "chunk-test", "test", np.zeros(3)))
        assert window.chunk_test_action.isEnabled()
        window.viewport.paths.append("conventional", [0,0,0], [1,0,0], "infill")
        window.viewport.paths.append("rotary", [0,0,0], [0,1,0], "wall")
        window.viewport.dirty = True; window.viewport.redraw()
        window.set_path_visibility("infill", False)
        assert [b["actor"].visibility for b in window.viewport.paths.batches] == [False, True]
        window.close(); dialog.close()
    finally:
        audit.close()


def test_large_math_inspector_is_bounded_before_formatting():
    original={"math":{"matrix":np.zeros((100000,3)),"points":[[1.,2.,3.]]*100000}}
    preview=diagnostic_preview(original)
    assert preview["math"]["matrix"]["shape"]==[100000,3]
    assert len(preview["math"]["matrix"]["first_values"])==64
    assert preview["math"]["points"]["length"]==100000
    assert original["math"]["matrix"].shape==(100000,3)
