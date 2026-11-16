import numpy as np
from PySide6 import QtCore, QtWidgets as W
from sn_slicer.axes_dialog import AxesDialog
from sn_slicer.config import default_machine
from sn_slicer.gui import MainWindow


def test_indexed_seek_reuses_geometry_and_visibility_is_independent(qtbot, monkeypatch, tmp_path):
    from sn_slicer.ui_data import EventSpool

    monkeypatch.setenv("SN_SLICER_CONFIG_DIR", str(tmp_path))

    class CountedSpool(EventSpool):
        reads = 0

        def __getitem__(self, index):
            self.reads += 1
            return super().__getitem__(index)

    window = MainWindow()
    qtbot.addWidget(window)
    store = CountedSpool()
    for index in range(2400):
        joints = [index/100, 0, 120, 0, 0, 0]
        command = {"point": [index/100, 0, 1], "joints": joints, "kind": "extrude", "mode": "rotary", "role": "wall"}
        store.put({"elapsed": index, "level": "INFO", "stage": "instruction", "message": "Move",
                   "visual": {"instruction": command}})
    window.reset_history(store)
    window.viewport.paths.limit = 4096
    store.cursor = len(store)
    window.timeline.setRange(0, len(store)-1)
    window.timeline.setValue(2300)
    window.seek_replay()
    assert window.viewport.lines["rotary"] == 2300
    first = window.viewport.paths.batches[0]["actor"]
    assert window.viewport.current_q[0] == 23
    window.timeline.setValue(2140)
    window.seek_replay()
    assert window.viewport.lines["rotary"] == 2140
    assert window.viewport.paths.batches[0]["actor"] is first
    assert window.viewport.current_q[0] == 21.4
    assert store.reads < 10
    window.speed.setCurrentText("-4×")
    window.toggle_play()
    window.tick()
    assert window.viewport.lines["rotary"] == 2139
    assert window.viewport.paths.batches[0]["actor"] is first
    window.toggle_play()
    tree = window.visibility_tree
    rotary = next(tree.topLevelItem(0).child(i) for i in range(tree.topLevelItem(0).childCount())
                  if tree.topLevelItem(0).child(i).text(0) == "Rotary motion")
    window.visibility_eye_clicked(rotary, 1)
    assert not first.visibility
    assert window.viewport.actors[window.machine.tool].visibility


def test_axes_save_and_next_launch_restore_profile(qtbot, monkeypatch, tmp_path):
    from sn_slicer import gui
    from sn_slicer.config import Axis
    from sn_slicer.machine_profile import load_active_machine

    monkeypatch.setenv("SN_SLICER_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr("sn_slicer.crash.install_crash_handler", lambda: None)
    window = MainWindow()
    qtbot.addWidget(window)
    machine = window.machine.model_copy(deep=True)
    machine.axes.append(Axis(name="added_arm_pitch", component="arm"))

    class EditedAxes(W.QDialog):
        preview = QtCore.Signal(object)
        result_machine = machine
        result_code = W.QDialog.DialogCode.Accepted

        def __init__(self, current, parent):
            super().__init__(parent)

        def exec(self):
            return self.result_code

    monkeypatch.setattr(gui, "AxesDialog", EditedAxes)
    window.edit_machine()
    assert load_active_machine() == machine
    EditedAxes.result_machine = default_machine()
    EditedAxes.result_code = W.QDialog.DialogCode.Rejected
    window.edit_machine()
    assert load_active_machine() == machine
    window.close()

    def create():
        relaunched = MainWindow()
        qtbot.addWidget(relaunched)
        return relaunched

    monkeypatch.setattr(gui, "MainWindow", create)

    def check_window(_app):
        relaunched = next(w for w in W.QApplication.topLevelWidgets()
                          if isinstance(w, MainWindow) and w.isVisible())
        assert relaunched.machine == machine
        relaunched.close()
        return 0

    monkeypatch.setattr(W.QApplication, "exec", check_window)
    assert gui.launch() == 0

def test_sidebar_and_dynamic_choices(qtbot, monkeypatch, tmp_path):
    monkeypatch.setenv("SN_SLICER_CONFIG_DIR", str(tmp_path))
    window=MainWindow(); qtbot.addWidget(window)
    assert not window.styleSheet()
    assert window.sidebar_controls.widgets["travel_speed"].value()==window.settings.travel_speed
    assert not any('Compact an existing' in a.text() for a in window.actions.values())
    window.sidebar_controls.widgets['layer_height'].setValue(.22)
    assert window.settings.layer_height==.22
    fast = window.sidebar_controls.widgets["fast_slicing"]
    assert fast.isChecked()
    fast.setChecked(False)
    wall = window.visibility_tree.topLevelItem(0).child(0)
    window.visibility_eye_clicked(wall, 1)
    reopened = MainWindow(); qtbot.addWidget(reopened)
    assert reopened.settings.layer_height == .22
    assert not reopened.sidebar_controls.widgets["fast_slicing"].isChecked()
    assert not reopened.viewport.paths.visibility["wall"]
    reopened.close()
    window.set_busy(True); assert not window.sidebar_controls.isEnabled(); window.set_busy(False)
    dialog=AxesDialog(default_machine()); qtbot.addWidget(dialog)
    dialog.new_component()
    editor=dialog.components.itemDelegateForColumn(1).createEditor(dialog,None,dialog.components.model().index(0,1))
    assert editor.findText('component_7')>=0
    assert isinstance(dialog.control_fields[3],W.QComboBox)
    window.close(); dialog.close()

def test_bed_axes_zoom_and_virtual_carriage_preview(qtbot):
    window=MainWindow(); qtbot.addWidget(window); window.show(); qtbot.wait(100)
    guides=window.viewport.guides; first=guides.axis_key[0]
    window.viewport.plotter.camera.parallel_scale*=.1
    assert guides.axis_key[0]<first
    assert guides.bed_bounds[1,0]==110
    dialog=AxesDialog(default_machine()); qtbot.addWidget(dialog); dialog.component_choice.setCurrentText('carriage_x')
    dialog.preview_machine(); preview=dialog.preview_dialog
    before=preview.marker.user_matrix.copy(); preview.phase=60; preview.advance()
    assert not np.allclose(before,preview.marker.user_matrix)
    assert 'X =' in preview.label.text()
    preview.close(); dialog.close(); window.close()


def test_settings_have_no_posture_cap_controls(qtbot):
    from sn_slicer.dialogs import SettingsDialog
    from sn_slicer.config import Settings
    dialog=SettingsDialog(Settings(quality_fallback=False,normal_degradation_limit_deg=3.))
    qtbot.addWidget(dialog)
    for obsolete in ('quality_fallback','normal_degradation_limit_deg','override_quality_limit','override_normal_deviation_deg'):
        assert obsolete not in dialog.widgets
    assert 'orientation_tolerance' in dialog.widgets
