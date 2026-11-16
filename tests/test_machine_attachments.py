import numpy as np
import pytest
from PySide6 import QtWidgets as W

from sn_slicer.axes_dialog import AxesDialog
from sn_slicer.config import Axis, Component, Geometry, Transform, default_machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.machine_verification import MachineInspector, verify_machine


def arm_machine(attached=False):
    machine = default_machine()
    machine.axes.append(Axis(name="ArmSlide", component="arm", unit="mm", minimum=0, maximum=40,
                             transforms=[Transform(kind="translate", vector=("q", "0", "0"))]))
    if attached:
        next(c for c in machine.components if c.name == "nozzle").parent = "arm"
    return machine


def test_attachment_inherits_motion_but_retains_child_rotation():
    machine = arm_machine(True)
    machine.axes.append(Axis(name="NozzleSpin", component="nozzle", minimum=-180, maximum=180,
                             transforms=[Transform(kind="rotate", vector=("0", "0", "1"))]))
    kin = Kinematics(machine)
    initial = kin.forward(kin.home)
    q = kin.home.copy(); q[-2] = 23; q[-1] = 90
    moved = kin.forward(q)
    np.testing.assert_allclose(moved.tip-initial.tip, [23, 0, 0], atol=1e-10)
    np.testing.assert_allclose(moved.frames["nozzle"][:3, 3], moved.frames["arm"][:3, 3])
    assert not np.allclose(moved.frames["nozzle"][:3, :3], moved.frames["arm"][:3, :3])
    assert not any(set(i.components) == {"arm", "nozzle"} for i in MachineInspector(machine).inspect_pose(q))


def test_separate_arm_motion_warns_before_it_leaves_the_nozzle_behind():
    report = verify_machine(arm_machine(), sample_budget=300, per_axis_limit=17)
    issue = next(i for i in report.issues if i.code == "POSSIBLE_DETACHMENT" and i.motion == "ArmSlide")
    assert set(issue.components) == {"arm", "nozzle"}
    assert issue.joints["ArmSlide"] > 12
    attached = verify_machine(arm_machine(True), sample_budget=300, per_axis_limit=17)
    assert not any(i.code in ("ATTACHMENT_GAP", "POSSIBLE_DETACHMENT")
                   and set(i.components) == {"arm", "nozzle"} for i in attached.issues)


def test_pairwise_limits_find_collision_missed_by_individual_axis_ranges():
    machine = default_machine()
    for name, origin, maximum, home in (("block1", (-40, 0, 70), 40, 0), ("block2", (0, 0, 70), 20, 20)):
        machine.components.append(Component(name=name, origin=origin, geometry=Geometry(size=(5, 5, 5))))
        machine.axes.append(Axis(name="Move"+name, component=name, unit="mm", minimum=0, maximum=maximum,
                                 home=home, transforms=[Transform(kind="translate", vector=("q", "0", "0"))]))
    report = verify_machine(machine, per_axis_limit=17)
    collisions = [i for i in report.issues if i.code == "COMPONENT_COLLISION" and set(i.components) == {"block1", "block2"}]
    assert collisions
    assert all("+" in i.motion or i.motion == "All axes" for i in collisions)


def test_joint_contact_exemption_does_not_hide_new_articulation_interference():
    machine = default_machine()
    machine.components.extend([
        Component(name="housing", origin=(0, 0, 70), geometry=Geometry(size=(10, 10, 10))),
        Component(name="slider", parent="housing", origin=(12, 0, 0), geometry=Geometry(size=(4, 4, 4)))])
    machine.axes.append(Axis(name="SliderTravel", component="slider", unit="mm", minimum=-10, maximum=0,
                             transforms=[Transform(kind="translate", vector=("q", "0", "0"))]))
    report = verify_machine(machine, per_axis_limit=17)
    assert any(i.code == "JOINT_INTERFERENCE" and set(i.components) == {"housing", "slider"} for i in report.issues)


def test_budget_and_disabled_collisions_are_explicit():
    machine = default_machine()
    machine.components[-1].collision = False
    report = verify_machine(machine, sample_budget=2, per_axis_limit=17)
    assert report.limited and report.checked_poses == 2
    assert {"VERIFICATION_BUDGET", "COLLISION_DISABLED"} <= {i.code for i in report.issues}


def test_large_collision_margin_cannot_mask_attachment_separation():
    machine = arm_machine()
    machine.clearance = 100
    inspector = MachineInspector(machine)
    q = inspector.kin.home.copy(); q[-1] = 40
    assert any(i.code == "POSSIBLE_DETACHMENT" and set(i.components) == {"arm", "nozzle"}
               for i in inspector.inspect_pose(q, "ArmSlide"))


def test_axes_exposes_existing_parent_attachment_and_rechecks_edits(qtbot):
    dialog = AxesDialog(arm_machine())
    qtbot.addWidget(dialog)
    checks = dialog.machine_checks
    checks.timer.stop()
    assert dialog.tabs.tabText(0) == "Component motions"
    assert dialog.tabs.tabText(2) == "Tool output"
    dialog.component_choice.setCurrentText("nozzle")
    checks.parent_choice.setCurrentIndex(checks.parent_choice.findData("arm"))
    assert next(c for c in dialog.build().components if c.name == "nozzle").parent == "arm"
    dialog.component_choice.setCurrentText("arm")
    assert "nozzle" in checks.carried.text()
    parent_options = [checks.parent_choice.itemData(i) for i in range(checks.parent_choice.count())]
    assert "nozzle" not in parent_options  # A descendant cannot become its ancestor.
    before = checks.generation
    dialog.new_motion("translate")
    assert checks.generation > before
    after_add = checks.generation
    dialog.delete_motion()
    assert checks.generation > after_add
    checks.timer.stop()
    checks.start()
    qtbot.waitUntil(lambda: checks.report is not None and checks.worker is None, timeout=15000)
    assert checks.report.checked_poses > 10
    assert checks.details_button.isEnabled()
    # Invalid edits are displayed in place, not as an exception out of Qt.
    row = next(r for r in range(dialog.components.rowCount()) if dialog.components.item(r, 0).text() == "nozzle")
    dialog.components.item(row, 1).setText("missing")
    checks.timer.stop(); checks.save_requested = False; checks.start()
    assert checks.report.issues[0].code == "INVALID_MACHINE"
    assert "missing" in checks.report.text() or "parent" in checks.report.text()
    dialog.close()


@pytest.mark.parametrize("attached", [True, False])
def test_preview_animates_attached_assembly_and_checks_actual_pose(qtbot, attached):
    dialog = AxesDialog(arm_machine(attached)); qtbot.addWidget(dialog)
    dialog.component_choice.setCurrentText("arm")
    dialog.preview_machine()
    preview = dialog.preview_dialog
    preview.phase = 45; preview.advance()
    if attached:
        assert "nozzle" in preview.following.text()
        np.testing.assert_allclose(preview.view.actors["arm"].user_matrix[:3, 3],
                                   preview.view.actors["nozzle"].user_matrix[:3, 3])
    else:
        assert not preview.warning.isVisible()
        assert not preview.verification.issues
        assert not np.allclose(preview.view.actors["arm"].user_matrix[:3, 3],
                               preview.view.actors["nozzle"].user_matrix[:3, 3])
    assert preview.verification.checked_poses == 0
    preview.close(); dialog.close()


def test_warning_save_can_be_cancelled_without_closing_the_editor(qtbot, monkeypatch):
    dialog = AxesDialog(default_machine()); qtbot.addWidget(dialog); dialog.show()
    messages = []
    def cancel(*args):
        messages.append(args)
        return W.QMessageBox.StandardButton.Cancel
    monkeypatch.setattr(W.QMessageBox, "warning", cancel)
    dialog.validate()
    qtbot.waitUntil(lambda: bool(messages) and dialog.machine_checks.worker is None, timeout=15000)
    assert dialog.isVisible()
    assert dialog.result() != W.QDialog.DialogCode.Accepted
    monkeypatch.setattr(W.QMessageBox, "warning", lambda *args: W.QMessageBox.StandardButton.Save)
    dialog.validate()
    qtbot.waitUntil(lambda: dialog.result() == W.QDialog.DialogCode.Accepted, timeout=15000)
    assert dialog.result_machine.axes[-1].name == "C"


def test_closing_axes_stops_its_background_checker(qtbot):
    dialog = AxesDialog(default_machine()); qtbot.addWidget(dialog); dialog.show()
    checks = dialog.machine_checks
    checks.timer.stop(); checks.start()
    assert checks.worker is not None
    dialog.close()
    assert checks.worker is None or not checks.worker.isRunning()
    qtbot.waitUntil(lambda: checks.worker is None, timeout=5000)


def test_edits_do_not_start_verification(qtbot):
    dialog=AxesDialog(default_machine()); qtbot.addWidget(dialog)
    dialog.new_motion('translate'); qtbot.wait(600)
    assert dialog.machine_checks.worker is None
    assert dialog.machine_checks.report is None
    assert not dialog.machine_checks.timer.isActive()
    dialog.close()


def test_multiple_attachments_persist_and_allow_physical_loops(qtbot):
    dialog=AxesDialog(default_machine()); qtbot.addWidget(dialog)
    dialog.component_choice.setCurrentText('nozzle')
    choices=dialog.machine_checks.connections
    for i in range(choices.count()):
        if choices.item(i).text() in ('arm','bed'):
            choices.item(i).setCheckState(__import__('PySide6').QtCore.Qt.CheckState.Checked)
    machine=dialog.build()
    nozzle=next(c for c in machine.components if c.name=='nozzle')
    assert set(nozzle.attachments)=={'arm','bed'}
    next(c for c in machine.components if c.name=='arm').attachments=['nozzle']
    machine=type(machine).model_validate_json(machine.model_dump_json())
    assert next(c for c in machine.components if c.name=='arm').attachments==['nozzle']
    report=verify_machine(machine,per_axis_limit=17)
    assert any(i.code=='ATTACHMENT_GAP' and i.severity=='fatal' for i in report.issues)
    dialog.close()


def test_fatal_save_blocked_unless_override_enabled(qtbot,monkeypatch):
    dialog=AxesDialog(arm_machine()); qtbot.addWidget(dialog)
    critical=[]
    monkeypatch.setattr(W.QMessageBox,'critical',lambda *args:critical.append(args))
    monkeypatch.setattr(W.QMessageBox,'warning',lambda *args:W.QMessageBox.StandardButton.Save)
    assert not dialog.machine_checks.allow_fatal.isChecked()
    dialog.validate()
    qtbot.waitUntil(lambda: bool(critical) and dialog.machine_checks.worker is None,timeout=20000)
    assert dialog.result()!=W.QDialog.DialogCode.Accepted
    dialog.machine_checks.allow_fatal.setChecked(True); dialog.validate()
    qtbot.waitUntil(lambda: dialog.result()==W.QDialog.DialogCode.Accepted,timeout=20000)


def test_zero_rotation_axis_has_specific_error():
    from sn_slicer.audit import PlanningError
    machine=default_machine(); machine.axes[3].transforms[0].vector=('0','0','0')
    with pytest.raises(PlanningError,match='rotation around nothing is not permitted') as error:
        Kinematics(machine)
    assert error.value.code=='ROTATION_AXIS_ZERO'


def test_display_hides_provenance_without_changing_original():
    from sn_slicer.ui_data import display_data
    original={'source':'main.ipynb cell 7','message':'original notebook objective','stage':'notebook_field'}
    rendered=display_data(original)
    assert 'main.ipynb' not in str(rendered) and 'notebook' not in str(rendered)
    assert original['source']=='main.ipynb cell 7'


def test_rotation_cannot_detach_nozzle_contact_surface():
    machine=arm_machine(True)
    machine.axes.append(Axis(name="BadPivot",component="nozzle",minimum=-90,maximum=90,
                            transforms=[Transform(vector=("1","0","0"))]))
    inspector=MachineInspector(machine); q=inspector.kin.home.copy(); q[-1]=90
    assert any(i.code=="ATTACHMENT_GAP" and i.severity=="fatal"
               and set(i.components)=={"arm","nozzle"} for i in inspector.inspect_pose(q))


def test_issue_classification_and_override_default():
    from sn_slicer.config import Settings
    from sn_slicer.machine_verification import MachineIssue
    assert not Settings().allow_fatal_configurations
    for code in ("ATTACHMENT_GAP","POSSIBLE_DETACHMENT","TRANSFORM_DOMAIN","MOTION_DOMAIN","ROTATION_AXIS_ZERO","NONFINITE_POSE","INVALID_MACHINE"):
        assert MachineIssue(code,"test").severity=="fatal"
    for code in ("COMPONENT_COLLISION","JOINT_INTERFERENCE","ARTICULATION_CLEARANCE","COLLISION_DISABLED","VERIFICATION_BUDGET"):
        assert MachineIssue(code,"test").severity=="warning"


def test_unanimatable_override_preserves_displayed_machine(qtbot):
    from sn_slicer.gui import Viewport
    from sn_slicer.audit import PlanningError
    view=Viewport(); qtbot.addWidget(view); original=default_machine(); view.set_machine(original)
    actors=dict(view.actors); broken=original.model_copy(deep=True)
    broken.axes[3].transforms[0].vector=("0","0","0")
    with pytest.raises(PlanningError,match="rotation around nothing"):
        view.set_machine(broken)
    assert view.machine is original and view.actors==actors
    view.plotter.close(); view.close()
