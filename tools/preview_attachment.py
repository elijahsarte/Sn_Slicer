"""Capture the editor's arm/nozzle counterexample and its attachment correction."""
from pathlib import Path
import json
import sys

import numpy as np
from PySide6 import QtCore, QtWidgets as W

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sn_slicer.axes_dialog import AxesDialog
from sn_slicer.config import Axis, Transform, default_machine
from sn_slicer.math3d import transform_points

application = W.QApplication([])
output = Path("artifacts/interface/attachments")
output.mkdir(parents=True, exist_ok=True)
machine = default_machine()
machine.axes.append(Axis(name="ArmSlide", component="arm", unit="mm", minimum=0, maximum=40,
                         transforms=[Transform(kind="translate", vector=("q", "0", "0"))]))
editor = AxesDialog(machine)
editor.show()
editor.component_choice.setCurrentText("arm")
records = []


def capture(attached):
    if attached:
        editor.component_choice.setCurrentText("nozzle")
        box = editor.machine_checks.parent_choice
        box.setCurrentIndex(box.findData("arm"))
        editor.component_choice.setCurrentText("arm")
    editor.preview_machine()
    preview = editor.preview_dialog
    preview.timer.stop(); preview.phase = 45; preview.advance()
    corners = []
    pose = preview.inspector.kin.forward(preview.view.current_q)
    for name in ("arm", "nozzle"):
        low, high = preview.inspector.bounds[name]
        local = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        corners.extend(transform_points(pose.frames[name], local))
    corners = np.asarray(corners)
    bounds = np.column_stack((corners.min(axis=0)-3, corners.max(axis=0)+3)).ravel()
    preview.view.plotter.reset_camera(bounds=bounds)
    preview.view.plotter.render()
    def save():
        name = "attached" if attached else "unattached"
        preview.grab().save(str(output/(name+".png")))
        records.append({"attached": attached, "arm_frame": pose.frames["arm"].tolist(),
                        "nozzle_frame": pose.frames["nozzle"].tolist(),
                        "verification": preview.verification.to_dict()})
        preview.close()
        if attached:
            (output/"comparison.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
            editor.finished.connect(lambda *_: application.quit())
            editor.close()
        else:
            QtCore.QTimer.singleShot(200, lambda: capture(True))
    QtCore.QTimer.singleShot(500, save)


QtCore.QTimer.singleShot(200, lambda: capture(False))
application.exec()
