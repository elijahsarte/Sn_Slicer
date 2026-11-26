"""Render the actual native application for visual QA; no mock UI."""
import json
import sys
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sn_slicer.geometry import Document, load_document
from sn_slicer.examples import demo_mesh
from sn_slicer.gui import MainWindow
from sn_slicer.config import Settings, Machine
from sn_slicer.dialogs import SettingsDialog
from sn_slicer.windowing import fit_window


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = MainWindow(); window.resize(1200, 680)
    mesh = demo_mesh("mushroom")
    window.set_document(Document(mesh, "Overhanging blocks.stl", "preview", np.zeros(3)))
    plan_path = Path("runs/mushroom.ffjob")
    journal = Path("runs/20261030T222734-505591b3/events.jsonl")
    benchy = Path(__file__).resolve().parents[2]/"examples"/"benchy upsidedown tilted.stl"
    if "--benchy" in sys.argv and journal.exists() and benchy.exists():
        with journal.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["stage"] == "machine":
                    window.machine = Machine.model_validate(event["data"]["machine"])
                    break
        document = load_document(benchy); mesh = document.mesh
        window.set_document(document)
        with journal.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["stage"] == "instruction":
                    if event["data"]["index"] >= 1216: break
                    window.show_event(event)
        window.update_labels()
        window.stage_label.setText("Benchy diagnostic: saved state before stalled segment")
        window.events.cursor = len(window.events)
    elif plan_path.exists():
        plan = json.loads(plan_path.read_text())
        window.settings = Settings.model_validate(plan["settings"]); window.update_labels()
        limit = int(len(plan["instructions"])*.78)
        for index, instruction in enumerate(plan["instructions"][:limit]):
            event = {"schema": 1, "sequence": index, "elapsed": index*.05, "stage": "instruction", "level": "INFO", "message": f"{instruction['kind']} · {instruction['mode']}", "context": {"chunk": instruction["chunk"], "layer": instruction["layer"]}, "data": {"index": index}, "visual": {"instruction": instruction}}
            window.show_event(event)
        window.stage_label.setText("Side chunk · bed reoriented 90°")
    window.show()
    def save():
        window.viewport.fit_model(mesh)
        window.viewport.redraw()
        output = Path("artifacts"); output.mkdir(exist_ok=True)
        window.grab().save(str(output/"sn-slicer-desktop.png"))
        dialog = SettingsDialog(window.settings, window); dialog.show()
        fit_window(dialog, (800, 700), QtCore.QRect(0,0,800,560))
        def save_settings():
            dialog.grab().save(str(output/"settings-800x560.png"))
            dialog.close(); window.close(); app.quit()
        QtCore.QTimer.singleShot(250, save_settings)
    QtCore.QTimer.singleShot(1800, save)
    app.exec()


if __name__ == "__main__":
    main()
