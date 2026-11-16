"""Testing-only chunk selection; no production jobs originate in this dialog."""
from PySide6 import QtCore, QtWidgets as W

from .windowing import ResponsiveDialog
from .dialogs import vector
from .windowing import show_error


class ChunkTestDialog(ResponsiveDialog):
    selection_changed = QtCore.Signal(object)
    test_requested = QtCore.Signal(object)
    preferred_size = (760, 520)

    def __init__(self, chunks, report, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Independent chunk tests")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = W.QVBoxLayout(self)
        note = W.QLabel("Select eligible chunks to highlight them in the build view. Testing assumes their prerequisite solids already exist and checks them as collision obstacles. The resulting preview can be saved as a replay or full-state log; it cannot be exported as a printer job.")
        note.setWordWrap(True); layout.addWidget(note)
        self.table = W.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Chunk", "Volume mm³", "Prerequisites", "Eligibility"])
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumSize(0, 80)
        self.records = {r["id"]: r for r in report["chunks"]}
        for chunk in chunks:
            r = self.records[chunk.id]; row = self.table.rowCount(); self.table.insertRow(row)
            values = [chunk.id, f"{chunk.mesh.volume:.3f}", ", ".join(r["prerequisites"]) or "Physical bed", "Eligible" if r["eligible"] else "; ".join(r["reasons"])]
            for column, value in enumerate(values):
                item = W.QTableWidgetItem(value); item.setToolTip(value)
                self.table.setItem(row, column, item)
        layout.addWidget(self.table, 1)
        self.status = W.QLabel("Select one or more rows. Ctrl-click to select multiple chunks."); self.status.setWordWrap(True); layout.addWidget(self.status)
        self.buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(W.QDialogButtonBox.StandardButton.Ok).setText("Test selected chunks")
        self.buttons.button(W.QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.buttons.accepted.connect(self.request_test); self.buttons.rejected.connect(self.close)
        self.table.itemSelectionChanged.connect(self.selected)
        layout.addWidget(self.buttons)

    def ids(self):
        return [self.table.item(index.row(), 0).text() for index in self.table.selectionModel().selectedRows()]

    def selected(self):
        ids = self.ids(); valid = bool(ids) and all(self.records[i]["eligible"] for i in ids)
        self.buttons.button(W.QDialogButtonBox.StandardButton.Ok).setEnabled(valid)
        self.selection_changed.emit(ids)
        self.status.setText(f"{len(ids)} chunk(s) selected. " + ("Ready for isolated testing." if valid else "Every selected chunk must pass the independence checks."))

    def request_test(self):
        ids = self.ids()
        if ids and all(self.records[i]["eligible"] for i in ids):
            self.test_requested.emit(ids); self.close()


class PlaneTestDialog(ResponsiveDialog):
    preferred_size = (560, 360)

    def __init__(self, mesh, parent=None):
        super().__init__(parent); self.setWindowTitle("Custom region test")
        layout = W.QVBoxLayout(self)
        note = W.QLabel("Choose a dividing plane in the centered model's millimetre coordinates. The normal points toward the region to test. The other half is treated as an already completed substrate. This test cannot produce a printer job.")
        note.setWordWrap(True); layout.addWidget(note)
        form = W.QFormLayout(); form.setRowWrapPolicy(W.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.point = W.QLineEdit(", ".join(f"{v:.6g}" for v in mesh.bounds.mean(axis=0)))
        self.normal = W.QLineEdit("0, 0, 1")
        form.addRow("Point on plane (x, y, z)", self.point); form.addRow("Normal (x, y, z)", self.normal); layout.addLayout(form)
        example = W.QLabel("For the upper region above z = 20: point 0,0,20 and normal 0,0,1. For the side beyond y = 5: point 0,5,0 and normal 0,1,0.")
        example.setWordWrap(True); layout.addWidget(example); layout.addStretch()
        self.buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(W.QDialogButtonBox.StandardButton.Ok).setText("Analyze this region")
        self.buttons.accepted.connect(self.validate); self.buttons.rejected.connect(self.reject); layout.addWidget(self.buttons)

    def validate(self):
        try:
            import numpy as np
            point, normal = vector(self.point.text()), vector(self.normal.text())
            if not np.isfinite([point,normal]).all() or np.linalg.norm(normal) < 1e-10:
                raise ValueError("Use finite coordinates and a nonzero normal")
            self.plane = (point, normal); self.accept()
        except Exception as exc: show_error(self, "Invalid plane", str(exc))
