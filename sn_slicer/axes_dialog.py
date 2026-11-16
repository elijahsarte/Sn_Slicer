"""Component-first motion editor over the existing machine model."""
from PySide6 import QtCore, QtWidgets as W

from .config import Axis, Transform
from .dialogs import MachineDialog, item, vector
from .kinematics import Kinematics
from .windowing import scroll_page, show_error


class AxesDialog(MachineDialog):
    preferred_size = (960, 720)

    def __init__(self, machine, parent=None):
        super().__init__(machine, parent)
        self.setWindowTitle("Axes")
        self.finished.connect(self.close_preview)
        self.extra_attachments = {c.name: list(c.attachments) for c in machine.components}
        self.active_row = -1
        self.motion_loading = False
        # Keep the legacy tables as the validated backing model and JSON
        # adapter, but remove the nested axis/transform editor from the UI.
        self.chain_page = self.tabs.widget(1)
        self.tabs.removeTab(1); self.chain_page.hide()
        self.tabs.setTabText(0, "Component geometry")
        self.tabs.setTabText(self.tabs.count()-1, "Advanced JSON")
        title = self.layout().itemAt(0).widget()
        title.hide()
        title.setText("Choose a component, then define how it can move. Each row below is one rotation or translation. q is the value commanded for that motion.")
        page = W.QWidget(); layout = W.QVBoxLayout(page)
        row = W.QHBoxLayout()
        row.addWidget(W.QLabel("Component"))
        self.component_choice = W.QComboBox(); self.component_choice.setMinimumWidth(150); row.addWidget(self.component_choice, 1)
        add = W.QPushButton("+ Component"); add.clicked.connect(self.new_component); row.addWidget(add)
        geometry = W.QPushButton("Edit geometry"); geometry.clicked.connect(lambda: self.tabs.setCurrentIndex(1)); row.addWidget(geometry)
        preview = W.QPushButton("Preview component"); preview.clicked.connect(self.preview_component); row.addWidget(preview)
        layout.addLayout(row)
        self.motion_note = W.QLabel(); self.motion_note.hide()
        self.motions = W.QTableWidget(0, 8)
        self.motions.setHorizontalHeaderLabels(["Motion", "X", "Y", "Z", "Pivot x,y,z (local mm)", "Angle", "Control", "Preview"])
        self.motions.horizontalHeaderItem(4).setToolTip("Rotation pivot in the current local frame, after the component origin and preceding operations. Geometry offset places the drawn solid; it does not set this pivot.")
        self.motions.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.motions.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        self.motions.setMinimumHeight(100)
        self.motions.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.motions.itemChanged.connect(self.motion_edited)
        self.motions.currentCellChanged.connect(self.motion_selected)
        layout.addWidget(self.motions, 1)
        buttons = W.QHBoxLayout()
        for label, callback in [("+ Rotation", lambda: self.new_motion("rotate")), ("+ Translation", lambda: self.new_motion("translate")), ("Preview motion", self.preview_machine), ("Remove motion", self.delete_motion)]:
            b = W.QPushButton(label); b.clicked.connect(callback); buttons.addWidget(b)
        layout.addLayout(buttons)
        limits = W.QGroupBox("Selected motion: limits and timing")
        form = W.QFormLayout(limits); form.setRowWrapPolicy(W.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.control_fields = {}
        for column, label in [(0,"Control name"), (2,"Printer output letter"), (3,"Unit (deg or mm)"), (4,"Minimum q"), (5,"Maximum q"), (6,"Home q"), (7,"Speed per second (optional)"), (8,"Acceleration (optional)"), (9,"Setup time, seconds")]:
            edit = W.QLineEdit(); self.control_fields[column] = edit
            edit.editingFinished.connect(lambda c=column: self.control_edited(c))
            form.addRow(label, edit)
        layout.addWidget(limits)
        note = W.QLabel("Rotation: X/Y/Z gives the direction of the rotation line; About point places that line; Angle is usually q. For rotation about y = x, use (1, 1, 0). Translation: X/Y/Z are displacements, such as (q, 0, 0). Limits and home apply to q. Motions run in displayed order.")
        note.hide()
        coupled = W.QPushButton("Couple another motion to the selected control…")
        coupled.setToolTip("Advanced: for a screw or linkage, several rows can share the same q. Independent motions should use the + Rotation / + Translation buttons.")
        coupled.clicked.connect(self.couple_motion); layout.addWidget(coupled)
        order = W.QHBoxLayout()
        for text, delta in [("Move motion up", -1), ("Move motion down", 1)]:
            button = W.QPushButton(text); button.clicked.connect(lambda checked=False, d=delta: self.reorder_motion(d)); order.addWidget(button)
        layout.addLayout(order)
        self.tabs.insertTab(0, scroll_page(page), "Component motions")
        self.tabs.setCurrentIndex(0)
        self.component_choice.currentTextChanged.connect(self.refresh_motions)
        self.components.itemChanged.connect(self.component_edited)
        self.refresh_components(machine.bed)
        from .editor_controls import install_choices
        install_choices(self)
        from .machine_editor_checks import MachineEditorChecks
        self.machine_checks = MachineEditorChecks(self, layout)

    def populate(self, machine):
        self.extra_attachments = {c.name: list(c.attachments) for c in machine.components}
        super().populate(machine)
        if hasattr(self, "component_choice"):
            self.active_row = -1; self.refresh_components(machine.bed)

    def refresh_components(self, select=None):
        previous = select or self.component_choice.currentText()
        self.component_choice.blockSignals(True); self.component_choice.clear()
        self.component_choice.addItems([self.components.item(r, 0).text() for r in range(self.components.rowCount())])
        index = self.component_choice.findText(previous)
        self.component_choice.setCurrentIndex(max(0, index)); self.component_choice.blockSignals(False)
        self.refresh_motions()

    def new_component(self):
        self.add_component()
        self.refresh_components(self.components.item(self.components.rowCount()-1, 0).text())
        self.components.setCurrentCell(self.components.rowCount()-1, 0)
        self.tabs.setCurrentIndex(1)

    def add_component(self):
        self.loading = True
        super().add_component()
        self.loading = False
        if hasattr(self, "component_choice"):
            self.refresh_components(self.components.item(self.components.rowCount()-1, 0).text())

    def component_edited(self, cell):
        if cell.column() == 0 and not self.loading:
            # Renaming a component keeps its motions and physical attachments.
            index = cell.row()
            if index < self.component_choice.count():
                old = self.component_choice.itemText(index); new = cell.text().strip()
                self.extra_attachments[new] = self.extra_attachments.pop(old, [])
                for key, values in self.extra_attachments.items(): self.extra_attachments[key] = [new if v==old else v for v in values]
                for r in range(self.axes.rowCount()):
                    if self.axes.item(r, 1).text() == old: self.axes.item(r, 1).setText(new)
                for r in range(self.components.rowCount()):
                    if self.components.item(r, 1).text() == old: self.components.item(r, 1).setText(new)
                for key in ("bed", "tool"):
                    if self.tool_widgets[key].text() == old: self.tool_widgets[key].setText(new)
            self.refresh_components(cell.text())

    def remove_component(self):
        row = self.components.currentRow()
        if row < 0: return
        name = self.components.item(row, 0).text()
        self.loading = True; self.active_row = -1
        self.extra_attachments.pop(name, None)
        for component, links in self.extra_attachments.items():
            self.extra_attachments[component] = [link for link in links if link != name]
        for r in reversed(range(self.axes.rowCount())):
            if self.axes.item(r, 1).text() == name:
                self.axes.removeRow(r); self.chains.pop(r)
        self.components.removeRow(row); self.loading = False
        if hasattr(self, "component_choice"): self.refresh_components()

    def refresh_motions(self, *_):
        self.motion_loading = True; self.motions.setRowCount(0)
        name = self.component_choice.currentText()
        self.motion_note.setText(f"{name}: define its independent rotations and translations below. Shared control names indicate coupled motions.")
        for axis in range(self.axes.rowCount()):
            if self.axes.item(axis, 1).text() != name: continue
            for operation, data in enumerate(self.chains[axis]):
                t = Transform.model_validate(data); row = self.motions.rowCount(); self.motions.insertRow(row)
                values = ["Rotation" if t.kind == "rotate" else "Translation", *t.vector, ",".join(map(str,t.origin)), t.amount if t.kind == "rotate" else "—", self.axes.item(axis, 0).text()]
                for col, value in enumerate(values):
                    cell = item(value); cell.setData(QtCore.Qt.ItemDataRole.UserRole, (axis, operation))
                    if col in (0,6) or (t.kind == "translate" and col in (4,5)):
                        cell.setFlags(cell.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                    self.motions.setItem(row, col, cell)
                preview = W.QPushButton("Preview"); preview.clicked.connect(lambda checked=False, r=row: self.preview_row(r)); self.motions.setCellWidget(row, 7, preview)
        self.motion_loading = False
        self.motions.setCurrentCell(0, 0)
        self.motion_selected(0, 0, -1, -1)
        if hasattr(self, "machine_checks"):
            self.machine_checks.request()

    def selected_control(self):
        row = self.motions.currentRow()
        cell = self.motions.item(row, 0) if row >= 0 else None
        return cell.data(QtCore.Qt.ItemDataRole.UserRole) if cell else None

    def motion_selected(self, *_):
        selected = self.selected_control()
        for column, edit in self.control_fields.items():
            edit.setEnabled(selected is not None)
            edit.blockSignals(True)
            edit.setText(self.axes.item(selected[0], column).text() if selected else "")
            edit.blockSignals(False)

    def control_edited(self, column):
        selected = self.selected_control()
        if selected:
            self.axes.item(selected[0], column).setText(self.control_fields[column].text().strip())
            if column == 0:
                self.motion_loading = True
                for row in range(self.motions.rowCount()):
                    if self.motions.item(row,0).data(QtCore.Qt.ItemDataRole.UserRole)[0] == selected[0]:
                        self.motions.item(row,6).setText(self.control_fields[0].text())
                self.motion_loading = False

    def motion_edited(self, cell):
        if self.motion_loading: return
        row = cell.row(); axis, operation = self.motions.item(row,0).data(QtCore.Qt.ItemDataRole.UserRole)
        old = self.chains[axis][operation]
        try:
            new = Transform(kind=old["kind"], vector=tuple(self.motions.item(row,c).text().strip() for c in (1,2,3)),
                            origin=vector(self.motions.item(row,4).text()) if old["kind"] == "rotate" else tuple(old["origin"]),
                            amount=self.motions.item(row,5).text().strip() if old["kind"] == "rotate" else old["amount"])
            self.chains[axis][operation] = new.model_dump()
            if hasattr(self, "machine_checks"):
                self.machine_checks.request()
        except Exception as exc:
            show_error(self, "Invalid motion", str(exc)); self.refresh_motions()

    def new_motion(self, kind):
        name = self.component_choice.currentText()
        if not name: return
        existing = {self.axes.item(i,0).text() for i in range(self.axes.rowCount())}
        serial = 1
        while f"{name}_{kind}_{serial}" in existing: serial += 1
        transform = Transform(kind=kind, vector=("1","0","0") if kind == "rotate" else ("q","0","0"))
        self.loading = True
        self.add_axis_values(Axis(name=f"{name}_{kind}_{serial}", component=name, letter="", unit="deg" if kind == "rotate" else "mm", transforms=[transform]))
        self.loading = False; self.active_row = -1; self.refresh_motions()
        self.motions.setCurrentCell(self.motions.rowCount()-1, 0)

    def delete_motion(self):
        selected = self.selected_control()
        if not selected: return
        axis, operation = selected
        self.chains[axis].pop(operation)
        self.loading = True; self.active_row = -1
        if not self.chains[axis]: self.axes.removeRow(axis); self.chains.pop(axis)
        self.loading = False; self.refresh_motions()

    def couple_motion(self):
        selected = self.selected_control()
        if not selected: return
        kind, ok = W.QInputDialog.getItem(self, "Coupled motion", "Motion sharing the selected control's q", ["Rotation", "Translation"], 0, False)
        if ok:
            self.chains[selected[0]].append(Transform(kind="rotate" if kind == "Rotation" else "translate", vector=("1","0","0") if kind == "Rotation" else ("0","0","q")).model_dump())
            self.refresh_motions()

    def reorder_motion(self, delta):
        selected = self.selected_control()
        if not selected: return
        axis, operation = selected
        if len(self.chains[axis]) > 1:
            other = operation+delta
            if 0 <= other < len(self.chains[axis]):
                self.chains[axis][operation], self.chains[axis][other] = self.chains[axis][other], self.chains[axis][operation]
        else:
            local_axes = [i for i in range(self.axes.rowCount()) if self.axes.item(i,1).text() == self.component_choice.currentText()]
            position = local_axes.index(axis)+delta
            if not 0 <= position < len(local_axes): return
            other = local_axes[position]; self.loading = True
            for c in range(self.axes.columnCount()):
                a,b = self.axes.takeItem(axis,c),self.axes.takeItem(other,c)
                self.axes.setItem(axis,c,b); self.axes.setItem(other,c,a)
            self.chains[axis],self.chains[other] = self.chains[other],self.chains[axis]; self.loading = False
        self.active_row = -1; self.refresh_motions()

    def preview_row(self, row):
        self.motions.setCurrentCell(row, 0); self.preview_machine()

    def preview_component(self):
        self.open_motion_preview(None)

    def preview_machine(self):
        self.open_motion_preview(self.selected_control())

    def close_preview(self, *_):
        from shiboken6 import isValid
        dialog=getattr(self,"preview_dialog",None)
        if dialog is not None and isValid(dialog): dialog.close()

    def open_motion_preview(self, selected):
        try:
            self.close_preview()
            from .motion_preview import MotionPreview
            self.preview_dialog = MotionPreview(self.build(), self.component_choice.currentText(), selected, self)
            self.preview_dialog.show()
        except Exception as exc:
            show_error(self, "Invalid preview", str(exc))

    def build(self):
        machine = super().build(validate_kinematics=False)
        for c in machine.components: c.attachments = self.extra_attachments.get(c.name, [])
        return type(machine).model_validate(machine.model_dump())

    def validate(self):
        self.machine_checks.save()

    def done(self, result):
        if hasattr(self, "machine_checks") and self.machine_checks.defer_close(result):
            return
        self.close_preview()
        super().done(result)
