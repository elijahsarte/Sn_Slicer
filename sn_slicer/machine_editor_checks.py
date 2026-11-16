"""Save-time machine diagnostics and multiple physical attachment controls."""
import json

from PySide6 import QtCore, QtWidgets as W

from .machine_verification import MachineIssue, MachineReport, machine_key, verify_machine
from .windowing import ResponsiveDialog


class CheckWorker(QtCore.QThread):
    ready = QtCore.Signal(object, int)

    def __init__(self, machine, generation, parent):
        super().__init__(parent)
        self.machine, self.generation = machine, generation

    def checkpoint(self):
        if self.isInterruptionRequested():
            raise InterruptedError()

    def run(self):
        try:
            report = verify_machine(self.machine, self.checkpoint)
        except InterruptedError:
            return
        except Exception as exc:
            report = MachineReport(machine_key(self.machine), machine=self.machine.model_dump(),
                issues=[MachineIssue(getattr(exc, "code", "INVALID_MACHINE"), str(exc))])
        self.ready.emit(report, self.generation)


class MachineEditorChecks(QtCore.QObject):
    def __init__(self, dialog, motion_layout):
        super().__init__(dialog)
        self.dialog = dialog
        self.worker = self.report = None
        self.generation = 0
        self.closing_result = None
        self.close_completed = False
        self.save_requested = False
        self.alert_signature = None
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.start)
        group = W.QGroupBox("Attachment")
        form = W.QFormLayout(group)
        self.parent_choice = W.QComboBox()
        self.parent_choice.setToolTip("Inherit this component's movement. Local axes can still move independently.")
        self.carried = W.QLabel()
        self.carried.setWordWrap(True)
        form.addRow("Motion reference", self.parent_choice)
        self.connections = W.QListWidget(); self.connections.setMaximumHeight(100)
        form.addRow("Attached to (multiple)", self.connections)
        self.connections.itemChanged.connect(self.attachments_changed)
        form.addRow("Carries", self.carried)
        motion_layout.insertWidget(1, group)
        dialog.components.setHorizontalHeaderItem(1, W.QTableWidgetItem("Motion reference"))
        panel = W.QWidget()
        row = W.QHBoxLayout(panel); row.setContentsMargins(0, 0, 0, 0)
        self.status = W.QLabel("Verification runs on Save.")
        self.status.setWordWrap(True)
        row.addWidget(self.status, 1)
        self.allow_fatal = W.QCheckBox("Allow saving fatal configurations")
        self.allow_fatal.setChecked(bool(getattr(getattr(dialog.parent(), "settings", None), "allow_fatal_configurations", False)))
        dialog.layout().insertWidget(dialog.layout().count()-1, self.allow_fatal)
        self.details_button = W.QPushButton("Verification details")
        self.details_button.setEnabled(False)
        self.details_button.clicked.connect(self.details)
        row.addWidget(self.details_button)
        self.verify_button = W.QPushButton("Verify machine")
        self.verify_button.hide()
        row.addWidget(self.verify_button)
        dialog.layout().insertWidget(dialog.layout().count()-1, panel)
        self.parent_choice.currentIndexChanged.connect(self.attach)
        dialog.component_choice.currentTextChanged.connect(self.refresh_attachment)
        for table in (dialog.components, dialog.axes, dialog.transforms):
            table.itemChanged.connect(self.request)
            table.model().rowsInserted.connect(self.request)
            table.model().rowsRemoved.connect(self.request)
        self.refresh_attachment()
        self.request()

    def refresh_attachment(self, *_):
        d = self.dialog
        name = d.component_choice.currentText()
        rows = [r for r in range(d.components.rowCount()) if d.components.item(r, 0) and d.components.item(r, 1)
                and d.components.item(r, 0).text() == name]
        self.parent_choice.blockSignals(True)
        self.parent_choice.clear()
        if rows:
            r = rows[0]
            index = d.components.model().index(r, 1)
            options = d.components.itemDelegateForColumn(1).values(index)
            for option in options:
                self.parent_choice.addItem("World / printer frame" if option == "world" else option, option)
            parent = d.components.item(r, 1).text()
            selected = self.parent_choice.findData(parent)
            if selected < 0:
                self.parent_choice.addItem(f"Missing attachment: {parent}", parent)
                selected = self.parent_choice.count()-1
            self.parent_choice.setCurrentIndex(selected)
        self.connections.blockSignals(True); self.connections.clear()
        selected_links=d.extra_attachments.get(name, [])
        for r in range(d.components.rowCount()):
            cell=d.components.item(r,0)
            if cell and cell.text()!=name:
                entry=W.QListWidgetItem(cell.text()); entry.setFlags(entry.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                entry.setCheckState(QtCore.Qt.CheckState.Checked if cell.text() in selected_links else QtCore.Qt.CheckState.Unchecked)
                self.connections.addItem(entry)
        self.connections.blockSignals(False)
        self.parent_choice.setEnabled(bool(rows))
        self.parent_choice.blockSignals(False)
        links = {d.components.item(r, 0).text(): d.components.item(r, 1).text()
                 for r in range(d.components.rowCount()) if d.components.item(r, 0) and d.components.item(r, 1)}
        descendants = []
        for child in links:
            current, seen = links[child], {child}
            while current in links and current not in seen:
                if current == name:
                    descendants.append(child); break
                seen.add(current); current = links[current]
        self.carried.setText(", ".join(descendants) or "No attached components")

    def attachments_changed(self, *_):
        d=self.dialog
        name=d.component_choice.currentText()
        before=d.extra_attachments.get(name,[])
        selected=[self.connections.item(i).text() for i in range(self.connections.count()) if self.connections.item(i).checkState()==QtCore.Qt.CheckState.Checked]
        d.extra_attachments[name]=selected
        if not before and len(selected)==1:
            # A first connection can carry the component; further links are
            # independent physical constraints, not additional frame matrices.
            row=next(r for r in range(d.components.rowCount()) if d.components.item(r,0).text()==name)
            options=d.components.itemDelegateForColumn(1).values(d.components.model().index(row,1))
            if selected[0] in options: d.components.item(row,1).setText(selected[0])
        self.request()

    def attach(self, *_):
        d = self.dialog
        name, parent = d.component_choice.currentText(), self.parent_choice.currentData()
        if parent is None:
            return
        for row in range(d.components.rowCount()):
            if d.components.item(row, 0).text() == name:
                d.components.item(row, 1).setText(parent)
                break
        self.refresh_attachment()

    def request(self, *_):
        if self.closing_result is not None or self.dialog.loading or self.dialog.motion_loading:
            return
        self.generation += 1
        self.save_requested = False
        self.report = None
        self.details_button.setEnabled(False)
        self.details_button.setText("Verification pending")
        self.dialog.close_preview()
        self.refresh_attachment()
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
        self.status.setText("Verification runs on Save.")
        self.timer.stop()

    def start(self):
        if self.closing_result is not None:
            return
        if self.worker is not None:
            self.timer.start(100); return
        try:
            machine = self.dialog.build()
        except Exception as exc:
            self.received(MachineReport("invalid", issues=[MachineIssue("INVALID_MACHINE", str(exc))]), self.generation)
            return
        self.worker = CheckWorker(machine, self.generation, self)
        self.worker.ready.connect(self.received)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def received(self, report, generation):
        if generation != self.generation or self.closing_result is not None:
            return
        self.report = report
        count = len(report.issues)
        fatal_count=sum(i.severity=="fatal" for i in report.issues)
        self.details_button.setEnabled(True)
        self.details_button.setText(f"Review {fatal_count} fatal / {count-fatal_count} warnings" if count else "Verification details")
        self.details_button.setIcon(self.dialog.style().standardIcon(
            W.QStyle.StandardPixmap.SP_MessageBoxWarning if count else W.QStyle.StandardPixmap.SP_DialogApplyButton))
        font = self.status.font(); font.setBold(bool(count)); self.status.setFont(font)
        self.status.setText(f"{'FATAL' if fatal_count else 'WARNING'}: {report.issues[0].message}" if count else
                            f"No issues found in {report.checked_poses} sampled poses. Continuous clearance is not certified.")
        if self.save_requested:
            self.save_requested = False
            if report.fingerprint == "invalid":
                W.QMessageBox.critical(self.dialog,"Invalid configuration",report.text()[:1500]); return
            fatal=[i for i in report.issues if i.severity=="fatal"]
            if fatal and not self.allow_fatal.isChecked():
                W.QMessageBox.critical(self.dialog,"Fatal configuration - saving blocked",f"{len(fatal)} fatal issues.\n\n{fatal[0].message}\n\nCorrect the configuration or explicitly enable the fatal-configuration override."); return
            if report.issues:
                answer = W.QMessageBox.warning(self.dialog, "Machine configuration warnings",
                    "Potentially unsafe configurations were found. Saving does not approve them for printer movement.\n\n"
                    +f"{len(report.issues)} issues ({len(fatal)} fatal). First issue:\n{report.issues[0].message}\n\n"
                    +"Exact joint coordinates and the full list are in Verification details.\nSave these settings with warnings?",
                    W.QMessageBox.StandardButton.Save | W.QMessageBox.StandardButton.Cancel,
                    W.QMessageBox.StandardButton.Cancel)
                if answer != W.QMessageBox.StandardButton.Save:
                    return
            try:
                candidate = self.dialog.build()
            except Exception:
                self.save(); return
            if machine_key(candidate) != report.fingerprint:
                self.save(); return
            parent=self.dialog.parent()
            if parent is not None and hasattr(parent,"settings"):
                parent.settings=parent.settings.model_copy(update={"allow_fatal_configurations":self.allow_fatal.isChecked()})
            self.dialog.result_machine = candidate
            self.dialog.accept()

    def finished(self):
        worker, self.worker = self.worker, None
        if worker:
            worker.deleteLater()
        if self.closing_result is not None and not self.close_completed:
            self.dialog.done(self.closing_result)

    def save(self):
        self.request()
        self.save_requested = True
        self.timer.stop()
        self.start()

    def defer_close(self, result):
        if self.close_completed:
            return False
        self.timer.stop()
        self.closing_result = result
        if self.worker is not None:
            self.worker.requestInterruption()
            # Stop small checks before widget deletion can destroy their
            # QThread. Long resource loads finish asynchronously.
            if not self.worker.wait(2000):
                return True
        self.close_completed = True
        return False

    def details(self):
        if not self.report:
            return
        show_machine_report(self.dialog, self.report)


def show_machine_report(parent, report):
    dialog = ResponsiveDialog(parent)
    dialog.setWindowTitle("Machine verification")
    layout = W.QVBoxLayout(dialog)
    text = W.QPlainTextEdit(report.text()); text.setReadOnly(True)
    layout.addWidget(text)
    buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Close)
    save = buttons.addButton("Save report…", W.QDialogButtonBox.ButtonRole.ActionRole)
    def write():
        from .geometry import allowed_path
        from .windowing import show_error
        path, _ = W.QFileDialog.getSaveFileName(dialog, "Save machine verification", "machine-verification.json", "JSON (*.json)")
        if path:
            try:
                allowed_path(path).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
            except Exception as exc:
                show_error(dialog, "Could not save report", str(exc))
    save.clicked.connect(write)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.exec()
