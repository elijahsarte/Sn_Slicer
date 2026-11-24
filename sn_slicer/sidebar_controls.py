import json

from pydantic import ValidationError
from PySide6 import QtCore, QtWidgets as W
from .config import Settings
from .runtime_options import LIVE_SLICING_OPTIONS, validate_live_change
from .machine_profile import active_machine_path
from .windowing import show_error


SLICING_FIELDS = (
    "layer_height", "line_width", "walls", "hollow", "infill", "solid_layers",
    "print_speed", "travel_speed", "backend", "intent", "smoothing",
    "parallel_slicing", "fast_slicing",
)
PERSISTED_SLICING_FIELDS = (*SLICING_FIELDS, "hollow_thickness")


def sidebar_preferences():
    path = active_machine_path().with_name("sidebar.ini")
    return QtCore.QSettings(str(path), QtCore.QSettings.Format.IniFormat)


def load_sidebar_settings(preferences):
    saved = json.loads(preferences.value("slicing", "{}", type=str))
    if not isinstance(saved, dict):
        raise ValueError("Expected saved slicing settings")
    return Settings.model_validate({key: saved[key] for key in PERSISTED_SLICING_FIELDS if key in saved})


class SidebarControls(W.QWidget):
    def __init__(self, window):
        super().__init__(); self.window=window; self.widgets={}; form=W.QFormLayout(self)
        self.machine_name=W.QLineEdit(); self.machine_name.editingFinished.connect(self.rename_machine); form.addRow('Machine name',self.machine_name)
        button=W.QPushButton('Edit machine / axes'); self.machine_button=button; button.clicked.connect(window.edit_machine); form.addRow(button)
        form.addRow(W.QLabel('Slicing'))
        for key in SLICING_FIELDS:
            value=getattr(window.settings,key)
            if isinstance(value,bool):
                w=W.QCheckBox(); signal=w.toggled
            elif key in ('backend','intent'):
                w=W.QComboBox(); w.addItems(['builtin','prusa','cura'] if key=='backend' else ['auto','curved','faceted']); signal=w.currentTextChanged
            elif key in ('walls','solid_layers'):
                w=W.QSpinBox(); w.setRange(1 if key=='walls' else 0,20 if key=='walls' else 30); signal=w.valueChanged
            else:
                w=W.QDoubleSpinBox(); w.setDecimals(3); w.setRange(0 if key=='infill' else .001,1 if key=='infill' else 5 if key in ('layer_height','line_width') else 1000); w.setSingleStep(.05); signal=w.valueChanged
            label = "Shortcut slicing" if key == "fast_slicing" else key.replace("_", " ").capitalize()
            if key == "fast_slicing":
                w.setToolTip("Reuse certified sections and printer instructions for repeating layers.")
            if key == "hollow":
                label = "Hollow"
                w.setToolTip("Build a shell around an empty interior. Set a thickness in Settings → Deposition. "
                             "Automatic thickness uses the walls, line width and solid layers here.")
            self.widgets[key]=w; form.addRow(label,w); signal.connect(lambda *_,k=key:self.changed(k))
        self.sync()
    def rename_machine(self):
        name=self.machine_name.text().strip()
        if name and name != self.window.machine.name:
            self.window.apply_user_machine(self.window.machine.model_copy(update={"name":name}))
        else:
            self.window.update_labels()
    def sync(self):
        self.machine_name.setText(self.window.machine.name)
        self.refresh_access()
        for key,w in self.widgets.items():
            w.blockSignals(True); value=getattr(self.window.settings,key)
            if isinstance(w,W.QCheckBox): w.setChecked(value)
            elif isinstance(w,W.QComboBox): w.setCurrentText(value)
            else: w.setValue(value)
            w.blockSignals(False)
    def refresh_access(self):
        worker = self.window.worker
        busy = bool(getattr(self.window, '_slicing_busy', False) or (worker and worker.isRunning()))
        paused = bool(busy and worker.audit is not None and not worker.audit.pause.is_set())
        self.machine_name.setEnabled(not busy)
        self.machine_button.setEnabled(not busy)
        for key, widget in self.widgets.items():
            allowed = ((not busy) or (paused and key in LIVE_SLICING_OPTIONS and
                 not (key in {'print_speed', 'travel_speed'} and worker.settings.parallel_slicing)))
            widget.setEnabled(allowed)
            if busy:
                widget.setToolTip(("Editable while paused; affects future instructions only."
                    if key in LIVE_SLICING_OPTIONS and allowed else
                    "Locked while parallel machine instructions are preplanned; their motion timing is immutable."
                    if key in {'print_speed', 'travel_speed'} and worker.settings.parallel_slicing else
                    "Locked while slicing because changing it could invalidate committed geometry or machine instructions."))

    def changed(self,key):
        w=self.widgets[key]; value=w.isChecked() if isinstance(w,W.QCheckBox) else w.currentText() if isinstance(w,W.QComboBox) else w.value()
        worker = self.window.worker
        busy = bool(getattr(self.window, '_slicing_busy', False) or (worker and worker.isRunning()))
        if busy and (worker.audit is None or worker.audit.pause.is_set() or key not in LIVE_SLICING_OPTIONS):
            self.sync()
            return
        data = self.window.settings.model_dump()
        data[key] = value
        try:
            settings = Settings.model_validate(data)
        except ValidationError as exc:
            self.sync()
            show_error(self, "Invalid slicing setting", exc.errors()[0]["msg"])
            return
        if busy:
            try:
                validate_live_change(worker.settings, key, value)
                worker.audit.request_runtime_option(key, value)
            except (TypeError, ValueError) as exc:
                self.sync()
                show_error(self, "Live option rejected", str(exc))
                return
            self.window.settings = settings
            self.save()
            self.window.statusBar().showMessage(
                f"{key.replace('_', ' ').capitalize()} queued; takes effect on resume at the next planning checkpoint.")
        else:
            self.window.settings = settings
            self.window.update_labels()
            self.window.plan = None
            self.window.export_button.setEnabled(False)
            self.save()

    def save(self):
        values = self.window.settings.model_dump(include=set(PERSISTED_SLICING_FIELDS))
        self.window.save_sidebar_preference("slicing", values)
