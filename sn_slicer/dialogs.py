from __future__ import annotations

import json

from PySide6 import QtCore, QtWidgets as W

from .config import Axis, Component, Geometry, Machine, Settings, Transform
from .kinematics import Kinematics
from .windowing import ResponsiveDialog, scroll_page, show_error


def item(value):
    return W.QTableWidgetItem(str(value))


def vector(text):
    values = [float(v.strip()) for v in text.split(",")]
    if len(values) != 3:
        raise ValueError("Enter three comma-separated coordinates")
    return tuple(values)


class SettingsDialog(ResponsiveDialog):
    preferred_size = (800, 700)
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Slicing and diagnostics")
        self.resize(760, 740)
        self.widgets = {}
        self.original_settings = settings.model_dump()
        layout = W.QVBoxLayout(self)
        layout.setSizeConstraint(W.QLayout.SizeConstraint.SetNoConstraint)
        tabs = W.QTabWidget()
        tabs.setMinimumSize(0, 0); tabs.setUsesScrollButtons(True)
        layout.addWidget(tabs, 1)
        groups = {
            "Deposition": ["layer_height", "line_width", "walls", "hollow", "hollow_thickness", "infill", "solid_layers", "print_speed", "travel_speed", "segment_length", "chord_tolerance", "retraction", "travel_lift", "intent", "smoothing", "smoothing_length", "adaptive_gap_fill", "gap_min_width_ratio"],
            "Geometry and routing": ["field_enabled", "field_smoothing", "field_multiplier", "field_initial_smoothing", "field_angle", "field_max_cells", "field_meshing_time_limit", "field_max_steiner_points", "max_overhang", "max_bridge_span", "support_spacing", "chunking", "max_chunk_depth", "minimum_chunk_volume", "fast_slicing", "parallel_slicing", "parallel_workers", "geometry_preflight", "position_tolerance", "segment_position_tolerance_factor", "minimum_deposition_segment_mm", "minimum_deposition_tolerance_mm", "orientation_tolerance", "ik_evaluations", "ik_seeds", "route_samples", "segment_work_limit", "segment_time_limit", "arrival_time_limit", "allow_planar_fallback", "strict_cone_tip_clearance", "collision_step_mm", "collision_step_deg"],
            "Conventional engine": ["backend", "slicer_executable", "slicer_profile", "external_timeout"],
            "Access and posture": ['interleave_siblings','schedule_lookahead_layers','schedule_pose_samples',
                'schedule_clearance_mm','schedule_choice_seconds'],
            "Diagnostics": ["gpu_mode", "allow_fatal_configurations", "visual_enabled", "visual_segment_limit", "run_directory", "output_directory", "record_replay", "record_state", "state_solver_iterations", "log_steps", "text_log_detail", "instruction_math", "log_math", "log_solver_iterations", "log_level", "performance_profiling", "background_logging"],
        }
        enums = {"intent": ["auto", "curved", "faceted"], "backend": ["builtin", "prusa", "cura"], "log_level": ["DEBUG", "INFO", "WARNING", "ERROR"], "text_log_detail": ["summary", "full"], "gpu_mode": ["auto", "off"]}
        for title, names in groups.items():
            container, form = W.QWidget(), W.QFormLayout()
            container.setLayout(form)
            form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
            form.setRowWrapPolicy(W.QFormLayout.RowWrapPolicy.WrapLongRows)
            for name in names:
                value = getattr(settings, name)
                if name == "hollow_thickness":
                    widget = W.QDoubleSpinBox()
                    widget.setRange(0., 1_000_000.)
                    widget.setDecimals(4)
                    widget.setSingleStep(.1)
                    widget.setSuffix(" mm")
                    widget.setSpecialValueText("Automatic")
                    widget.setValue(value or 0.)
                elif name in enums:
                    widget = W.QComboBox(); widget.addItems(enums[name]); widget.setCurrentText(value)
                elif isinstance(value, bool):
                    widget = W.QCheckBox(); widget.setChecked(value)
                elif isinstance(value, int):
                    widget = W.QSpinBox(); widget.setRange(0, 10_000_000); widget.setValue(value)
                elif isinstance(value, float):
                    widget = W.QDoubleSpinBox(); widget.setRange(0, 1_000_000); widget.setDecimals(4); widget.setValue(value)
                else:
                    widget = W.QLineEdit(value)
                widget.setObjectName(name)
                widget.setToolTip(name.replace("_", " "))
                self.widgets[name] = widget
                label = "List calculations for each instruction" if name == "instruction_math" else name.replace("_", " ").capitalize()
                if name == "performance_profiling":
                    label = "Production performance profiling (recommended)"
                    widget.setToolTip("Save aggregated timing in performance.json independently of session.snlog. Disable only to measure uninstrumented execution. Applies to the next run.")
                if name == "background_logging":
                    label = "Background journal writer (recommended)"
                    widget.setToolTip("Write logs in a bounded, low-priority thread inside Sn Slicer. Disable only to troubleshoot storage or background writer startup. Applies to the next run; abrupt termination can lose queued records.")
                if name == "gpu_mode":
                    label = "Large-grid CUDA acceleration"
                    widget.setToolTip("auto: try CuPy/CUDA when the operation is large and VRAM suffices; fall back to CPU safely. off: do not use CUDA. Both 3D viewports use VTK/OpenGL whenever your GPU driver supports it.")
                if name == "segment_position_tolerance_factor":
                    label = "Deposition position tolerance / movement length"
                    widget.setRange(0.,.5); widget.setDecimals(5); widget.setSingleStep(.005)
                    widget.setToolTip("Dimensionless factor: 0.005 means 0.5% of each intended movement, bounded by the deposition tolerance floor and absolute position tolerance. Zero selects legacy fixed tolerance.")
                if name in ("minimum_deposition_segment_mm", "minimum_deposition_tolerance_mm"):
                    widget.setDecimals(6); widget.setRange(.000001, 1.); widget.setSingleStep(.001 if name.endswith("segment_mm") else .000025); widget.setSuffix(" mm")
                    widget.setToolTip("Preferred smallest geometric movement; redundant samples are coalesced only within geometry and flow bounds." if name.endswith("segment_mm") else "Absolute floor of the length-scaled deposition tolerance, bounded by the absolute position tolerance.")
                if name == "strict_cone_tip_clearance":
                    label = "Strict cone tip clearance (experimental)"
                    widget.setToolTip("Use full clearance on the continuous cone above its outlet-sized contact region. Existing material planned with the legacy exception can be incompatible. No automatic fallback to legacy contact. Applies to the next run.")
                if name == "fast_slicing":
                    label = "Shortcut slicing"
                    widget.setToolTip("Reuse certified sections and printer instructions for repeating layers.")
                if name == "hollow":
                    label = "Hollow"
                    widget.setToolTip("Carve out the inner volume in the generated geometry. "
                                      "Keep exterior walls and closed surface skins; infill is ignored.")
                if name == "hollow_thickness":
                    widget.setToolTip("Set the wall and cap thickness in millimetres. Automatic uses Walls and Line width for the sides and Solid layers for the caps. The minimum is two line widths or one layer height, whichever is larger.")
                if name == "instruction_math":
                    widget.setToolTip("Record equations, inputs and evaluated results for every emitted instruction. Select an instruction in the log to read them.")
                if name == 'orientation_tolerance':
                    widget.setToolTip('Tolerance for preferred exact-orientation candidates. Broader posture search has no angular quality cap.')
                if name == 'max_bridge_span':
                    widget.setToolTip('Maximum straight infill/skin span between two existing material anchors, in mm. Set to zero to require contact beneath every sample. Walls always require underlying material.')
                if name == 'support_spacing':
                    widget.setToolTip('Spacing of proposed support columns in mm. Proposals use the original bed orientation and require re-slicing with the object.')
                if name in ("performance_profiling","background_logging"):
                    if name=="performance_profiling":
                        expert=W.QToolButton();expert.setText("Expert diagnostics…");expert.setCheckable(True);form.addRow(expert)
                    row=W.QWidget(); advanced=W.QHBoxLayout(row);advanced.setContentsMargins(0,0,0,0)
                    advanced.addWidget(widget);advanced.addWidget(W.QLabel(label));advanced.addStretch()
                    row.hide();expert.toggled.connect(row.setVisible);form.addRow(row)
                else:
                    form.addRow(label, widget)
            if title == "Deposition":
                note = W.QLabel("Smoothing keeps coherent curved boundaries rotary and consolidates short mode fragments. It changes strategy, not the mesh. Smoothing length is in mm. Explicit design-intent regions always take precedence.")
                note.hide()
            if title == "Geometry and routing":
                note = W.QLabel("Parallel slicing prepares only certified independent chunk geometry. Fields, sections and paths may compute concurrently; machine poses, travel and deposited-material collisions are always checked in printing order. Eligibility and reasons are saved in the log.")
                note.hide()
            if title == "Conventional engine":
                note = W.QLabel("Built-in: Python perimeters, solid skins, alternating infill.\nPrusa/Cura: select an installed command-line executable and a profile.\nDisable supports, adhesion, arcs, and coordinate-changing start scripts.")
                note.hide()
                for key in ("slicer_executable", "slicer_profile"):
                    button = W.QPushButton("Browse "+key.replace("_", " "))
                    button.clicked.connect(lambda checked=False, k=key: self.browse(k))
                    form.addRow(button)
            if title == "Diagnostics":
                browse = W.QPushButton("Choose run directory…")
                browse.clicked.connect(lambda: self.browse("run_directory")); form.addRow(browse)
                output = W.QPushButton("Choose sliced-model output directory…")
                output.clicked.connect(lambda: self.browse("output_directory")); form.addRow(output)
                note = W.QLabel("Record state creates one session.snlog file containing the model, machine, current field, every instruction, evaluations, mathematics and material state. Solver iterations can be disabled to reduce file size. Visual segment limit bounds recent solid-bead detail; older paths remain visible as lightweight centerlines. Full history remains on disk.")
                note.hide()
            scroll = W.QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(container)
            tabs.addTab(scroll, title)
        self.regions = W.QPlainTextEdit(json.dumps([r.model_dump() for r in settings.intent_regions], indent=2))
        self.regions.setPlaceholderText('[{"minimum": [-10,-10,0], "maximum": [10,10,20], "intent": "curved"}]')
        region_widget = W.QWidget(); region_layout = W.QVBoxLayout(region_widget)
        label = W.QLabel("Design-intent regions are axis-aligned boxes in the centered part's millimetre coordinates. Later overlapping regions take precedence. Choose curved or faceted; [] uses the global setting.")
        label.hide(); region_layout.addWidget(self.regions)
        tabs.addTab(region_widget, "Intent regions")
        self.buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.validate); self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.result_settings = settings

    def browse(self, key):
        if key in ("run_directory", "output_directory"):
            name = W.QFileDialog.getExistingDirectory(self, "Choose directory", self.widgets[key].text())
        else:
            name, _ = W.QFileDialog.getOpenFileName(self, key.replace("_", " "))
        if name:
            self.widgets[key].setText(name)

    def validate(self):
        try:
            data = dict(self.original_settings)
            for name, w in self.widgets.items():
                data[name] = w.isChecked() if isinstance(w, W.QCheckBox) else w.currentText() if isinstance(w, W.QComboBox) else w.value() if isinstance(w, (W.QSpinBox, W.QDoubleSpinBox)) else w.text()
            data["hollow_thickness"] = data["hollow_thickness"] or None
            data["intent_regions"] = json.loads(self.regions.toPlainText())
            self.result_settings = Settings.model_validate(data)
            self.accept()
        except Exception as exc:
            show_error(self, "Invalid setting", str(exc))


class MachineDialog(ResponsiveDialog):
    preferred_size = (1150, 760)
    preview = QtCore.Signal(object, object)

    def __init__(self, machine, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Axes")
        self.resize(1150, 800)
        self.source = machine.model_copy(deep=True)
        self.result_machine = machine
        self.chains = []
        self.active_row = -1
        self.loading = False
        layout = W.QVBoxLayout(self)
        layout.setSizeConstraint(W.QLayout.SizeConstraint.SetNoConstraint)
        title = W.QLabel("Define the printer as a tree of rigid components. Joint transforms act in the parent frame, in table order.")
        title.hide(); layout.addWidget(title)
        header = W.QFormLayout()
        self.name = W.QLineEdit(machine.name); header.addRow("Machine name", self.name)
        layout.addLayout(header)
        self.tabs = W.QTabWidget(); self.tabs.setMinimumSize(0, 0); self.tabs.setUsesScrollButtons(True); layout.addWidget(self.tabs, 1)
        components_page = W.QWidget(); components_layout = W.QVBoxLayout(components_page)
        self.components = W.QTableWidget(0, 14)
        self.components.setHorizontalHeaderLabels(["Name", "Parent", "Shape", "Size X", "Size Y", "Size Z", "Radius", "Height", "Geometry offset x,y,z", "Joint origin x,y,z", "Collision", "Ignore pairs", "Mesh path", "Color"])
        self.components.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.ResizeToContents)
        components_layout.addWidget(self.components)
        row = W.QHBoxLayout()
        for label, callback in [("+ Component", self.add_component), ("Remove component", self.remove_component)]:
            b = W.QPushButton(label); b.clicked.connect(callback); row.addWidget(b)
        row.addStretch(); components_layout.addLayout(row)
        note = W.QLabel("Shapes: box, cylinder, sphere, cone, mesh, none. Dimensions in mm.\nA mesh allows a custom bed/fixture shape. Collision envelopes for custom meshes are conservative boxes. Ignore-pair names are comma-separated.")
        note.hide()
        self.tabs.addTab(scroll_page(components_page), "Components")
        axes_page = W.QWidget(); axes_layout = W.QVBoxLayout(axes_page)
        self.axes = W.QTableWidget(0, 11)
        self.axes.setHorizontalHeaderLabels(["Name", "Component", "G-code", "Unit", "Minimum", "Maximum", "Home", "Speed /s", "Accel /s²", "Setup s", "Transforms"])
        self.axes.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.axes.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.ResizeToContents)
        self.axes.currentCellChanged.connect(self.axis_changed)
        axes_layout.addWidget(self.axes, 2)
        row = W.QHBoxLayout()
        for label, callback in [("+ Axis", self.add_axis), ("Remove axis", self.remove_axis), ("Move up", lambda: self.move_axis(-1)), ("Move down", lambda: self.move_axis(1))]:
            b = W.QPushButton(label); b.clicked.connect(callback); row.addWidget(b)
        axes_layout.addLayout(row)
        self.transforms = W.QTableWidget(0, 6)
        self.transforms.setHorizontalHeaderLabels(["Operation", "Vector X", "Vector Y", "Vector Z", "Rotation origin x,y,z", "Angle (degrees)"])
        self.transforms.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        axes_layout.addWidget(W.QLabel("Ordered transform chain for the selected axis"))
        axes_layout.addWidget(self.transforms, 2)
        row = W.QHBoxLayout()
        for label, callback in [("+ Rotation", lambda: self.add_transform("rotate")), ("+ Translation", lambda: self.add_transform("translate")), ("Remove operation", self.remove_transform)]:
            b = W.QPushButton(label); b.clicked.connect(callback); row.addWidget(b)
        axes_layout.addLayout(row)
        help_label = W.QLabel("Rotation over y = x: vector (1, 1, 0), origin (0, 0, 0), angle q.\nTranslation: vector expressions such as (q, 0, 0). Screw joint: chain rotation q with translation (0, 0, q/360*5).\nExpressions: q, pi, e, + - * / **, sin, cos, tan, sqrt, radians, degrees, min, max, abs. Trig takes radians.\nBlank speed uses transform count for time ranking. Arbitrary named axes work in .snjob; G-code requires unique letters.")
        help_label.hide()
        self.tabs.addTab(scroll_page(axes_page), "Axis chains")
        tool_page = W.QWidget(); tool_form = W.QFormLayout(tool_page)
        self.tool_widgets = {}
        for key in ("bed", "tool", "tcp", "tool_up", "nozzle_diameter", "filament_diameter", "clearance", "contact_allowance", "start_gcode", "end_gcode"):
            value = getattr(machine, key)
            text = ",".join(map(str, value)) if isinstance(value, tuple) else str(value)
            w = W.QPlainTextEdit(text) if key.endswith("gcode") else W.QLineEdit(text)
            if key.endswith("gcode"):
                w.setMaximumHeight(120)
            self.tool_widgets[key] = w
            tool_form.addRow(key.replace("_", " ").capitalize(), w)
        self.tabs.addTab(scroll_page(tool_page), "Tool output")
        advanced = W.QWidget(); advanced_layout = W.QVBoxLayout(advanced)
        self.json_editor = W.QPlainTextEdit(machine.model_dump_json(indent=2))
        advanced_layout.addWidget(self.json_editor)
        row = W.QHBoxLayout()
        for label, callback in [("Tables → JSON", self.to_json), ("JSON → Tables", self.from_json)]:
            b = W.QPushButton(label); b.clicked.connect(callback); row.addWidget(b)
        advanced_layout.addLayout(row); self.tabs.addTab(advanced, "JSON")
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.validate); buttons.rejected.connect(self.reject); layout.addWidget(buttons)
        self.populate(machine)

    def populate(self, machine):
        self.loading = True
        self.active_row = -1
        self.components.setRowCount(0); self.axes.setRowCount(0); self.transforms.setRowCount(0); self.chains = []
        self.name.setText(machine.name)
        for c in machine.components:
            self.add_component_values(c)
        for a in machine.axes:
            self.add_axis_values(a)
        for key, widget in self.tool_widgets.items():
            value = getattr(machine, key)
            text = ",".join(map(str, value)) if isinstance(value, tuple) else str(value)
            widget.setPlainText(text) if isinstance(widget, W.QPlainTextEdit) else widget.setText(text)
        self.loading = False
        if self.axes.rowCount():
            self.axes.setCurrentCell(0, 0); self.axis_changed(0, 0, -1, -1)

    def add_component_values(self, c):
        row = self.components.rowCount(); self.components.insertRow(row)
        values = [c.name, c.parent, c.geometry.kind, *c.geometry.size, c.geometry.radius, c.geometry.height, ",".join(map(str, c.geometry.offset)), ",".join(map(str, c.origin)), str(c.collision).lower(), ",".join(c.ignore_collisions_with), c.geometry.mesh_path, c.color]
        for col, value in enumerate(values):
            self.components.setItem(row, col, item(value))

    def add_component(self):
        self.add_component_values(Component(name=f"component_{self.components.rowCount()+1}"))

    def remove_component(self):
        row = self.components.currentRow()
        if row >= 0:
            self.components.removeRow(row)

    def add_axis_values(self, a):
        row = self.axes.rowCount(); self.axes.insertRow(row)
        values = [a.name, a.component, a.letter, a.unit, a.minimum, a.maximum, a.home, "" if a.speed is None else a.speed, "" if a.acceleration is None else a.acceleration, a.setup_seconds, len(a.transforms)]
        for col, value in enumerate(values):
            self.axes.setItem(row, col, item(value))
        self.chains.append([t.model_dump() for t in a.transforms])

    def add_axis(self):
        self.add_axis_values(Axis(name=f"axis_{len(self.chains)+1}", component=self.source.bed))
        self.axes.setCurrentCell(self.axes.rowCount()-1, 0)

    def save_chain(self):
        if 0 <= self.active_row < len(self.chains):
            chain = []
            for row in range(self.transforms.rowCount()):
                get = lambda c: self.transforms.item(row, c).text().strip()
                chain.append(Transform(kind=get(0), vector=(get(1), get(2), get(3)), origin=vector(get(4)), amount=get(5)).model_dump())
            self.chains[self.active_row] = chain
            self.axes.setItem(self.active_row, 10, item(len(chain)))

    def axis_changed(self, row, col, oldrow, oldcol):
        if self.loading or row < 0 or row >= len(self.chains):
            return
        try:
            self.save_chain()
        except Exception as exc:
            show_error(self, "Invalid transform", str(exc)); return
        self.active_row = row
        self.transforms.setRowCount(0)
        for t in self.chains[row]:
            self.add_transform_values(Transform.model_validate(t))

    def add_transform_values(self, t):
        row = self.transforms.rowCount(); self.transforms.insertRow(row)
        for col, value in enumerate([t.kind, *t.vector, ",".join(map(str, t.origin)), t.amount]):
            self.transforms.setItem(row, col, item(value))

    def add_transform(self, kind):
        self.add_transform_values(Transform(kind=kind, vector=("q", "0", "0") if kind == "translate" else ("1", "0", "0")))

    def remove_transform(self):
        row = self.transforms.currentRow()
        if row >= 0:
            self.transforms.removeRow(row)

    def remove_axis(self):
        row = self.axes.currentRow()
        if row >= 0:
            self.loading = True
            self.axes.removeRow(row); self.chains.pop(row); self.active_row = -1
            self.transforms.setRowCount(0); self.loading = False
            if self.axes.rowCount():
                self.axes.setCurrentCell(min(row, self.axes.rowCount()-1), 0)

    def move_axis(self, delta):
        row = self.axes.currentRow(); other = row+delta
        if row < 0 or not 0 <= other < self.axes.rowCount():
            return
        self.save_chain(); self.loading = True
        for col in range(self.axes.columnCount()):
            a, b = self.axes.takeItem(row, col), self.axes.takeItem(other, col)
            self.axes.setItem(row, col, b); self.axes.setItem(other, col, a)
        self.chains[row], self.chains[other] = self.chains[other], self.chains[row]
        self.active_row = -1; self.loading = False
        self.axes.setCurrentCell(other, 0); self.axis_changed(other, 0, row, 0)

    def build(self, validate_kinematics=True):
        self.save_chain()
        components, axes = [], []
        for row in range(self.components.rowCount()):
            get = lambda c: self.components.item(row, c).text().strip()
            components.append(Component(name=get(0), parent=get(1), geometry=Geometry(kind=get(2), size=tuple(float(get(c)) for c in (3,4,5)), radius=float(get(6)), height=float(get(7)), offset=vector(get(8)), mesh_path=get(12)), origin=vector(get(9)), collision=get(10).lower() in ("true", "1", "yes"), ignore_collisions_with=[v.strip() for v in get(11).split(",") if v.strip()], color=get(13)))
        for row in range(self.axes.rowCount()):
            get = lambda c: self.axes.item(row, c).text().strip()
            axes.append(Axis(name=get(0), component=get(1), letter=get(2), unit=get(3), minimum=float(get(4)), maximum=float(get(5)), home=float(get(6)), speed=float(get(7)) if get(7) else None, acceleration=float(get(8)) if get(8) else None, setup_seconds=float(get(9)), transforms=[Transform.model_validate(t) for t in self.chains[row]]))
        data = {"name": self.name.text(), "components": components, "axes": axes}
        for key, widget in self.tool_widgets.items():
            text = widget.toPlainText() if isinstance(widget, W.QPlainTextEdit) else widget.text()
            data[key] = vector(text) if key in ("tcp", "tool_up") else float(text) if key in ("nozzle_diameter", "filament_diameter", "clearance", "contact_allowance") else text
        machine = Machine(**data)
        if validate_kinematics: Kinematics(machine)
        return machine

    def to_json(self):
        try:
            self.json_editor.setPlainText(self.build().model_dump_json(indent=2))
        except Exception as exc:
            show_error(self, "Invalid machine", str(exc))

    def from_json(self):
        try:
            machine = Machine.model_validate_json(self.json_editor.toPlainText()); Kinematics(machine); self.populate(machine)
        except Exception as exc:
            show_error(self, "Invalid machine", str(exc))

    def validate(self):
        try:
            self.result_machine = self.build(); self.accept()
        except Exception as exc:
            show_error(self, "Invalid machine", str(exc))
