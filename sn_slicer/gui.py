from __future__ import annotations

import hashlib
import json
import os
import queue
import sqlite3
import sys
import time
from bisect import bisect_right
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")

from PySide6 import QtCore, QtGui, QtWidgets as W

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor

from . import __version__
from .audit import Audit, Cancelled
from .config import Machine, Settings, settings_from_saved, default_machine, load_machine
from .machine_profile import active_machine_path, load_active_machine, save_machine_profile
from .notifications import BuildNotifications
from .dialogs import MachineDialog, SettingsDialog
from .axes_dialog import AxesDialog
from .export import export_program, load_program, load_replay, save_replay
from .geometry import Document, MODEL_FILTER, allowed_path, geometry_mesh, load_document
from .examples import demo_mesh
from .instruction_blocks import event_blocks, interpolated_motion
from .kinematics import Kinematics
from .math3d import transform_points
from .planner import Planner, Plan, Instruction
from .rendering import PathBatches
from .replay_view import event_endpoint
from .parallel_preview import ParallelPreview
from .ui_data import EventSpool, EventTableModel, StateEventStore, diagnostic_preview, display_text, display_data
from .windowing import fit_window, show_error
from .snapshot import StateReader, ArchivedState
from .audit import json_value
from .chunks import decompose, plane_test_chunks
from .preparation import certify_chunks
from .chunk_testing import ChunkTestDialog, PlaneTestDialog
from .view_guides import ViewGuides

COLORS = {"conventional": "#15966c", "rotary": "#d47812", "interpolated": "#3549b8",
          "planar_fallback": "#c13d57", "quality_fallback": "#9856bd", "transition": "#477da3"}
PATH_LAYERS = (("wall", "Walls / boundaries"), ("solid", "Solid skins"), ("infill", "Sparse infill"),
               ("transition", "Travel and reorientation"), ("travel", "Travel moves"), ("transform", "Axis reorientation"),
               ("conventional", "Conventional motion"),
               ("rotary", "Rotary motion"), ("interpolated", "Interpolated"), ("planar_fallback", "Planar fallback"),
               ("quality_fallback", "Adjusted print orientation"))
SCENE_LAYERS = (("model", "Source model"), ("contour", "Active contour"), ("workers", "Concurrent geometry preparation (not printing)"),
                ("proposed-supports", "Support columns"), ("unsupported-surface", "Exterior overhang faces"),
                ("unsupported", "Rejected deposition samples"), ("substrate", "Assumed substrates"),
                ("support", "Attachment points"), ("field", "Rotation field"), ("deformed", "Deformed domain"),
                ("chunk", "Active chunk"))



def polydata(mesh):
    return pv.PolyData(np.asarray(mesh.vertices), np.column_stack((np.full(len(mesh.faces), 3), mesh.faces)).ravel())


class SliceWorker(QtCore.QThread):
    operation = "Build"
    success = QtCore.Signal(object)
    failure = QtCore.Signal(str, str)

    def __init__(self, document, machine, settings, event_queue, parent=None):
        super().__init__(parent)
        self.document, self.machine, self.settings = document, machine, settings
        self.event_queue = event_queue
        self.audit = None
        self.cancel_requested = False
        self.cancelled = False
        self.plan = None
        self.selected_chunks = None
        self.chunks = None
        self.resume = None
        self.replay_warning = ""

    def run(self):
        try:
            # Retain v3's opt-in CUDA acceleration for large simulation grids;
            # 3D VTK rendering independently uses OpenGL hardware acceleration.
            os.environ['SN_SLICER_GPU'] = getattr(self.settings, 'gpu_mode', 'auto')
            self.audit = Audit(self.settings, callback=self.event_queue.put, background=True, callback_mode="display")
            if self.cancel_requested:
                self.audit.cancel.set()
            meshes = self.resume.component_meshes if self.resume else None
            self.plan = Planner(self.document, self.machine, self.settings, self.audit, meshes).run(self.selected_chunks, self.chunks, resume=self.resume)
            self.audit.close()
            if self.settings.record_replay:
                try:
                    save_replay(self.audit.directory/"session.snreplay", self.document, self.machine, self.settings, self.audit.events_path, self.plan, state_path=self.audit.state_path)
                except OSError as exc:
                    self.replay_warning = str(exc)
            self.success.emit(self.plan)
        except Exception as exc:
            self.cancelled = isinstance(exc, Cancelled)
            if self.audit:
                try:
                    if not getattr(exc, "_sn_slicer_logged", False):
                        self.audit.failure(exc)
                    self.audit.close()
                except (OSError, sqlite3.Error):
                    pass
                if self.settings.record_replay:
                    try:
                        save_replay(self.audit.directory/"partial.snreplay", self.document, self.machine, self.settings, self.audit.events_path, state_path=self.audit.state_path)
                    except Exception:
                        pass
            self.failure.emit(str(exc), str(self.audit.directory) if self.audit else "")


class SupportCheckWorker(SliceWorker):
    operation = "Support verification"
    checked = QtCore.Signal(object)

    def run(self):
        from .support import verify_program_support
        try:
            self.audit = Audit(self.settings, callback=self.event_queue.put, background=True, callback_mode="display")
            if self.cancel_requested:
                self.audit.cancel.set()
            # Install the same self-contained input state as a planning run.
            Planner(self.document, self.machine, self.settings, self.audit)
            report = verify_program_support(self.program, self.settings, self.audit, self.document.mesh)
            self.program.stats['deposition_support'] = report
            if not report['checked']:
                self.program.complete = False
            self.plan = self.program
            self.audit.close()
            self.checked.emit(report)
        except Exception as exc:
            self.cancelled = isinstance(exc, Cancelled)
            if self.audit:
                try:
                    self.audit.failure(exc)
                    self.audit.close()
                except (OSError,sqlite3.Error):pass
            self.failure.emit(str(exc), str(self.audit.directory) if self.audit else '')


class ChunkAnalysisWorker(SliceWorker):
    operation = "Chunk analysis"
    analyzed = QtCore.Signal(object, object)
    manual_plane = None

    def run(self):
        try:
            self.audit = Audit(self.settings, callback=self.event_queue.put, background=True, callback_mode="display")
            if self.cancel_requested: self.audit.cancel.set()
            Planner(self.document, self.machine, self.settings, self.audit)
            with self.audit.scope(evaluation="chunk_test_analysis"):
                chunks = plane_test_chunks(self.document.mesh, *self.manual_plane, self.settings, self.audit) if self.manual_plane else decompose(self.document.mesh, self.settings, self.audit)
                self.audit.set_state("chunks", [{"id": c.id, "parent": c.parent, "frame": c.to_part, "support": c.support_points, "vertices": c.mesh.vertices, "faces": c.mesh.faces} for c in chunks])
                report = certify_chunks(chunks, self.document.mesh, self.settings, self.audit)
            self.audit.close()
            self.analyzed.emit(chunks, report)
        except Exception as exc:
            self.cancelled = isinstance(exc, Cancelled)
            if self.audit:
                if not getattr(exc, "_sn_slicer_logged", False): self.audit.failure(exc)
                self.audit.close()
            self.failure.emit(str(exc), str(self.audit.directory) if self.audit else "")


class SnapshotWorker(QtCore.QThread):
    saved = QtCore.Signal(str)
    failed = QtCore.Signal(str)

    def __init__(self, audit, target, interface, parent=None):
        super().__init__(parent)
        self.audit, self.target, self.interface = audit, target, interface

    def run(self):
        try:
            self.saved.emit(str(self.audit.save_snapshot(self.target, self.interface)))
        except Exception as exc:
            self.failed.emit(str(exc))


class Viewport(W.QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        layout = W.QVBoxLayout(self); layout.setContentsMargins(1, 1, 1, 1)
        self.plotter = QtInteractor(self, auto_update=False)
        layout.addWidget(self.plotter.interactor)
        self.plotter.set_background("#f4f7fb", top="#ffffff")
        self.plotter.add_axes(color="#50687d")
        self.plotter.enable_trackball_style()
        self.guides = ViewGuides(self.plotter)
        from .viewport_controls import ViewCube
        self.orientation_widget = ViewCube(self, self.plotter)
        self.plotter.enable_parallel_projection()
        self.plotter.camera.up = (0, 0, 1)
        self.machine = None
        self.kinematics = None
        self.actors = {}
        self.model_actor = None
        self.part_actors = {}
        self.lines = {key: [] for key in COLORS}
        self.paths = PathBatches(self.plotter, COLORS, preserve_history=True, solid_wall_history=True)
        self.parallel_preview = ParallelPreview(self.plotter)
        self.previous = None
        self.environment = True
        self.keep_field_overlays = False
        self.supports_visible = True
        self.component_visibility = {}
        self.scene_visibility = {}
        self.contour_style = ("conventional", "wall")
        self.current_q = None
        self.pending_q = None
        self._last_redraw = 0.
        self.dirty = False
        self._json_location_actors = []

    def set_json_location(self, point, normal=None):
        """Transient highlight of an actually recorded part-space location."""
        self.clear_json_location()
        if point is None or self.kinematics is None:return
        try:
            value = np.asarray(point,dtype=float)
            if value.ndim == 2 and value.shape[1:] == (3,):
                if not len(value) or not np.isfinite(value).all():return
                # A single GPU actor shows *all* selected instruction points.
                # They are overlays, never accepted extrusion.
                actor = self.plotter.add_points(value[:256], color='#ea335d',
                              point_size=11, render_points_as_spheres=True,
                              name='json-multiple-locations', reset_camera=False,
                              render=False)
                self._json_location_actors.append(actor)
                if self.current_q is not None:
                    actor.user_matrix=self.kinematics.forward(self.current_q).frames[self.machine.bed]
                self.dirty=True
                return
            if value.shape != (3,) or not np.isfinite(value).all():return
            n = None if normal is None else np.asarray(normal,dtype=float)
            if n is not None and (n.shape != (3,) or not np.isfinite(n).all()):n=None
            marker = self.plotter.add_mesh(pv.Sphere(radius=.4, center=value),
                                           color='#ea335d',lighting=False,render=False,
                                           reset_camera=False,name='json-location-point')
            self._json_location_actors.append(marker)
            if n is not None and np.linalg.norm(n)>1e-10:
                arrow = self.plotter.add_mesh(pv.Arrow(start=value,direction=n,scale=3.),
                                              color='#15966c',lighting=False,render=False,
                                              reset_camera=False,name='json-location-normal')
                self._json_location_actors.append(arrow)
            if self.current_q is not None:
                bed = self.kinematics.forward(self.current_q).frames[self.machine.bed]
                for actor in self._json_location_actors:actor.user_matrix=bed
            self.dirty=True
        except (ValueError,TypeError,RuntimeError,AttributeError):
            self.clear_json_location()

    def clear_json_location(self):
        for actor in getattr(self,'_json_location_actors',[]):
            try:self.plotter.remove_actor(actor,render=False)
            except (RuntimeError,AttributeError):pass
        self._json_location_actors=[]
        self.dirty=True

    def set_machine(self, machine, q=None, meshes=None):
        # An explicitly saved fatal configuration may not be animatable.
        # Reject its pose before replacing the currently displayed assembly.
        kinematics = Kinematics(machine)
        kinematics.forward(kinematics.home if q is None else q)
        self.clear_json_location()
        for actor in self.actors.values():
            self.plotter.remove_actor(actor, render=False)
        self.actors = {}
        self.machine = machine; self.kinematics = kinematics
        for component in machine.components:
            if meshes and component.name in meshes:
                value = meshes[component.name]
                mesh = pv.PolyData(value["vertices"], np.column_stack((np.full(len(value["faces"]), 3), value["faces"])).ravel())
            else:
                mesh = geometry_mesh(component.geometry)
            if mesh is None:
                continue
            actor = self.plotter.add_mesh(mesh if isinstance(mesh, pv.PolyData) else polydata(mesh), color=component.color, opacity=0.6 if component.name == machine.bed else 0.8, smooth_shading=True, name="component-"+component.name, reset_camera=False, render=False)
            actor.visibility = self.environment
            self.actors[component.name] = actor
        self.guides.set_bed(geometry_mesh(next(c for c in machine.components if c.name == machine.bed).geometry))
        self.update_joints(self.kinematics.home if q is None else q)

    def update_joints(self, q):
        if self.kinematics is None:
            return
        self.current_q = np.asarray(q)
        pose = self.kinematics.forward(q)
        for name, actor in self.actors.items():
            actor.user_matrix = pose.frames[name]
        bed = pose.frames[self.machine.bed]
        self.guides.update(bed)
        if self.model_actor is not None:
            self.model_actor.user_matrix = bed
        for actor in self.part_actors.values():
            actor.user_matrix = bed
        for actor in self._json_location_actors:
            actor.user_matrix = bed
        self.dirty = True

    def set_model(self, mesh):
        if self.model_actor:
            self.plotter.remove_actor(self.model_actor, render=False)
        self.model_actor = self.plotter.add_mesh(polydata(mesh), color="#668ca8", opacity=0.38, show_edges=False, smooth_shading=False, name="model", reset_camera=False, render=False)
        self.guides.set_model(mesh)
        self.clear_paths()
        if self.current_q is not None:
            self.update_joints(self.current_q)
        self.plotter.view_isometric()
        self.fit_model(mesh)

    def fit_model(self, mesh=None):
        if mesh is not None:
            points = np.asarray(mesh.vertices)
            if self.current_q is not None and self.kinematics is not None:
                points = transform_points(self.kinematics.forward(self.current_q).frames[self.machine.bed], points)
            bounds = np.array([points.min(axis=0), points.max(axis=0)])
            center = bounds.mean(axis=0)
            radius = max(float(np.linalg.norm(bounds[1]-bounds[0])), 20)*1.5
            self.plotter.camera.parallel_scale = max(float(np.linalg.norm(bounds[1]-bounds[0]))*.65, 1.)
            self.plotter.camera_position = [center+np.array([radius, -radius, radius*.75]), center, (0, 0, 1)]
        else:
            self.plotter.reset_camera()
        self.plotter.render()

    def clear_paths(self):
        self.paths.clear()
        self.clear_overlays()
        self.lines = {key: [] for key in COLORS}
        self.previous = None
        self.pending_q = None
        self.dirty = True

    def clear_overlays(self):
        self.parallel_preview.clear()
        for actor in self.part_actors.values():
            self.plotter.remove_actor(actor, render=False)
        self.part_actors = {}

    def set_environment(self, visible):
        self.environment = visible
        self.dirty = True
        self.redraw()

    def apply_visibility(self):
        for name, actor in self.actors.items():
            actor.visibility = self.environment and self.component_visibility.get(name, True)
        if self.model_actor is not None:
            self.model_actor.visibility = self.scene_visibility.get("model", True)
        for name, actor in self.part_actors.items():
            key = "substrate" if name.startswith("substrate-") else name
            visible = self.scene_visibility.get(key, True)
            if key in ("proposed-supports", "unsupported-surface", "unsupported"):
                visible = visible and self.supports_visible
            if key == "contour":
                visible = visible and self.paths.visible(*self.contour_style)
            actor.visibility = visible

    def ingest(self, event, render_visual=True, preserve_overlays=False):
        if event.get("stage") == "run":
            settings = event.get("data", {}).get("settings", {})
            if "line_width" in settings and "layer_height" in settings:
                self.paths.set_dimensions(settings["line_width"], settings["layer_height"])
        visual = event.get("visual", {})
        worker = visual.get("parallel_preparation")
        if worker is not None:
            if render_visual:
                self.parallel_preview.ingest(worker)
                self.dirty = True
            return
        if event.get("stage") in ("failure", "complete") and self.parallel_preview.tracks:
            self.parallel_preview.clear()
            self.dirty = True
        instruction = visual.get("instruction")
        indexed_completion = event.get('stage') == 'chunk_complete' and event.get('data', {}).get('already_indexed')
        if instruction and not indexed_completion and not event_blocks(event):
            point = np.asarray(instruction["point"])
            if self.previous is not None and np.linalg.norm(point-self.previous) > 1e-7:
                key = self.paths.motion_mode(instruction, interpolated_motion(event))
                self.paths.append(key, self.previous, point, instruction.get("role", ""), instruction["kind"],
                                  instruction.get("normal", (0., 0., 1.)))
            self.previous = point
            self.pending_q = instruction["joints"]
            self.dirty = True
        if not render_visual and event.get('stage') != 'support_proposal':
            return
        if 'unsupported_points' in visual and len(visual['unsupported_points']):
            self.part_actors['unsupported'] = self.plotter.add_points(np.asarray(visual['unsupported_points']), color='#d12938',
                point_size=9, name='unsupported', reset_camera=False, render=False)
            self.part_actors['unsupported'].visibility = self.supports_visible
        if 'support_proposal' in visual:
            data = visual['support_proposal']
            if len(data['faces']):
                mesh = pv.PolyData(np.asarray(data['vertices']), np.column_stack((np.full(len(data['faces']), 3), data['faces'])).ravel())
                self.part_actors['proposed-supports'] = self.plotter.add_mesh(mesh, color='#307fca', opacity=.7, name='proposed-supports', reset_camera=False, render=False)
            surface = visual.get('unsupported_surface')
            if surface is not None and len(surface['faces']):
                mesh = pv.PolyData(np.asarray(surface['vertices']), np.column_stack((np.full(len(surface['faces']), 3), surface['faces'])).ravel())
                self.part_actors['unsupported-surface'] = self.plotter.add_mesh(mesh, color='#d47812', opacity=.85, name='unsupported-surface', reset_camera=False, render=False)
            for name in ('proposed-supports', 'unsupported-surface'):
                if name in self.part_actors:
                    self.part_actors[name].visibility = self.supports_visible
        if event.get("stage") == "classify" and not self.keep_field_overlays and not preserve_overlays:
            for name in ("field", "deformed", "chunk", "support"):
                actor = self.part_actors.pop(name, None)
                if actor is not None: self.plotter.remove_actor(actor, render=False)
        if "joints" in visual and len(visual["joints"]) == len(self.machine.axes):
            self.pending_q = visual["joints"]
        if "contour" in visual:
            points = np.asarray(visual["contour"])
            if len(points) >= 2:
                self.part_actors["contour"] = self.plotter.add_mesh(pv.lines_from_points(points), color=COLORS.get(visual.get("mode"), "#ffffff"), line_width=4, name="active-contour", reset_camera=False, render=False)
                group = visual.get("role")
                self.contour_style = (visual.get("mode", "conventional"), group if group in ("solid", "infill") else "wall")
        if "substrate" in visual:
            data = visual["substrate"]
            mesh = pv.PolyData(np.asarray(data["vertices"]), np.column_stack((np.full(len(data["faces"]), 3), data["faces"])).ravel())
            name = "substrate-"+visual["chunk"]
            self.part_actors[name] = self.plotter.add_mesh(mesh, color="#9ca6b4", opacity=.35, name=name, reset_camera=False, render=False)
        if "support" in visual and len(visual["support"]):
            self.part_actors["support"] = self.plotter.add_points(np.asarray(visual["support"]), color="#d28cff", point_size=8, name="support", reset_camera=False, render=False)
        if "field_points" in visual:
            points, vectors = np.asarray(visual["field_points"]), np.asarray(visual["field_vectors"])
            matrix = np.asarray(event.get("context", {}).get("chunk_frame", np.eye(4)))
            points = transform_points(matrix, points); vectors = vectors @ matrix[:3, :3].T
            stride = max(1, len(points)//200)
            # Field events are emitted in chunk-local coordinates; planner adds
            # the active chunk frame in context before display when available.
            self.part_actors["field"] = self.plotter.add_arrows(points[::stride], vectors[::stride], mag=2, color="#ce91ef", name="field", reset_camera=False, render=False)
        if "deformed_mesh" in visual:
            data = visual["deformed_mesh"]
            matrix = np.asarray(event.get("context", {}).get("chunk_frame", np.eye(4)))
            points = transform_points(matrix, np.asarray(data["vertices"]))
            mesh = pv.PolyData(points, np.column_stack((np.full(len(data["faces"]), 3), data["faces"])).ravel())
            self.part_actors["deformed"] = self.plotter.add_mesh(mesh, color="#ce91ef", style="wireframe", opacity=.18, name="deformed-domain", reset_camera=False, render=False)
        if "mesh" in visual and event.get("stage") == "chunk":
            data = visual["mesh"]
            mesh = pv.PolyData(np.asarray(data["vertices"]), np.column_stack((np.full(len(data["faces"]), 3), data["faces"])).ravel())
            self.part_actors["chunk"] = self.plotter.add_mesh(mesh, color="#ae90db", style="wireframe", opacity=.35, name="chunk-highlight", reset_camera=False, render=False)
        self.dirty = True

    def redraw(self):
        if not self.dirty:
            return
        if self.pending_q is not None:
            self.update_joints(self.pending_q); self.pending_q = None
        bed = self.kinematics.forward(self.current_q).frames[self.machine.bed] if self.current_q is not None else None
        self.parallel_preview.redraw(bed, time.monotonic(), self.scene_visibility.get("workers", True))
        self.apply_visibility()
        self.paths.flush(bed)
        self.lines = self.paths.counts()
        if self.current_q is not None:
            self.update_joints(self.current_q)
        self.plotter.render()
        self.dirty = False
        self._last_redraw = time.monotonic()


class MainWindow(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sn Slicer · Multi-axis slicer")
        self.setMinimumSize(480, 320)
        self.setStyleSheet("")
        self.machine, self.settings = default_machine(), Settings()
        from .preferences import load_user_settings, sidebar_preferences
        from .sidebar_controls import SidebarControls
        self.sidebar_preferences = sidebar_preferences()
        preferences_error = None
        try:
            self.settings = load_user_settings(self.sidebar_preferences)
        except (TypeError, ValueError) as exc:
            preferences_error = str(exc)
        self.document = self.plan = self.worker = self.last_audit = None
        self.last_session = None
        self._session_finished = False
        self._disable_live_slicing_vis = False
        self.events = EventSpool()
        self.replay_events = self.events
        self.replay_index = 0
        self.replay_time, self.playing = 0., False
        self._closing = False
        self._seeking = None
        self._replay_overlays = None
        self._indexed_view = False
        self._snapshot_thread = None
        self._snapshot_reader = None
        self._compact_dock = False
        self._display_position = None
        self._json_inspector = None
        os.environ['SN_SLICER_GPU'] = getattr(self.settings, 'gpu_mode', 'auto')
        self.actions = {}
        # Keep explicit, correctly typed Python wrappers for native menus.
        # After OpenGL surface teardown, an implicit addMenu(text) was observed
        # returning a recycled QOffscreenSurface wrapper during regression.
        self._menus = []
        self._menu_bar = W.QMenuBar(self)
        self.setMenuBar(self._menu_bar)
        self.build_menus()

        central = W.QWidget(); self.setCentralWidget(central)
        root = W.QVBoxLayout(central); root.setContentsMargins(8, 5, 8, 5); root.setSpacing(5)
        top = W.QHBoxLayout()
        self.progress_label = W.QLabel("Ready"); self.progress_label.setObjectName("muted"); top.addWidget(self.progress_label, 1)
        self.slice_button = W.QPushButton("Slice object"); self.slice_button.setObjectName("primary"); self.slice_button.clicked.connect(self.start_slice); self.slice_button.setEnabled(False); top.addWidget(self.slice_button)
        self.pause_button = W.QPushButton("Pause"); self.pause_button.clicked.connect(self.pause_slice); self.pause_button.setEnabled(False); top.addWidget(self.pause_button)
        self.cancel_button = W.QPushButton("Cancel"); self.cancel_button.clicked.connect(self.cancel_slice); self.cancel_button.setEnabled(False); top.addWidget(self.cancel_button)
        root.addLayout(top)
        self.viewport = Viewport(); self.viewport.setMinimumSize(100, 100); root.addWidget(self.viewport, 1)
        legend = W.QHBoxLayout()
        for name, key in (("Conventional", "conventional"), ("Rotary", "rotary"),
                          ("Interpolated", "interpolated"), ("Travel", "transition"),
                          ("Fallback", "planar_fallback")):
            color = COLORS[key]
            label = W.QLabel("● "+name); label.setStyleSheet(f"color: {color}; font-size: 9pt"); legend.addWidget(label)
        legend.addStretch(); root.addLayout(legend)
        playback = W.QHBoxLayout()
        self.play_button = W.QPushButton("Play replay"); self.play_button.clicked.connect(self.toggle_play); self.play_button.setEnabled(False)
        self.timeline = W.QSlider(QtCore.Qt.Orientation.Horizontal); self.timeline.setRange(0, 0); self.timeline.sliderReleased.connect(self.seek_replay)
        self.timeline.actionTriggered.connect(self.timeline_action)
        self.speed = W.QComboBox(); self.speed.addItems(["-16×", "-4×", "-1×", "0.5×", "1×", "2×", "4×", "16×"]); self.speed.setCurrentText("1×")
        self.speed.setToolTip("Playback speed. Negative values play in reverse.")
        playback.addWidget(self.play_button); playback.addWidget(self.timeline, 1); playback.addWidget(self.speed); root.addLayout(playback)
        self.progress = W.QProgressBar(); self.progress.setTextVisible(False); self.progress.setRange(0, 1); self.progress.setValue(0); self.progress.setMaximumHeight(3); root.addWidget(self.progress)

        self.setup_dock = W.QDockWidget("Build summary", self); self.setup_dock.setObjectName("build-summary")
        summary = W.QWidget(); sidebar = W.QVBoxLayout(summary)
        self.model_label = W.QLabel("No object loaded"); self.model_label.setWordWrap(True); sidebar.addWidget(self.model_label)
        self.model_details = W.QLabel(""); self.model_details.setWordWrap(True); self.model_details.setObjectName("muted"); sidebar.addWidget(self.model_details)
        sidebar.addWidget(W.QLabel("MACHINE"))
        self.machine_label = W.QLabel(); self.machine_label.setWordWrap(True); sidebar.addWidget(self.machine_label)

        self.settings_label = W.QLabel(); self.settings_label.setWordWrap(True); self.settings_label.hide()
        self.sidebar_controls = SidebarControls(self); sidebar.addWidget(self.sidebar_controls); sidebar.addStretch()
        scroller = W.QScrollArea(); scroller.setWidgetResizable(True); scroller.setWidget(summary); scroller.setMinimumSize(150, 80)
        self.setup_dock.setWidget(scroller); self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.setup_dock)

        self.log_dock = W.QDockWidget("Evaluations and state", self); self.log_dock.setObjectName("evaluations")
        panel = W.QWidget(); right = W.QVBoxLayout(panel); right.setContentsMargins(5, 5, 5, 5)
        self.stage_label = W.QLabel("Waiting for a model"); self.stage_label.setWordWrap(True); self.stage_label.setMaximumHeight(65); right.addWidget(self.stage_label)
        self.stats_label = W.QLabel("0 instructions"); self.stats_label.setWordWrap(True); self.stats_label.setObjectName("muted"); right.addWidget(self.stats_label)
        json_buttons = W.QHBoxLayout()
        inspect_json = W.QPushButton('Visualize selected JSON…')
        inspect_json.setToolTip('Ctrl/Shift-select multiple instructions or events in the table to display all of their recorded geometry together')
        inspect_json.clicked.connect(self.visualize_recorded_json)
        json_buttons.addWidget(inspect_json,1)
        load_failure = W.QPushButton('Open failure JSON…')
        load_failure.clicked.connect(self.open_failure_json)
        json_buttons.addWidget(load_failure)
        right.addLayout(json_buttons)
        inspector = W.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.log = W.QTableView(); self.log_model = EventTableModel(self.events, self); self.log.setModel(self.log_model)
        self.log.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows); self.log.setSelectionMode(W.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.log.setWordWrap(False); self.log.verticalHeader().hide(); self.log.verticalHeader().setDefaultSectionSize(24)
        self.log.horizontalHeader().setStretchLastSection(True); self.log.setColumnWidth(0, 105)
        self.log.setMinimumSize(0, 50); self.log.selectionModel().currentRowChanged.connect(self.inspect_event)
        self.log.doubleClicked.connect(lambda _index: self.visualize_recorded_json())
        inspector.addWidget(self.log)
        self.details = W.QPlainTextEdit(); self.details.setReadOnly(True); self.details.setMinimumSize(0, 40); self.details.setPlaceholderText("Select an evaluation…")
        inspector.addWidget(self.details); inspector.setSizes([280, 160]); right.addWidget(inspector, 1)
        self.log_location = W.QLabel("Full state: runs/<session>/session.snlog"); self.log_location.setWordWrap(True); self.log_location.setObjectName("muted"); self.log_location.setMaximumHeight(50); right.addWidget(self.log_location)
        self.log_dock.setWidget(panel); self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.log_dock)
        self.visibility_dock = W.QDockWidget("Visibility", self)
        self.visibility_dock.setObjectName("scene-visibility")
        self.visibility_tree = W.QTreeWidget()
        self.visibility_tree.setColumnCount(2)
        self.visibility_tree.setHeaderHidden(True)
        self.visibility_tree.header().setSectionResizeMode(0, W.QHeaderView.ResizeMode.Stretch)
        self.visibility_tree.header().setSectionResizeMode(1, W.QHeaderView.ResizeMode.ResizeToContents)
        self.visibility_tree.itemChanged.connect(self.visibility_changed)
        self.visibility_tree.itemClicked.connect(self.visibility_eye_clicked)
        self.visibility_dock.setWidget(self.visibility_tree)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.visibility_dock)
        self.view_menu.addAction(self.visibility_dock.toggleViewAction())
        self.visibility_dock.hide()
        self.view_menu.addAction(self.setup_dock.toggleViewAction()); self.view_menu.addAction(self.log_dock.toggleViewAction())
        self.resizeDocks([self.setup_dock, self.log_dock], [200, 320], QtCore.Qt.Orientation.Horizontal)
        self.setDockOptions(W.QMainWindow.DockOption.AllowTabbedDocks | W.QMainWindow.DockOption.AllowNestedDocks | W.QMainWindow.DockOption.AnimatedDocks)
        self.restore_sidebar_visibility()
        self.statusBar().showMessage("Ready" if preferences_error is None else
                                     f"Could not load sidebar settings: {preferences_error}")
        self.viewport.set_machine(self.machine); self.update_labels()
        fit_window(self, (1280, 800))
        if self.screen().availableGeometry().width() < 1150: self.setup_dock.hide()
        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self.tick); self.timer.start(33)
        self.setAcceptDrops(True)

    def action(self, menu, text, callback, shortcut=None, checkable=False, checked=False):
        action = QtGui.QAction(text, self); action.setCheckable(checkable)
        if checkable: action.setChecked(checked)
        if shortcut: action.setShortcut(shortcut)
        (action.toggled if checkable else action.triggered).connect(callback); menu.addAction(action); self.actions[text] = action
        return action

    def add_menu(self, parent, title):
        menu = W.QMenu(title, parent)
        parent.addMenu(menu)
        self._menus.append(menu)
        return menu

    def build_menus(self):
        file = self.add_menu(self._menu_bar, "&File")
        self.open_button = self.action(file, "Open 3D object…", self.open_model, "Ctrl+O")
        examples = self.add_menu(file, "Examples")
        self.sample_actions = []
        for label, kind in [("Overhanging blocks", "mushroom"), ("Thick hook", "hook"), ("Cylinder", "cylinder"), ("Cube", "cube")]:
            self.sample_actions.append(self.action(examples, label, lambda checked=False, k=kind: self.load_sample(k)))
        units_menu = self.add_menu(file, "Input units")
        self.units = W.QComboBox(self); self.units.addItems(["mm", "in", "m"]); self.units.hide()
        units_group = QtGui.QActionGroup(self)
        for index, label in enumerate(("Millimetres", "Inches", "Metres")):
            a = self.action(units_menu, label, lambda checked=False, i=index: self.units.setCurrentIndex(i), checkable=True, checked=index==0); units_group.addAction(a)
        file.addSeparator()
        self.load_profile_button = self.action(file, "Load machine profile…", self.load_profile)
        self.save_profile_button = self.action(file, "Save machine profile…", self.save_profile)
        self.action(file, "Load slicing settings…", self.load_settings)
        self.action(file, "Save slicing settings…", self.save_settings)
        file.addSeparator()
        self.load_replay_button = self.action(file, "Open replay…", self.open_replay)
        self.save_replay_button = self.action(file, "Save replay…", self.save_current_replay); self.save_replay_button.setEnabled(False)
        self.action(file, "Open full-state log…", self.open_state_log)
        self.action(file, "Save full-state log…", self.save_state_log, "Ctrl+Shift+S")
        file.addSeparator()
        self.export_button = self.action(file, "Export printer program…", self.export_plan, "Ctrl+E"); self.export_button.setEnabled(False)
        self.action(file, "Exit", self.close, "Alt+F4")
        settings = self.add_menu(self._menu_bar, "&Settings")
        self.settings_button = self.action(settings, "Slicing and diagnostics…", self.edit_settings, "Ctrl+,")
        self.machine_button = self.action(settings, "Axes…", self.edit_machine, "Ctrl+M")
        slicing = self.add_menu(self._menu_bar, "&Slicing")
        self.start_action = self.action(slicing, "Slice object", self.start_slice, "Ctrl+Return"); self.start_action.setEnabled(False)
        self.pause_action = self.action(slicing, "Pause / resume", self.pause_slice, "Space"); self.pause_action.setEnabled(False)
        self.cancel_action = self.action(slicing, "Cancel", self.cancel_slice, "Escape"); self.cancel_action.setEnabled(False)
        self.resume_file_action = self.action(slicing, "Resume from saved file…", self.resume_saved_slice)
        self.action(slicing, "Start new slice from replay instruction…", self.start_from_replay_instruction)
        slicing.addSeparator()
        self.chunk_test_action = self.action(slicing, "Analyze independent chunks for testing…", self.analyze_chunks)
        self.chunk_test_action.setEnabled(False)
        self.custom_test_action = self.action(slicing, "Custom region test…", self.custom_region_test)
        self.custom_test_action.setEnabled(False)
        simulation = self.add_menu(self._menu_bar, "Si&mulation")
        self.action(simulation, "Simulate current printer program…", self.simulate_current_program)
        self.action(simulation, "Open printer program and simulate…", self.simulate_saved_program)
        self.verify_support_action = self.action(simulation, 'Verify saved program support…', self.verify_saved_support)
        self.view_menu = self.add_menu(self._menu_bar, "&View")
        notices = QtGui.QAction("Build notifications…", self)
        self.view_menu.addAction(notices)
        self.notifications = BuildNotifications(self, notices)
        self.environment_toggle = self.action(self.view_menu, "Printer environment", lambda visible: self.viewport.set_environment(visible), checkable=True, checked=True)
        self.visual_toggle = self.action(self.view_menu, "Live slicing visualization", self.toggle_visual, checkable=True, checked=True)
        self.action(self.view_menu, 'Object dimensions', lambda checked: self.viewport.guides.set_visible('dimensions', checked), checkable=True, checked=True)
        self.action(self.view_menu, 'Numerical axes and grid', lambda checked: self.viewport.guides.set_visible('axes', checked), checkable=True, checked=True)
        self.action(self.view_menu, 'Orthographic projection', self.set_projection, checkable=True, checked=True)
        cameras = self.add_menu(self.view_menu, 'Standard views')
        for label, method in [('Top', 'view_xy'), ('Front', 'view_xz'), ('Right', 'view_yz'), ('Isometric', 'view_isometric')]:
            self.action(cameras, label, lambda checked=False, name=method: getattr(self.viewport.plotter, name)())
        self.action(self.view_menu, 'Support proposal', self.toggle_support_proposal, checkable=True, checked=True)
        path_menu = self.add_menu(self.view_menu, "Toolpath display")
        for group, label in PATH_LAYERS:
            self.action(path_menu, label, lambda checked, g=group: self.set_path_visibility(g, checked), checkable=True, checked=group != "transition")
        self.action(self.view_menu, "Keep field overlays during deposition", self.set_field_overlays, checkable=True, checked=False)
        self.fit_button = self.action(self.view_menu, "Fit object", lambda: self.viewport.fit_model(self.document.mesh if self.document else None), "F")
        self.action(self.view_menu, "Clear displayed history", self.clear_display)
        help_menu = self.add_menu(self._menu_bar, "&Help")
        self.action(help_menu, "User manual", self.open_manual)
        self.action(help_menu, "Core algorithm change log", self.open_algorithm_changes)
        self.action(help_menu, "Chunk finding and classification",
                    lambda: self.open_help_document("CHUNK_CLASSIFICATION.md", "Chunk finding and classification"))
        self.action(help_menu, "About Sn Slicer", lambda: W.QMessageBox.information(self, "Sn Slicer", f"Sn Slicer {__version__}\nHybrid multi-axis research slicer\nFull-state logs use SQLite, JSON and compressed NumPy arrays."))

    def open_manual(self):
        self.open_help_document("USER_MANUAL.md", "User manual")

    def open_algorithm_changes(self):
        self.open_help_document("CORE_ALGORITHM_CHANGES.md", "Core algorithm change log")

    def open_help_document(self, filename, title):
        from .windowing import ResponsiveDialog
        dialog = ResponsiveDialog(self); dialog.setWindowTitle(title); dialog.resize(850, 650)
        layout = W.QVBoxLayout(dialog); browser = W.QTextBrowser(); browser.setOpenExternalLinks(True)
        package = Path(__file__).resolve().parent
        directory = package/"_help"
        if not directory.is_dir():
            directory = package.parent/"docs"
        browser.setMarkdown(display_text((directory/filename).read_text(encoding="utf-8")))
        layout.addWidget(browser); dialog.exec()

    def update_labels(self):
        if hasattr(self, "sidebar_controls"): self.sidebar_controls.sync()
        self.machine_label.setText(f"{self.machine.name}\n{len(self.machine.axes)} axes · {len(self.machine.components)} components")
        fill = "Hollow shell" if self.settings.hollow else f"{self.settings.infill:.0%} infill"
        if self.settings.hollow and self.settings.hollow_thickness is not None:
            fill = f"{self.settings.hollow_thickness:g} mm hollow shell"
        self.settings_label.setText(f"{self.settings.layer_height:g} mm layers · {self.settings.walls} walls\n{fill} · {self.settings.backend}\nIntent: {self.settings.intent} · Rotary preferred")
        self.refresh_visibility_tree()

    def refresh_visibility_tree(self):
        tree = self.visibility_tree
        tree.blockSignals(True)
        tree.clear()
        groups = (("Toolpaths", "path", PATH_LAYERS, self.viewport.paths.visibility),
                  ("Machine components", "component", [(c.name, c.name) for c in self.machine.components],
                   self.viewport.component_visibility),
                  ("Model and overlays", "scene", SCENE_LAYERS, self.viewport.scene_visibility))
        for title, kind, entries, values in groups:
            parent = W.QTreeWidgetItem(tree, [title])
            for key, label in entries:
                visible = values.get(key, True)
                item = W.QTreeWidgetItem(parent, [label])
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, (kind, key))
                item.setCheckState(0, QtCore.Qt.CheckState.Checked if visible else QtCore.Qt.CheckState.Unchecked)
                item.setText(1, "👁" if visible else "⊘")
                item.setToolTip(1, "Toggle visibility")
        tree.expandAll()
        tree.blockSignals(False)

    def save_sidebar_preference(self, key, value):
        self.sidebar_preferences.setValue(key, json.dumps(value))
        self.sidebar_preferences.sync()
        if self.sidebar_preferences.status() != QtCore.QSettings.Status.NoError:
            self.statusBar().showMessage("Could not save sidebar preferences")

    def restore_sidebar_visibility(self):
        try:
            saved = json.loads(self.sidebar_preferences.value("visibility", "{}", type=str))
            if not isinstance(saved, dict):
                return
        except (TypeError, ValueError):
            return
        for key, target in (("component", self.viewport.component_visibility), ("scene", self.viewport.scene_visibility)):
            values = saved.get(key)
            if isinstance(values, dict):
                target.update({name: visible for name, visible in values.items() if isinstance(visible, bool)})
        paths = saved.get("path")
        if isinstance(paths, dict):
            for name, label in PATH_LAYERS:
                if isinstance(paths.get(name), bool):
                    action = self.actions[label]
                    with QtCore.QSignalBlocker(action):
                        action.setChecked(paths[name])
                    self.viewport.paths.set_visible(name, paths[name])

    def save_sidebar_visibility(self):
        self.save_sidebar_preference("visibility", {
            "path": self.viewport.paths.visibility,
            "component": self.viewport.component_visibility,
            "scene": self.viewport.scene_visibility,
        })

    def visibility_changed(self, item, column):
        key = item.data(column, QtCore.Qt.ItemDataRole.UserRole)
        if key is None:
            return
        kind, name = key
        visible = item.checkState(column) == QtCore.Qt.CheckState.Checked
        item.setText(1, "👁" if visible else "⊘")
        if kind == "path":
            action = self.actions[dict(PATH_LAYERS)[name]]
            blocker = QtCore.QSignalBlocker(action)
            action.setChecked(visible)
            self.viewport.paths.set_visible(name, visible)
        elif kind == "component":
            self.viewport.component_visibility[name] = visible
        else:
            self.viewport.scene_visibility[name] = visible
        self.save_sidebar_visibility()
        self.viewport.dirty = True
        self.viewport.redraw()

    def visibility_eye_clicked(self, item, column):
        if column == 1 and item.data(0, QtCore.Qt.ItemDataRole.UserRole) is not None:
            visible = item.checkState(0) == QtCore.Qt.CheckState.Checked
            item.setCheckState(0, QtCore.Qt.CheckState.Unchecked if visible else QtCore.Qt.CheckState.Checked)

    def set_projection(self, orthographic):
        if orthographic:
            self.viewport.plotter.enable_parallel_projection()
        else:
            self.viewport.plotter.disable_parallel_projection()
        self.viewport.plotter.render()

    def toggle_support_proposal(self, visible):
        self.viewport.supports_visible = visible
        self.viewport.dirty = True
        self.viewport.redraw()

    def set_path_visibility(self, group, visible):
        self.viewport.paths.set_visible(group, visible)
        self.save_sidebar_visibility()
        self.refresh_visibility_tree()
        self.viewport.dirty = True; self.viewport.redraw()

    def set_field_overlays(self, visible):
        self.viewport.keep_field_overlays = visible
        if not visible:
            for key in ("field", "deformed", "chunk", "support"):
                actor = self.viewport.part_actors.pop(key, None)
                if actor is not None: self.viewport.plotter.remove_actor(actor, render=False)
        self.viewport.dirty = True; self.viewport.redraw()

    def error(self, title, exc):
        show_error(self, title, display_text(exc))

    def reset_history(self, store=None):
        if self._json_inspector is not None:
            self._json_inspector.close()
            self._json_inspector=None
        previous = self.events
        self._session_finished = False
        self._replay_overlays = None
        self._indexed_view = False
        self.events = store if store is not None else EventSpool(directory=self.settings.run_directory)
        self.replay_events = self.events; self.replay_index = 0
        self.log_model.clear(self.events); self.details.clear()
        self._snapshot_reader = None
        previous.close()

    def set_document(self, document, component_meshes=None):
        self.viewport.paths.set_dimensions(self.settings.line_width, self.settings.layer_height)
        if self.worker and not self.worker.isRunning():
            self.worker.deleteLater(); self.worker = None
        self.document = document; self.plan = None; self.playing = False
        self.reset_history()
        self.last_audit = self.last_session = None
        self.export_button.setEnabled(False); self.play_button.setEnabled(False); self.save_replay_button.setEnabled(False)
        self.timeline.setRange(0, 0)
        self.viewport.set_machine(self.machine, meshes=component_meshes); self.viewport.set_model(document.mesh)
        self.model_label.setText(Path(document.source).name)
        sizes = document.mesh.extents
        self.model_details.setText(f"{len(document.mesh.faces):,} triangles\n{sizes[0]:.1f} × {sizes[1]:.1f} × {sizes[2]:.1f} mm\n{document.mesh.volume:,.1f} mm³")
        self.slice_button.setEnabled(True)
        self.start_action.setEnabled(True)
        self.chunk_test_action.setEnabled(True)
        self.custom_test_action.setEnabled(True)
        self.stage_label.setText("Model ready for geometric evaluation")

    def open_model(self, checked=False, path=None, scale_override=None):
        if self.worker and self.worker.isRunning():
            return
        if path is None:
            path, _ = W.QFileDialog.getOpenFileName(self, "Load 3D object", "", MODEL_FILTER)
        if not path:
            return
        try:
            scale = scale_override if scale_override is not None else (1, 25.4, 1000)[self.units.currentIndex()]
            self.set_document(load_document(path, scale))
        except Exception as exc:
            self.error("Model could not be loaded", exc)

    def load_sample(self, kind="mushroom"):
        try:
            mesh = demo_mesh(kind)
            digest = hashlib.sha256(mesh.vertices.tobytes()+mesh.faces.tobytes()).hexdigest()
            self.set_document(Document(mesh, f"Example - {kind}", digest, np.zeros(3)))
        except Exception as exc:
            self.error("Sample failed", exc)

    def edit_machine(self):
        dialog = AxesDialog(self.machine, self)
        dialog.preview.connect(self.viewport.set_machine)
        if dialog.exec():
            self.apply_user_machine(dialog.result_machine)
        else:
            self.redraw_machine()

    def redraw_machine(self):
        try:
            self.viewport.set_machine(self.machine); self.viewport.redraw()
        except Exception as exc:
            self.error("Configuration cannot be animated", exc)
        self.update_labels()

    def apply_user_machine(self, machine):
        self.machine = machine
        self.plan = None
        self.export_button.setEnabled(False)
        try:
            path = save_machine_profile(machine, active_machine_path())
            self.statusBar().showMessage(f"Active machine saved to {path}")
        except (OSError, ValueError) as exc:
            self.error("Active machine could not be saved",
                       f"The machine is active for this session. The previous saved profile will load on restart.\n\n{exc}")
        self.redraw_machine()

    def edit_settings(self):
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec():
            self.settings = dialog.result_settings
            self.sidebar_controls.save()
            self.visual_toggle.setChecked(self.settings.visual_enabled); self.update_labels()
            self.plan = None; self.export_button.setEnabled(False)

    def load_profile(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "Machine profile", "", "JSON (*.json)")
        if path:
            try:
                machine = load_machine(allowed_path(path)); Kinematics(machine)
            except Exception as exc:
                self.error("Invalid profile", exc)
            else:
                self.apply_user_machine(machine)

    def save_profile(self):
        path, _ = W.QFileDialog.getSaveFileName(self, "Save machine profile", "machine.json", "JSON (*.json)")
        if path:
            try:
                save_machine_profile(self.machine, path)
            except Exception as exc:
                self.error("Save failed", exc)

    def set_busy(self, busy):
        # isRunning() can still be false immediately before QThread.start().
        # Keep edits locked throughout the launch window too.
        self._slicing_busy = bool(busy)
        self.sidebar_controls.refresh_access()
        self.resume_file_action.setEnabled(not busy)
        self.verify_support_action.setEnabled(not busy)
        for widget in (self.open_button, self.units, self.machine_button, self.settings_button, self.load_profile_button, self.load_replay_button, *self.sample_actions):
            widget.setEnabled(not busy)
        self.slice_button.setEnabled(not busy and self.document is not None)
        self.start_action.setEnabled(not busy and self.document is not None)
        self.chunk_test_action.setEnabled(not busy and self.document is not None)
        self.custom_test_action.setEnabled(not busy and self.document is not None)
        self.pause_action.setEnabled(busy); self.cancel_action.setEnabled(busy)
        self.pause_button.setEnabled(busy); self.cancel_button.setEnabled(busy)
        self.progress.setRange(0, 0 if busy else 1)
        if not busy:
            self.progress.setValue(1)

    def start_slice(self, checked=False, selected_chunks=None, chunks=None, resume=None):
        if self.document is None or (self.worker and self.worker.isRunning()):
            return
        self.playing = False; self.plan = None; self.reset_history()
        if self.worker:
            self.worker.deleteLater()
        self.viewport.clear_paths(); self.viewport.paths.limit = self.settings.visual_segment_limit
        self.viewport.paths.set_dimensions(self.settings.line_width, self.settings.layer_height)
        self.viewport.set_machine(self.machine, meshes=resume.component_meshes if resume else None); self.log_model.clear()
        self.export_button.setEnabled(False); self.save_replay_button.setEnabled(False); self.play_button.setEnabled(False)
        self.settings.visual_enabled = self.visual_toggle.isChecked()
        worker_settings = self.settings.model_copy(deep=True)
        if self._disable_live_slicing_vis:
            worker_settings.visual_enabled = False
        self.worker = SliceWorker(self.document, self.machine.model_copy(deep=True), worker_settings, self.events, self)
        if resume is None:
            for name in ("fill_layout_version", "layer_section_version", "instruction_shortcut_version",'schedule_version'):
                setattr(self.worker.settings, name, Settings.model_fields[name].default)
        self.worker.resume = resume
        self.worker.selected_chunks, self.worker.chunks = selected_chunks, chunks
        self.worker.success.connect(self.slice_success); self.worker.failure.connect(self.slice_failure)
        self.worker.finished.connect(self.worker_finished)
        self.set_busy(True); self.worker.start()

    def resume_saved_slice(self):
        if self.worker and self.worker.isRunning():
            return
        from .recovery import load_saved_slice

        path, _ = W.QFileDialog.getOpenFileName(self, "Resume slicing from a saved file", self.settings.run_directory,
                                                "Saved Sn Slicer jobs (*.snlog *.snreplay *.fflog *.ffreplay)")
        if not path:
            return
        try:
            saved = load_saved_slice(path)
            repair = saved.failed_edge_retry()
            prompt = ("Resume through this instruction. Indexed material/source-edge checkpoints restore the nearest verified boundary; legacy or unfinished moves may need local verification.")
            default = len(saved.instructions)
            if repair is not None:
                default = len(repair.instructions)
                prompt = (f"The last source edge failed ({repair.failure_code}). Recommended: keep {default:,} completed virtual commands and replan the {repair.discarded_failed_suffix:,} unfinished command(s). The saved file is unchanged. Choose a different count for exact instruction verification. This is virtual slicing, not a physical printer restart.")
            count, accepted = W.QInputDialog.getInt(self, "Choose resume point", prompt,
                default, 0, len(saved.instructions))
            if not accepted:
                return
            resume = repair if repair is not None and count == default else saved.at(count)
            # Keep the current destinations so a full drive can be bypassed.
            destinations = {"run_directory": self.settings.run_directory, "output_directory": self.settings.output_directory}
            self.settings = saved.settings.model_copy(update=destinations)
            self.machine = saved.machine
            self.set_document(saved.document, saved.component_meshes)
            self.update_labels()
            self.start_slice(resume=resume)
        except Exception as exc:
            self.error("Could not resume slicing", exc)

    def start_from_replay_instruction(self):
        """Run a fresh audit from a saved replay's accepted instruction boundary."""
        if self.worker and self.worker.isRunning():
            return
        from .recovery import load_saved_slice
        source=getattr(self,'_loaded_replay_path',None)
        if not source:
            source,_=W.QFileDialog.getOpenFileName(
                self,'Choose replay for a new slice',self.settings.run_directory,
                'Sn Slicer replay (*.snreplay *.ffreplay)')
        if not source:return
        try:
            saved=load_saved_slice(source)
            default=min(len(saved.instructions),max(0,int(getattr(self,'_selected_replay_instruction_count',0))))
            count,accepted=W.QInputDialog.getInt(self,'Start from replay instruction',
                'Number of accepted commands to keep (zero starts from the beginning):',
                default,0,len(saved.instructions))
            if not accepted:return
            resume=saved.at(count)
            destinations={'run_directory':self.settings.run_directory,
                          'output_directory':self.settings.output_directory}
            self.settings=saved.settings.model_copy(update=destinations)
            self.machine=saved.machine
            self.set_document(saved.document,saved.component_meshes)
            self.update_labels()
            self.start_slice(resume=resume)
        except Exception as exc:self.error('Could not start from replay',exc)

    def analyze_chunks(self, checked=False, plane=None):
        if self.document is None or (self.worker and self.worker.isRunning()): return
        self.playing = False; self.plan = None; self.reset_history(); self.viewport.clear_paths()
        self.export_button.setEnabled(False)
        if self.worker: self.worker.deleteLater()
        self.worker = ChunkAnalysisWorker(self.document, self.machine.model_copy(deep=True), self.settings.model_copy(deep=True), self.events, self)
        self.worker.manual_plane = plane
        self.worker.analyzed.connect(self.chunks_ready); self.worker.failure.connect(self.slice_failure)
        self.worker.finished.connect(self.worker_finished)
        self.stage_label.setText("Analyzing chunk boundaries and fixed attachments…")
        self.set_busy(True); self.worker.start()

    def verify_saved_support(self):
        if self.worker and self.worker.isRunning():
            return
        path, _ = W.QFileDialog.getOpenFileName(self, 'Check saved printer instructions', self.settings.output_directory, 'Sn Slicer program (*.snjob *.ffjob)')
        if not path:
            return
        try:
            program = load_program(path)
            document = self.document if self.document and self.document.digest == program.source_sha256 else load_document(program.source)
            if document.digest != program.source_sha256:
                raise ValueError('The source model has changed. Open the original model paired with this program.')
            self.machine = Machine.model_validate(program.machine)
            self.settings = settings_from_saved(program.settings).model_copy(update={
                'run_directory': self.settings.run_directory, 'output_directory': self.settings.output_directory})
            self.set_document(document)
            self.update_labels()
            self.worker = SupportCheckWorker(document, self.machine, self.settings, self.events, self)
            self.worker.program = program
            self.worker.checked.connect(self.support_checked)
            self.worker.failure.connect(self.slice_failure)
            self.worker.finished.connect(self.worker_finished)
            self.set_busy(True)
            self.worker.start()
        except Exception as exc:
            self.error('Support verification failed', exc)

    def support_checked(self, report):
        self.drain_events()
        self.plan = self.worker.plan
        self.export_button.setEnabled(report['checked'])
        if report['checked']:
            self.stage_label.setText('Support verification passed')
        else:
            self.show_stop_reason(report.get('message', f"Verification stopped at instruction {report.get('instruction', '?')}"))
        self.finish_session("Support verification passed" if report["checked"] else "Support verification failed",
                            report.get("message", ""), failed=not report["checked"])

    def custom_region_test(self):
        if self.document is None or (self.worker and self.worker.isRunning()): return
        dialog = PlaneTestDialog(self.document.mesh, self)
        if dialog.exec(): self.analyze_chunks(plane=dialog.plane)

    def chunks_ready(self, chunks, report):
        self.drain_events(); self.finish_session("Chunk analysis finished")
        self.stage_label.setText("Chunk analysis complete · select an eligible chunk to test")
        # Nonmodal: camera navigation remains available while choosing chunks.
        dialog = ChunkTestDialog(chunks, report, self)
        self.chunk_dialog = dialog
        document = self.document
        settings_json = self.settings.model_dump_json()
        def highlight(ids):
            for name in list(self.viewport.part_actors):
                if name.startswith("test-selection-"):
                    self.viewport.plotter.remove_actor(self.viewport.part_actors.pop(name), render=False)
            for chunk in chunks:
                if chunk.id in ids:
                    mesh = chunk.mesh.copy(); mesh.apply_transform(chunk.to_part)
                    name = "test-selection-"+chunk.id
                    self.viewport.part_actors[name] = self.viewport.plotter.add_mesh(polydata(mesh), color="#ffbb66", opacity=.85, name=name, reset_camera=False, render=False)
            self.viewport.dirty = True; self.viewport.redraw()
        def test(ids):
            if self.document is not document or self.settings.model_dump_json() != settings_json:
                self.error("Chunk analysis expired", "The model or settings changed. Analyze the chunks again."); return
            if self.worker and self.worker.isRunning():
                QtCore.QTimer.singleShot(50, lambda: test(ids)); return
            self.start_slice(selected_chunks=ids, chunks=chunks)
        dialog.selection_changed.connect(highlight); dialog.test_requested.connect(test)
        dialog.show()

    def pause_slice(self):
        if self.worker and self.worker.audit:
            if self.worker.audit.pause.is_set():
                self.worker.audit.pause.clear(); self.pause_button.setText("Resume")
                self.stage_label.setText("Pausing at the next planning checkpoint · runtime-safe options can be changed while paused")
            else:
                self.worker.audit.pause.set(); self.pause_button.setText("Pause")
            self.sidebar_controls.refresh_access()

    def cancel_slice(self):
        if self.worker:
            self.worker.cancel_requested = True
            if self.worker.audit:
                self.worker.audit.cancel.set(); self.worker.audit.pause.set()
            self.stage_label.setText("Cancelling at the next geometry checkpoint…")

    @QtCore.Slot(object)
    def slice_success(self, plan):
        self.drain_events()
        self.plan = plan; self.export_button.setEnabled(not plan.preview)
        self.stage_label.setText("Chunk test complete · replay/log only" if plan.preview else "Complete · sliced program saved")
        self.stats_label.setText(f"{plan.stats['instructions']:,} instructions · {plan.stats['chunks']} chunks\n{plan.stats['rotary_segments']:,} rotary segments\n{plan.stats['seconds']/60:.1f} min estimated motion")
        self.finish_session("Chunk test finished" if plan.preview else "Build succeeded",
                            f"{plan.stats['instructions']:,} instructions")
        if plan.stats.get("output_path"):
            saved = f"Saved {plan.stats['output_path']}"
            if self.worker.replay_warning:
                saved += f" · Could not save replay ({self.worker.replay_warning})"
            self.statusBar().showMessage(saved)

    @QtCore.Slot(str, str)
    def slice_failure(self, message, directory):
        self.drain_events()
        self.show_stop_reason(message)
        operation = self.worker.operation
        cancelled = self.worker.cancelled
        self.finish_session(f"{operation} cancelled" if cancelled else f"{operation} failed",
                            message, failed=not cancelled)
        if self.last_audit and self.last_audit.state_path.is_file():
            self.statusBar().showMessage(f"Resume from {self.last_audit.state_path}")
        else:
            self.statusBar().showMessage("Diagnostic files: "+directory)

    def show_stop_reason(self, message):
        message = display_text(message)
        self.stage_label.setText("Stopped · "+message.split(". ", 1)[0])
        self.details.setPlainText(message)

    def finish_session(self, title, detail="", *, failed=False):
        self._session_finished = True
        model = Path(self.worker.document.source).name
        self.notifications.post(title, display_text(f"{model}\n{detail}".rstrip()), failed=failed)
        self.last_audit = self.worker.audit
        self.last_session = (self.worker.document, self.worker.machine, self.worker.settings, self.worker.plan)
        if self.last_audit:
            self.log_location.setText(str(self.last_audit.directory))
            self.save_replay_button.setEnabled(True)
        self.play_button.setEnabled(bool(self.replay_events)); self.timeline.setRange(0, max(0, len(self.replay_events)-1))
        self.timeline.setValue(self.timeline.maximum()); self.replay_index = len(self.replay_events)
        self.viewport.redraw()

    def worker_finished(self):
        finished = self.sender()
        if finished is not None and finished is not self.worker:
            return
        if not self._session_finished:
            self.finish_session(f"{self.worker.operation} finished", "The worker ended without reporting a result.")
        self.set_busy(False); self.pause_button.setText("Pause")
        if self._closing:
            self.close()

    def _display_json_record(self, record):
        from .json_geometry_dialog import RecordedGeometryDialog
        if self._json_inspector is not None:
            self._json_inspector.close()
            self._json_inspector = None
        mesh = self.document.mesh if self.document is not None else None
        self._json_inspector = RecordedGeometryDialog(
            record, mesh, self, focus_callback=self.viewport.set_json_location)
        self._json_inspector.show()

    def visualize_recorded_json(self):
        rows = sorted({index.row() for index in self.log.selectionModel().selectedRows()})
        selection = self.log.currentIndex()
        if not rows and selection.isValid():
            rows = [selection.row()]
        if len(rows)>64:
            self.error('Too many selected events', 'Select at most 64 events for one 3D inspection.')
            return
        records = []
        audit = self.worker.audit if self.worker and self.worker.isRunning() else self.last_audit
        path = getattr(audit, 'state_path', None)
        reader = None
        try:
            if rows and path is not None and path.exists():
                reader = StateReader(path)
            for row in rows:
                record = self.log_model.event(row)
                if reader is not None:
                    try:
                        record = reader.event(record['sequence'])
                    except (IndexError, KeyError, ValueError):
                        pass  # The live display record remains available.
                records.append(record)
        except (IndexError, OSError, sqlite3.Error, ValueError, KeyError) as exc:
            self.error('Cannot load selected records', exc)
            return
        finally:
            if reader is not None:
                reader.close()
        if not records:
            failure = getattr(audit, 'in_memory_failure', None)
            if failure is not None:
                records.append(failure)
        if not records:
            self.open_failure_json()
            return
        try:
            self._display_json_record(records if len(records)>1 else records[0])
        except (ValueError,TypeError,RuntimeError,AttributeError,OSError) as exc:
            self.error('Cannot visualize recorded JSON',exc)

    def open_failure_json(self):
        audit = self.worker.audit if self.worker and self.worker.isRunning() else self.last_audit
        directory = str(getattr(audit,'directory',Path.cwd()))
        path,_ = W.QFileDialog.getOpenFileName(self,'Open a recorded failure / event JSON',
                                               directory,'JSON documents (*.json *.jsonl)')
        if not path:return
        try:
            if Path(path).stat().st_size > 64*1024*1024:
                raise ValueError('This JSON is larger than 64 MB. Open the matching .snlog instead.')
            with open(path,encoding='utf-8') as handle:
                record = json.loads(handle.readline()) if path.endswith('.jsonl') else json.load(handle)
            if not isinstance(record,dict):raise ValueError('Expected a JSON object')
            self._display_json_record(record)
        except (OSError,ValueError,TypeError,RuntimeError) as exc:
            self.error('Cannot open failure JSON',exc)

    def inspect_event(self, current, previous):
        if current.isValid():
            event = self.log_model.event(current.row())
            audit = self.worker.audit if self.worker and self.worker.isRunning() else self.last_audit
            if audit and audit.state_path.exists():
                try:
                    reader = StateReader(audit.state_path)
                    try: event = reader.event(event["sequence"])
                    finally: reader.close()
                except (IndexError, OSError, sqlite3.Error):
                    pass
            text = json.dumps(display_data(json_value(diagnostic_preview(event))), indent=2, ensure_ascii=False)
            self.details.setPlainText(text[:120000]+("\n… Full arrays remain in the state log." if len(text)>120000 else ""))

    def show_event(self, event, replay=False, position=None, add_row=True):
        if add_row and (event["level"] != "DEBUG" or event.get("visual", {}).get("collision")):
            if position is None:
                position = self.events.put(event)
            if position is not None:
                bar = self.log.verticalScrollBar()
                follow = bar.value() >= bar.maximum()-3
                self.log_model.append_position(position)
                if follow: self.log.scrollToBottom()
        if self._indexed_view and not replay:
            return
        stage, data = event['stage'], event.get('data', {})
        # Retain the event spool and status updates, but do not ingest geometry
        # or seek shortcut blocks for live events when explicitly disabled.
        if replay or not self._disable_live_slicing_vis:
            if event.get("visual") or event["stage"] == "failure":
                self.viewport.ingest(event, self.visual_toggle.isChecked())
            if event_blocks(event) or (stage == 'chunk_complete' and not data.get('already_indexed')):
                store = self.replay_events if replay else self.events
                target = self.replay_index if position is None else position
                index = store.replay_view
                _, start, end = index.window(target, self.viewport.paths.limit)
                self.viewport.paths.seek(index, start, end)
                final = event_endpoint(event)
                if final is not None:
                    self.viewport.previous = np.asarray(final['point'])
                    self.viewport.pending_q = final['joints']
                self.viewport.dirty = True
        # A finished worker can still have events waiting for the bounded UI
        # drain. Draw and log them without replacing the final outcome.
        if self._session_finished and not replay:
            return
        if stage == 'chunk_complete':
            self.stats_label.setText(f"{data['instructions']:,} instructions · chunk completed")
        elif stage == 'instruction_cycle':
            self.stats_label.setText(f"{data['start_index']+data['count']:,} instructions")
        # Geometry workers report their own stages in the preview and journal.
        # Their candidate events must not overwrite the owner-thread status
        # (especially the wait immediately following a shortcut commit).
        from .live_status import owner_status
        status = owner_status(event)
        if status is not None:
            self.stage_label.setText(display_text(status[0]))
        if event["stage"] == "instruction":
            index = event.get("data", {}).get("index", 0)
            layer = event.get("context", {}).get("layer", 0)
            self.stats_label.setText(f"{index+1:,} instructions / layer {layer+1}")
            rotating = event.get('data', {}).get('rotating_axes')
            if rotating is not None:
                self.stats_label.setText(self.stats_label.text()+f"\nRotary axes moving · {', '.join(rotating) or 'none'}")
        if status is not None:
            self.progress_label.setText(f"{status[1]} · {event['elapsed']:.1f}s")

    def drain_events(self, limit=250):
        count = 0; deadline = time.perf_counter()+.009
        while count < limit and time.perf_counter() < deadline:
            position = self.events.cursor
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            self.show_event(event, position=position); count += 1
        return count

    def tick(self):
        self.drain_events(200)
        deadline = time.perf_counter()+.009
        if self.playing:
            speed = float(self.speed.currentText().rstrip("×"))
            self.replay_time += .033*speed
            if speed < 0:
                target = max(0, bisect_right(self.replay_events.times, self.replay_time)-1)
                if target != self.replay_index-1:
                    self.restore_replay_view(target, freeze=True)
            else:
                self.viewport.parallel_preview.frozen_at = None
                if self.replay_index+256 < len(self.replay_events) and self.replay_events.times[self.replay_index+256] <= self.replay_time:
                    target = bisect_right(self.replay_events.times, self.replay_time, lo=self.replay_index)-1
                    self.restore_replay_view(target)
                while self.replay_index < len(self.replay_events) and self.replay_events.times[self.replay_index] <= self.replay_time and time.perf_counter() < deadline:
                    self._replay_overlays = None
                    self.show_event(self.replay_events[self.replay_index], replay=True, add_row=False)
                    self.replay_index += 1
            self.timeline.setValue(max(0, self.replay_index-1))
            if (speed > 0 and self.replay_index >= len(self.replay_events)) or (speed < 0 and self.replay_time <= self.replay_events.times[0]):
                self.playing = False; self.play_button.setText("Play replay")
        if self.visual_toggle.isChecked() and time.monotonic()-self.viewport._last_redraw >= 1/30:
            self.viewport.redraw()
        if self.events.cursor < len(self.events) and self.worker and not self.worker.isRunning():
            self.timeline.setRange(0, max(0, len(self.events)-1))

    def toggle_visual(self, visible):
        self._replay_overlays = None
        self.settings.visual_enabled = visible
        if self.worker and self.worker.isRunning() and self.worker.audit:
            self.worker.audit.settings.visual_enabled = visible and not self._disable_live_slicing_vis
        if visible:
            if self.viewport.pending_q is None and self.viewport.current_q is not None:
                self.viewport.pending_q = self.viewport.current_q
            self.viewport.dirty = True
        elif self.viewport.parallel_preview.tracks:
            self.viewport.parallel_preview.clear()
            self.viewport.dirty = True
            self.viewport.redraw()

    def toggle_play(self):
        if not self.replay_events: return
        reverse = self.speed.currentText().startswith("-")
        if not self.playing and reverse and (self.replay_index <= 1 or self.replay_index >= len(self.replay_events)):
            target = len(self.replay_events)-1
            self.restore_replay_view(target, freeze=True)
            self.replay_time = self.replay_events.times[target]
        elif not self.playing and not reverse and self.replay_index >= len(self.replay_events):
            self.restore_replay_view(0)
            self.replay_time = self.replay_events.times[0]
        self.playing = not self.playing
        if self.playing and not reverse:
            self.viewport.parallel_preview.frozen_at = None
        self.play_button.setText("Pause replay" if self.playing else "Play replay")

    def seek_replay(self):
        if not self.replay_events or (self.worker and self.worker.isRunning()): return
        self.playing = False; self.play_button.setText("Play replay")
        target = self.timeline.value()
        self.restore_replay_view(target)
        self.replay_time = self.replay_events.times[target]

    def timeline_action(self, action):
        if action != W.QAbstractSlider.SliderAction.SliderMove.value and not self.timeline.isSliderDown():
            QtCore.QTimer.singleShot(0, self.seek_replay)

    def restore_replay_view(self, target, freeze=False):
        self._indexed_view = True
        store, viewport = self.replay_events, self.viewport
        index = store.replay_view
        command_end, start, end = index.window(target, viewport.paths.limit)
        self._selected_replay_instruction_count=command_end
        viewport.paths.seek(index, start, end)
        overlays = {}
        cutoff = index.latest("classify", target) if not viewport.keep_field_overlays else -1
        failure = index.latest("failure", target)
        for key in index.overlay_keys():
            if key in ("machine", "collision", "failure") or (
                    isinstance(key, tuple) and key[0] == 'worker_start'):
                continue
            position = index.latest(key, target)
            if key in ("rotation_field", "deformation", "chunk", "attachment") and position < cutoff:
                continue
            if isinstance(key, tuple) and key[0] == "worker" and position < failure:
                continue
            if position >= 0:
                overlays[key] = position
        if overlays != self._replay_overlays:
            previous = self._replay_overlays
            if previous is None:
                viewport.clear_overlays()
                previous = {}
            actor_keys = {"classify": ("contour",), "rotation_field": ("field",), "deformation": ("deformed",),
                          "chunk": ("chunk",), "attachment": ("support",), "deposition_support": ("unsupported",),
                          "support_proposal": ("proposed-supports", "unsupported-surface", "unsupported")}
            changed = {key for key in previous.keys() | overlays.keys() if previous.get(key) != overlays.get(key)}
            if changed & {"support_proposal", "deposition_support"}:
                changed.update(("support_proposal", "deposition_support"))
            for key in changed:
                if isinstance(key, tuple) and key[0] == "worker":
                    if key[1] in viewport.parallel_preview.tracks:
                        viewport.parallel_preview.remove(key[1])
                names = ("substrate-"+key[1],) if isinstance(key, tuple) and key[0] == "substrate" else actor_keys.get(key, ())
                for name in names:
                    actor = viewport.part_actors.pop(name, None)
                    if actor is not None:
                        viewport.plotter.remove_actor(actor, render=False)
            updates = []
            for key in changed:
                if key not in overlays:
                    continue
                if isinstance(key, tuple) and key[0] == 'worker':
                    updates.extend(index.worker_history(key[1], target))
                else:
                    updates.append(overlays[key])
            for position in sorted(set(updates)):
                viewport.ingest(store[position], self.visual_toggle.isChecked(),
                                preserve_overlays=True)
            self._replay_overlays = overlays
        preview = viewport.parallel_preview
        if freeze or not self.playing:
            preview.frozen_at = time.monotonic()
            # Preparation status has no elapsed spatial animation to freeze.
        command_position = index.positions[command_end-1] if command_end else -1
        pose_position = max(command_position, index.latest("machine", target), index.latest("collision", target))
        viewport.previous = np.asarray(index.points[3*(command_end-1):3*command_end]) if command_end else None
        viewport.pending_q = self.viewport.kinematics.home
        if pose_position >= 0:
            pose = store[pose_position]
            visual = pose.get("visual", {})
            command = event_endpoint(pose) or {}
            viewport.pending_q = command.get("joints", visual.get("joints", viewport.pending_q))
        viewport.dirty = True
        viewport.redraw()
        self.replay_index = target+1
        self.stage_label.setText(display_text(store.summary(target)["message"]))

    def open_replay(self):
        if self.worker and self.worker.isRunning(): return
        path, _ = W.QFileDialog.getOpenFileName(self, "Open slicing replay", "", "Sn Slicer replay (*.snreplay *.ffreplay)")
        if not path: return
        store = EventSpool()
        try:
            metadata, machine, settings, mesh, _ = load_replay(path, event_sink=store.put, include_program=True)
            self.machine, self.settings = machine, settings
            self._loaded_replay_path=path
            self._selected_replay_instruction_count=0
            self.set_document(Document(mesh, metadata["source"], metadata["source_sha256"], np.zeros(3)), metadata.get("component_meshes"))
            self.plan = metadata.get("program")
            self.reset_history(store); self.events.cursor = len(store)
            self.viewport.paths.limit = self.settings.visual_segment_limit
            self.timeline.setRange(0, max(0, len(store)-1)); self.timeline.setValue(0); self.play_button.setEnabled(bool(store))
            for i in range(len(store)):
                self.log_model.positions.append(i)
            self.log_model.layoutChanged.emit()
            self.update_labels(); self.stage_label.setText("Replay loaded · "+("complete" if metadata["complete"] else "partial / diagnostic"))
        except Exception as exc:
            store.close(); self.error("Replay failed", exc)

    def clear_display(self):
        self._replay_overlays = None
        self.viewport.clear_paths(); self.log_model.clear(); self.details.clear()
        self.statusBar().showMessage("Display cleared; complete history remains in the log file")

    def interface_state(self):
        return {"camera_position": list(self.viewport.plotter.camera_position), "environment": self.environment_toggle.isChecked(), "visualization": self.visual_toggle.isChecked(), "replay_index": self.replay_index, "timeline": self.timeline.value(), "window_geometry": [self.x(), self.y(), self.width(), self.height()], "dock_layout": bytes(self.saveState()).hex(), "display_segment_limit": self.settings.visual_segment_limit, "path_visibility": dict(self.viewport.paths.visibility), "keep_field_overlays": self.viewport.keep_field_overlays}

    def save_state_log(self):
        if self.document is None:
            self.statusBar().showMessage("Load an object before saving its state"); return
        if self._snapshot_thread and self._snapshot_thread.isRunning(): return
        target, _ = W.QFileDialog.getSaveFileName(self, "Save complete program state and evaluations", "snapshot.snlog", "Sn Slicer full state (*.snlog)")
        if not target: return
        audit = self.worker.audit if self.worker and self.worker.isRunning() else self.last_audit
        if audit is None:
            audit = Audit(self.settings)
            # Initial state has no constructed instructions yet.
            Planner(self.document, self.machine, self.settings, audit)
            audit.close()
        self._snapshot_thread = SnapshotWorker(audit, target, self.interface_state(), self)
        self._snapshot_thread.saved.connect(lambda name: self.statusBar().showMessage("Saved full-state log: "+name))
        self._snapshot_thread.failed.connect(lambda error: self.error("State log could not be saved", error))
        self._snapshot_thread.start()

    def open_state_log(self):
        if self.worker and self.worker.isRunning(): return
        path, _ = W.QFileDialog.getOpenFileName(self, "Open full-state log", "", "Sn Slicer full state (*.snlog *.fflog)")
        if not path: return
        reader = None
        try:
            import trimesh
            reader = StateReader(path)
            source = reader.state("document"); machine = Machine.model_validate(reader.state("machine")); settings = settings_from_saved(reader.state("settings"))
            mesh = trimesh.Trimesh(source["vertices"], source["faces"], process=False)
            self.machine, self.settings = machine, settings
            self.set_document(Document(mesh, source["source"], source["sha256"], np.asarray(source["translation"])), reader.state("component_meshes"))
            self.reset_history(StateEventStore(reader)); self._snapshot_reader = reader
            self.last_audit = ArchivedState(path)
            self.timeline.setRange(0, max(0, len(self.events)-1)); self.timeline.setValue(self.timeline.maximum())
            self.play_button.setEnabled(bool(self.events))
            self.log_model.positions = range(len(self.events)); self.log_model.layoutChanged.emit()
            self.log_location.setText(str(path)); self.viewport.paths.limit = settings.visual_segment_limit
            interface = reader.state("interface", {})
            if "camera_position" in interface: self.viewport.plotter.camera_position = interface["camera_position"]
            for group, label in PATH_LAYERS:
                if group in interface.get("path_visibility", {}):
                    visible = interface["path_visibility"][group]
                    action = self.actions[label]
                    with QtCore.QSignalBlocker(action):
                        action.setChecked(visible)
                    self.viewport.paths.set_visible(group, visible)
            if "keep_field_overlays" in interface: self.actions["Keep field overlays during deposition"].setChecked(interface["keep_field_overlays"])
            result = reader.state("result", {})
            instructions = [Instruction(**i) for i in self.events.index_replay()]
            if instructions:
                complete = result.get("stage") == "complete"
                self.plan = Plan(machine.model_dump(), settings.model_dump(), source["source"], source["sha256"], instructions,
                                 complete=complete, stats=result["data"] if complete else {},
                                 preview=bool(reader.state("chunk_test")))
                self.export_button.setEnabled(complete and not self.plan.preview and not self.plan.stats.get("testing_only"))
            self.seek_replay(); self.update_labels()
            self.stage_label.setText("Full-state log loaded · history is read from disk")
        except Exception as exc:
            if reader:
                if getattr(self.events, 'reader', None) is reader:
                    self.reset_history()
                else:
                    reader.close()
            self.error("State log could not be opened", exc)

    def load_settings(self):
        if self.worker and self.worker.isRunning(): return
        path, _ = W.QFileDialog.getOpenFileName(self, "Load slicing settings", "", "JSON (*.json)")
        if path:
            try:
                self.settings = Settings.model_validate_json(allowed_path(path).read_text(encoding="utf-8"))
                self.sidebar_controls.save()
                self.visual_toggle.setChecked(self.settings.visual_enabled); self.update_labels()
                self.plan = None; self.export_button.setEnabled(False)
            except Exception as exc: self.error("Invalid settings", exc)

    def save_settings(self):
        path, _ = W.QFileDialog.getSaveFileName(self, "Save slicing settings", "settings.json", "JSON (*.json)")
        if path:
            try:
                allowed_path(path).write_text(self.settings.model_dump_json(indent=2), encoding="utf-8")
                self.sidebar_controls.save()
            except Exception as exc:
                self.error("Save failed", exc)

    def save_current_replay(self):
        if not self.last_audit:
            return
        path, _ = W.QFileDialog.getSaveFileName(self, "Save replay", "session.snreplay", "Sn Slicer replay (*.snreplay)")
        if path:
            try:
                document, machine, settings, plan = self.last_session
                save_replay(path, document, machine, settings, self.last_audit.events_path, plan, state_path=self.last_audit.state_path)
                self.statusBar().showMessage("Replay saved: "+path)
            except Exception as exc:
                self.error("Save failed", exc)

    def export_plan(self):
        if self.plan is None:
            return
        default = self.plan.stats.get("output_path", str(Path(self.settings.output_directory)/"part.snjob"))
        path, _ = W.QFileDialog.getSaveFileName(self, "Export complete program", default, "Named-axis program (*.snjob);;Mapped G-code (*.gcode)")
        if path:
            try:
                export_program(self.plan, path); self.statusBar().showMessage("Exported: "+path)
            except Exception as exc:
                self.error("Export failed", exc)

    def simulate_current_program(self):
        if not self.plan or not self.plan.instructions:
            self.error("Printer program required", "Slice a model or open a saved printer program or full-state log first.")
            return
        reference = self.document if self.document and self.document.digest == self.plan.source_sha256 else None
        self.show_simulation(self.plan, reference)

    def simulate_saved_program(self):
        from .export import load_program
        from .simulation import load_generated_gcode
        path, _ = W.QFileDialog.getOpenFileName(self,"Open printer program","","Printer programs (*.snjob *.ffjob *.gcode *.nc)")
        if not path:
            return
        try:
            gcode = Path(path).suffix.lower() in (".gcode", ".nc")
            program = load_generated_gcode(path,self.machine,self.settings) if gcode else load_program(path)
            reference = self.document
            if reference is not None and not gcode and reference.digest != program.source_sha256:
                reference = None
            self.show_simulation(program, reference, gcode)
        except Exception as exc:
            self.error("Could not open printer program", exc)

    def show_simulation(self, program, reference, gcode=False):
        from .simulation_dialog import SimulationDialog
        if program.preview or getattr(program,"stats",{}).get("testing_only"):
            self.error("Standalone program required", "Isolated chunk previews assume prerequisite material. Choose a standalone printer program.")
            return
        try:
            dialog = SimulationDialog(program, reference, self, gcode=gcode)
            dialog.exec()
        except Exception as exc:
            self.error("Could not start print simulation", exc)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            self.open_model(path=urls[0].toLocalFile())

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self._closing = True; self.cancel_slice(); event.ignore(); return
        if self._snapshot_thread and self._snapshot_thread.isRunning():
            event.ignore(); return
        self.timer.stop(); self.playing = False; self._seeking = None
        # Qt may request visible table rows during the final hide/repaint.
        # Detach those rows before releasing their database connection.
        self.log_model.clear(); self.events.close(); self._snapshot_reader = None
        self.viewport.paths.clear(); self.viewport.plotter.close(); event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, "setup_dock"): return
        if self.width() < 1050:
            self.setup_dock.hide()
        if self.width() < 850 and not self._compact_dock:
            self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)
            self._compact_dock = True
        elif self.width() >= 900 and self._compact_dock:
            self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.log_dock)
            self._compact_dock = False


def launch(model=None, machine_path=None, settings_path=None, scale=1, demo=None, slice_on_open=False,
           disable_live_slicing_vis=False):
    from .crash import install_crash_handler
    install_crash_handler()
    if W.QApplication.instance() is None:
        from .notifications import set_windows_identity
        set_windows_identity()
    application = W.QApplication.instance() or W.QApplication(sys.argv[:1])
    application.setApplicationName("Sn Slicer")
    # Use the normal Windows UI typeface throughout the application. Do not
    # depend on platform/VTK fallback fonts that look like decorative faces.
    application.setFont(QtGui.QFont('Segoe UI', 9))
    window = MainWindow()
    window._disable_live_slicing_vis = bool(disable_live_slicing_vis)
    if disable_live_slicing_vis:
        window.visual_toggle.setText("Replay visualization (live slicing disabled)")
    if not machine_path:
        try:
            machine = load_active_machine()
            if machine is not None:
                window.machine = machine
                window.redraw_machine()
        except (OSError, ValueError) as exc:
            window.error("Saved machine could not be loaded",
                         f"Sn Slicer opened with its default machine. Check the saved profile before slicing.\n\n{exc}")
    try:
        if machine_path: window.machine = load_machine(allowed_path(machine_path))
        if settings_path: window.settings = Settings.model_validate_json(allowed_path(settings_path).read_text(encoding="utf-8"))
        if machine_path:
            window.viewport.set_machine(window.machine)
        window.update_labels()
        window.visual_toggle.setChecked(window.settings.visual_enabled)
    except Exception as exc:
        window.error("Profile could not be loaded", exc); window.close(); return 1
    window.show()
    window.raise_()
    window.activateWindow()
    validation_directory = os.environ.get('SN_SLICER_VALIDATION_DIR')
    def capture_validation(label):
        if not validation_directory:
            return
        directory = allowed_path(validation_directory)
        directory.mkdir(parents=True,exist_ok=True)
        window.viewport.redraw()
        window.viewport.plotter.screenshot(str(directory/(label+'.png')))
        audit = window.worker.audit if window.worker else None
        data = {'model':window.document.source if window.document else None,
                'complete':bool(window.plan and window.plan.complete),
                'run':str(audit.directory) if audit else None,
                'stats':window.plan.stats if window.plan else {},
                'status':window.stage_label.text()}
        (directory/(label+'.json')).write_text(json.dumps(json_value(data),indent=2),encoding='utf-8')
    def capture_outcome():
        if window.events.cursor < len(window.events):
            QtCore.QTimer.singleShot(200,capture_outcome)
            return
        capture_validation('complete' if window.plan and window.plan.complete else 'stopped')
    if model or demo:
        def open_and_slice():
            if model:
                window.open_model(path=str(model), scale_override=scale)
            else:
                window.load_sample(demo)
            capture_validation('model-ready')
            if slice_on_open and window.document is not None:
                if not disable_live_slicing_vis:
                    window.visual_toggle.setChecked(True)
                window.start_slice()
                if validation_directory and window.worker:
                    window.worker.finished.connect(capture_outcome)
        QtCore.QTimer.singleShot(0, open_and_slice)
    return application.exec()
