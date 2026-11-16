"""Independent print playback and reconstructed material export."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtWidgets as W

from .audit import PlanningError
from .config import Machine
from .geometry import MODEL_FILTER, allowed_path, load_document
from .windowing import ResponsiveDialog, show_error


class SimulationWorker(QtCore.QThread):
    progress = QtCore.Signal(str, float)
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, program, reference, pitch, parent):
        super().__init__(parent)
        self.program, self.reference, self.pitch = program, reference, pitch

    def run(self):
        import multiprocessing
        import trimesh
        from .simulation import SimulationResult
        from .simulation_process import simulate_in_process

        context = multiprocessing.get_context('spawn')
        receiver, sender = context.Pipe(duplex=False)
        cancelled = context.Event()
        reference = None if self.reference is None else (np.asarray(self.reference.vertices), np.asarray(self.reference.faces))
        process = context.Process(target=simulate_in_process, args=(sender, cancelled, self.program, reference, self.pitch), daemon=True)
        cancellation_started = None
        try:
            process.start()
            sender.close()
            while True:
                if self.isInterruptionRequested():
                    cancelled.set()
                    if cancellation_started is None:
                        cancellation_started = time.monotonic()
                    if time.monotonic()-cancellation_started > 3:
                        raise PlanningError('SIM_CANCELLED', 'Print simulation cancelled')
                if receiver.poll(.05):
                    kind, payload = receiver.recv()
                    if kind == 'progress':
                        self.progress.emit(*payload)
                    elif kind == 'result':
                        result = SimulationResult(Machine.model_validate(payload['machine']), payload['joints'], payload['times'],
                            payload['beads'], trimesh.Trimesh(payload['vertices'], payload['faces'], process=False), payload['metrics'])
                        self.succeeded.emit(result)
                        return
                    elif kind == 'failure':
                        raise RuntimeError(payload)
                elif not process.is_alive():
                    raise RuntimeError(f'Simulation process stopped with exit code {process.exitcode}')
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            receiver.close(); sender.close()
            if process.pid is not None:
                process.join(timeout=1)
                if process.is_alive():
                    process.terminate(); process.join(timeout=1)


def _bead_mesh(beads):
    """Playback surfaces for the same flat circular joins used by the grid."""
    flat = [b for b in beads if b.flat_sided]
    blobs = [b for b in beads if not b.flat_sided]
    surfaces = []
    if flat:
        starts = np.array([b.start for b in flat])
        lengths = np.linalg.norm(np.array([b.end for b in flat])-starts, axis=1)
        axes = np.array([b.axes for b in flat])
        radii = np.array([b.radii for b in flat])
        angles = np.r_[np.linspace(np.pi/2, 3*np.pi/2, 9), np.linspace(-np.pi/2, np.pi/2, 9)]
        u = radii[:, 1, None]*np.cos(angles)
        u[:, 9:] += lengths[:, None]
        v = radii[:, 1, None]*np.sin(angles)
        boundary = np.stack((u, v, np.zeros_like(u)), axis=-1)
        lower, upper = boundary.copy(), boundary.copy()
        lower[:, :, 2] = -radii[:, 2, None]
        upper[:, :, 2] = radii[:, 2, None]
        points = np.einsum('nvj,nij->nvi', np.concatenate((lower, upper), axis=1), axes)+starts[:, None, :]
        faces = [[4, i, (i+1)%18, 18+(i+1)%18, 18+i] for i in range(18)]
        topology = np.r_[np.asarray(faces).ravel(), [18, *range(17, -1, -1)], [18, *range(18, 36)]]
        indices = np.ones(len(topology), dtype=bool)
        indices[np.r_[np.arange(0, 90, 5), 90, 109]] = False
        cells = np.broadcast_to(topology, (len(flat), len(topology))).copy()
        cells[:, indices] += (np.arange(len(flat))*36)[:, None]
        surfaces.append(pv.PolyData(points.reshape(-1, 3).astype(np.float32), cells.ravel()))
    if blobs:
        surfaces.append(_blob_mesh(blobs))
    if not surfaces:
        return pv.PolyData()
    return surfaces[0] if len(surfaces) == 1 else pv.merge(surfaces, merge_points=False)


def _blob_mesh(beads):
    """Low-resolution ellipsoids for stationary extrusion playback."""
    centers = np.array([b.start for b in beads])
    lengths = np.linalg.norm(np.array([b.end for b in beads])-centers, axis=1)
    axes = np.array([b.axes for b in beads])
    radii = np.array([b.radii for b in beads])
    angles = np.arange(8)*np.pi/4
    # Rings at the two cap shoulders and the two ends of the central sweep.
    cap = radii[:,0]
    axial = np.column_stack((-.7071*cap, np.zeros(len(cap)), lengths, lengths+.7071*cap))
    ring = np.array([.7071,1.,1.,.7071])
    u = np.broadcast_to(axial[:,:,None], (len(beads),4,8))
    cosine, sine = np.cos(angles), np.sin(angles)
    flat = np.array([b.flat_sided for b in beads])[:,None,None]
    divisor = np.where(flat, np.maximum(abs(cosine), abs(sine))[None,None,:], 1.)
    v = radii[:,None,1:2]*ring[None,:,None]*cosine[None,None,:]/divisor
    w = radii[:,None,2:3]*ring[None,:,None]*sine[None,None,:]/divisor
    vertices = np.einsum("nxyj,nij->nxyi", np.stack((u,v,w),axis=-1), axes)+centers[:,None,None,:]
    points = np.concatenate((vertices.reshape(-1,32,3), (centers-cap[:,None]*axes[:,:,0])[:,None,:],
                             (centers+(lengths+cap)[:,None]*axes[:,:,0])[:,None,:]),axis=1)
    quads = []
    for band in range(3):
        for j in range(8):
            k = (j+1)%8
            quads.append([4,band*8+j,band*8+k,(band+1)*8+k,(band+1)*8+j])
    triangles = [[3,32,(j+1)%8,j] for j in range(8)]+[[3,33,24+j,24+(j+1)%8] for j in range(8)]
    offsets = np.arange(len(beads),dtype=np.int32)*34
    q = np.broadcast_to(np.asarray(quads,dtype=np.int32), (len(beads),24,5)).copy()
    t = np.broadcast_to(np.asarray(triangles,dtype=np.int32), (len(beads),16,4)).copy()
    q[:,:,1:] += offsets[:,None,None]; t[:,:,1:] += offsets[:,None,None]
    return pv.PolyData(points.reshape(-1,3).astype(np.float32), np.r_[q.ravel(),t.ravel()])


class SimulationDialog(ResponsiveDialog):
    preferred_size = (1100, 780)
    batch_size = 512

    def __init__(self, program, document, parent=None, gcode=False):
        super().__init__(parent)
        from .gui import Viewport

        self.setWindowTitle("Sn Slicer · Print simulation")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.program, self.document = program, document
        self.result = self.worker = None
        self.closing = False
        self.playing = False
        self.position = 0.
        self.rendered = 0
        self.batch_count = 0
        self.last_update = 0.
        self.pending_frame = None
        self.partial_actor = None
        self.tail_actor = None

        layout = W.QVBoxLayout(self)
        options = W.QHBoxLayout()
        self.pitch = W.QDoubleSpinBox(); self.pitch.setDecimals(3); self.pitch.setRange(.025,5.); self.pitch.setValue(.16)
        self.pitch.setSuffix(" mm"); self.pitch.setSingleStep(.025)
        options.addWidget(W.QLabel("Reconstruction spacing")); options.addWidget(self.pitch)
        self.run_button = W.QPushButton("Run simulation"); self.run_button.clicked.connect(self.run_simulation); options.addWidget(self.run_button)
        self.reference_button = W.QPushButton("Choose reference…"); self.reference_button.clicked.connect(self.choose_reference); options.addWidget(self.reference_button)
        layout.addLayout(options)
        self.status = W.QLabel("G-code uses the active machine profile and slicing settings." if gcode else "Ready to execute the printer program.")
        self.status.setWordWrap(True); layout.addWidget(self.status)
        self.reference_label = W.QLabel(); self.reference_label.setWordWrap(True); layout.addWidget(self.reference_label)
        self.progress_bar = W.QProgressBar(); self.progress_bar.setRange(0,100); layout.addWidget(self.progress_bar)
        self.viewport = Viewport(self); self.viewport.setMinimumSize(0,80)
        layout.addWidget(self.viewport,1)
        self.viewport.set_machine(Machine.model_validate(program.machine))
        self._reference()

        transport = W.QHBoxLayout()
        self.play = W.QPushButton("Play"); self.play.setEnabled(False); self.play.clicked.connect(self.toggle_play)
        self.timeline = W.QSlider(QtCore.Qt.Orientation.Horizontal); self.timeline.setRange(0,10000)
        self.timeline.setTracking(False)
        self.timeline.setEnabled(False); self.timeline.valueChanged.connect(self.seek)
        self.speed = W.QComboBox(); self.speed.addItems(["1×","5×","20×","100×"]); self.speed.setCurrentIndex(1)
        transport.addWidget(self.play); transport.addWidget(self.timeline,1); transport.addWidget(self.speed)
        layout.addLayout(transport)
        output = W.QHBoxLayout()
        self.show_reference = W.QCheckBox("Reference overlay"); self.show_reference.toggled.connect(self.reference_visibility)
        self.show_printer = W.QCheckBox("Printer"); self.show_printer.setChecked(True); self.show_printer.toggled.connect(self.viewport.set_environment)
        self.export_button = W.QPushButton("Export simulated mesh…"); self.export_button.clicked.connect(self.save_mesh); self.export_button.setEnabled(False)
        output.addWidget(self.show_reference); output.addWidget(self.show_printer); output.addStretch(); output.addWidget(self.export_button)
        layout.addLayout(output)
        self.metrics = W.QLabel(); self.metrics.setWordWrap(True); layout.addWidget(self.metrics)
        note = W.QLabel("Material follows sampled machine motion. The bead model assumes immediate placement. Score measures volumetric overlap, including infill voids.")
        note.hide()
        self.timer = QtCore.QTimer(self); self.timer.setInterval(33); self.timer.timeout.connect(self.tick); self.timer.start()

    def _reference(self):
        if self.document:
            self.viewport.set_model(self.document.mesh)
            self.viewport.model_actor.visibility = False
            self.reference_label.setText("Comparison model · "+Path(self.document.source).name)
        else:
            self.reference_label.setText("Choose the original model to calculate a similarity score.")

    def choose_reference(self):
        path, _ = W.QFileDialog.getOpenFileName(self,"Choose the original comparison model","",MODEL_FILTER)
        if not path:
            return
        units, ok = W.QInputDialog.getItem(self,"Reference model units","Use the same units as the original slice",["Millimeters","Inches","Meters"],0,False)
        if not ok:
            return
        try:
            self.document = load_document(path,scale={"Millimeters":1.,"Inches":25.4,"Meters":1000.}[units])
            self._reset()
            self._reference()
            self.reference_visibility(self.show_reference.isChecked())
            self.status.setText("Run the simulation to compare with this reference.")
        except Exception as exc:
            show_error(self,"Could not load comparison model",str(exc))

    def reference_visibility(self, visible):
        if self.viewport.model_actor is not None:
            self.viewport.model_actor.visibility = visible
            self.viewport.plotter.render()

    def _reset(self):
        self.playing = False
        self.result = None
        self.position = 0.
        self.metrics.clear()
        self.timeline.setValue(0); self.timeline.setEnabled(False)
        self.play.setText("Play"); self.play.setEnabled(False)
        self.export_button.setEnabled(False)
        self._clear_material()

    def run_simulation(self):
        if self.worker and self.worker.isRunning():
            return
        if self.worker:
            self.worker.deleteLater()
        self._reset()
        self.progress_bar.setValue(0)
        self.run_button.setEnabled(False); self.reference_button.setEnabled(False); self.pitch.setEnabled(False)
        self.worker = SimulationWorker(self.program,self.document.mesh if self.document else None,self.pitch.value(),self)
        self.worker.progress.connect(self.on_progress)
        self.worker.succeeded.connect(self.on_result)
        self.worker.failed.connect(self.status.setText)
        self.worker.finished.connect(self.worker_finished)
        self.worker.start()

    def on_progress(self, message, fraction):
        self.status.setText(message)
        self.progress_bar.setValue(round(fraction*100))

    def on_result(self, result):
        self.result = result
        self.bead_end_times = np.array([b.end_time for b in result.beads])
        self.batch_size = max(512, (len(result.beads)+191)//192)
        self.viewport.fit_model(self.document.mesh if self.document else result.mesh)
        self.timeline.setEnabled(True); self.play.setEnabled(True); self.export_button.setEnabled(True)
        m = result.metrics
        text = f"Material {m['simulated_material_mm3']:.2f} mm³ · Commanded {m['commanded_material_mm3']:.2f} mm³ · Grid {m['spacing_mm']:g} mm"
        if m["partial"]:
            text = "Partial program · Only the recorded instructions were simulated.\n"+text
        if "similarity" in m:
            text += f"\nSimilarity (IoU) {m['similarity']:.1%} · Reference covered {m['coverage']:.1%} · Material outside reference {m['excess']:.1%}"
            text += f"\nReference surface within one grid cell of material {m['surface_coverage']:.1%}"
            if m.get("surface_morphology_backend"):
                text += f" · {m['surface_morphology_backend']}"
            if 'surface_hausdorff_mm' in m:
                text += f"\nSurface Hausdorff distance {m['surface_hausdorff_mm']:.3f} mm · SciPy metrics"
                if m['surface_points_before_sampling'] != m['surface_points_compared']:
                    text += ' · surface points subsampled'
            elif m.get('surface_distance_status'):
                text += '\nSurface distance '+m['surface_distance_status']
        if m.get("bed_overlap_mm3",0) > 0:
            text += f"\nMaterial overlapping bed {m['bed_overlap_mm3']:.3f} mm³"
        if m["blob_samples"]:
            text += f" · {m['blob_samples']} stationary or near-axial deposits"
        self.metrics.setText(text)
        self.render_at(0.)

    def worker_finished(self):
        self.run_button.setEnabled(True); self.reference_button.setEnabled(True); self.pitch.setEnabled(True)
        if self.closing:
            self.close()

    def _clear_material(self):
        self.viewport.clear_paths()
        self.rendered = self.batch_count = 0
        self.partial_actor = self.tail_actor = None
        self.pending_frame = None

    def _show_surface(self, name, surface):
        actor = self.viewport.part_actors.get(name)
        if actor is None:
            actor = self.viewport.plotter.add_mesh(surface,color="#168e83",reset_camera=False,render=False,name=name)
            self.viewport.part_actors[name] = actor
        else:
            actor.mapper.dataset = surface
            actor.visibility = True
        return actor

    def render_at(self, seconds):
        from .gui import polydata
        result = self.result
        if result is None:
            return
        if seconds >= result.times[-1]:
            if "finished-print" not in self.viewport.part_actors:
                self._clear_material()
                self._show_surface("finished-print",polydata(result.mesh))
        else:
            count = int(np.searchsorted(self.bead_end_times,seconds,side="right"))
            if count < self.rendered or "finished-print" in self.viewport.part_actors:
                self._clear_material()
            # A seek can jump over thousands of deposited beads. Build a few
            # batches per GUI tick so the camera and window remain responsive.
            for _ in range(4):
                if self.rendered+self.batch_size > count:
                    break
                end = self.rendered+self.batch_size
                self._show_surface(f"print-{self.batch_count}",_bead_mesh(result.beads[self.rendered:end]))
                self.rendered = end; self.batch_count += 1
            if self.rendered+self.batch_size <= count:
                self.pending_frame = seconds
                self.status.setText("Building the selected playback frame…")
                return
            if self.rendered < count:
                if self.tail_actor is None or self.tail_end != count:
                    self.tail_actor = self._show_surface("print-tail",_bead_mesh(result.beads[self.rendered:count]))
                    self.tail_end = count
            elif self.tail_actor is not None:
                self.tail_actor.visibility = False
                self.tail_end = -1
            if count < len(result.beads) and result.beads[count].start_time < seconds:
                bead = result.beads[count]
                u = np.clip((seconds-bead.start_time)/(bead.end_time-bead.start_time),0,1)
                partial = replace(bead,end=bead.start+u*(bead.end-bead.start))
                if np.array_equal(bead.start,bead.end):
                    partial = replace(partial,radii=bead.radii*np.cbrt(u))
                self.partial_actor = self._show_surface("print-active",_bead_mesh([partial]))
            elif self.partial_actor is not None:
                self.partial_actor.visibility = False
        self.viewport.update_joints(result.joints_at(seconds))
        self.pending_frame = None
        self.viewport.plotter.render()
        index = min(len(result.times)-1,int(np.searchsorted(result.times,seconds,side="right")))
        self.status.setText(f"Print time {seconds:.1f} / {result.times[-1]:.1f} s · Instruction {index:,} / {len(result.times)-1:,}")

    def seek(self, value):
        if self.result:
            self.position = value/10000*self.result.times[-1]
            self.render_at(self.position)

    def toggle_play(self):
        if not self.result:
            return
        if self.position >= self.result.times[-1]:
            self.timeline.setValue(0)
        self.playing = not self.playing
        self.last_update = time.monotonic()
        self.play.setText("Pause" if self.playing else "Play")

    def tick(self):
        if self.pending_frame is not None and self.result is not None:
            self.render_at(self.pending_frame)
            self.last_update = time.monotonic()
            return
        if not self.playing or self.result is None:
            return
        now = time.monotonic()
        self.position = min(self.result.times[-1],self.position+(now-self.last_update)*(1,5,20,100)[self.speed.currentIndex()])
        self.last_update = now
        self.timeline.blockSignals(True)
        self.timeline.setValue(round(self.position/self.result.times[-1]*10000))
        self.timeline.blockSignals(False)
        self.render_at(self.position)
        if self.position >= self.result.times[-1]:
            self.playing = False
            self.play.setText("Play again")

    def save_mesh(self):
        if self.result is None:
            return
        output_path = getattr(self.program, "stats", {}).get("output_path")
        directory = Path(output_path).parent if output_path else Path(self.program.settings.get("output_directory", "sliced_models"))
        path, _ = W.QFileDialog.getSaveFileName(self,"Export simulated material",str(directory/"simulated-print.stl"),"STL (*.stl);;OBJ (*.obj)")
        if path:
            try:
                self.result.mesh.export(allowed_path(path))
                self.status.setText(f"Saved simulated material mesh · {path}")
            except Exception as exc:
                show_error(self,"Simulation mesh export failed",str(exc))

    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():
            self.closing = True
            self.worker.requestInterruption()
            event.ignore()
            return
        self.timer.stop()
        self.viewport.plotter.close()
        super().closeEvent(event)

    def reject(self):
        if self.worker and self.worker.isRunning():
            self.closing = True
            self.worker.requestInterruption()
            return
        self.timer.stop()
        self.viewport.plotter.close()
        super().reject()
