"""Minimal, evidence-only visual inspection of a recorded event/failure JSON.

No synthetic animation or extrapolated poses. The 3D view displays recorded
positions, vectors and nearby triangles from the actual loaded source mesh.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6 import QtCore, QtWidgets as W

from .json_geometry import geometry_from_json, geometry_from_many, serializable, merge_scene_labels

POINT_COLORS = {'Surface / requested point': '#eb345f', 'Requested point': '#eb345f',
                'Segment start': '#2878ca', 'Segment end': '#ed4a6e',
                'Subdivision midpoint': '#934ac7', 'Target tool tip': '#11a36d',
                'Calculated tool tip': '#ee921f'}
VECTOR_COLORS = {'Surface normal': '#15966c', 'Path tangent': '#477da3',
                 'Current tool direction': '#dc8414', 'Requested tool direction': '#15966c',
                 'Tool-tip position error': '#cb3e63',
                 'Requested path tangent': '#477da3', 'Calculated tool tangent': '#dc8414'}


def _shape(value):
    if isinstance(value, dict): return f'{len(value)} named entries'
    try:
        ary = np.asarray(value)
        return '×'.join(map(str, ary.shape)) if ary.ndim else 'scalar'
    except (ValueError, TypeError):return 'recorded object'


def _local_mesh(mesh, center, radius, face_limit=25000):
    """Extract actual nearby triangles; don't render an entire large STL."""
    if mesh is None or center is None: return None
    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        return None
    if not len(faces):return None
    # A vertex near the location is sufficient to retain the triangle.
    # Cap displayed triangles to avoid flooding VRAM on huge meshes.
    # Test vertices once, then gather only face indices; avoids allocating
    # a potentially enormous (face_count,3,3) floating-point array.
    nearby_vertices = np.sum((vertices-center)**2, axis=1) <= radius**2
    near = nearby_vertices[faces].any(axis=1)
    chosen = np.flatnonzero(near)
    if len(chosen) > face_limit:
        mid = vertices[faces[chosen]].mean(axis=1)
        distances = np.sum((mid-center)**2, axis=1)
        chosen = chosen[np.argpartition(distances, face_limit-1)[:face_limit]]
    if not len(chosen):return None
    selected = faces[chosen]
    indices, reindex = np.unique(selected, return_inverse=True)
    return pv.PolyData(vertices[indices], np.column_stack((np.full(len(selected),3),reindex.reshape(-1,3))).ravel())


class RecordedGeometryDialog(W.QDialog):
    """Read-only JSON viewer with GPU-backed 3D local geometry and vector keys."""
    def __init__(self, record, mesh=None, parent=None, focus_callback=None):
        super().__init__(parent)
        self.setWindowTitle('Recorded JSON geometry')
        self.resize(1100, 725)
        self.setMinimumSize(620, 420)
        self.records = [serializable(item) for item in record] if isinstance(record, (list, tuple)) else [serializable(record)]
        self.record = self.records[0]
        self.mesh = mesh
        self.focus_callback = focus_callback
        self.geo = None
        self._closing = False

        root = W.QVBoxLayout(self)
        self.headline = W.QLabel()
        self.headline.setWordWrap(True)
        root.addWidget(self.headline)
        controls = W.QHBoxLayout()
        controls.addWidget(W.QLabel('Coordinates:'))
        self.coordinate_frame = W.QComboBox()
        self.coordinate_frame.currentIndexChanged.connect(self.draw_record)
        controls.addWidget(self.coordinate_frame)
        controls.addWidget(W.QLabel('Nearby mesh radius (mm):'))
        self.radius = W.QDoubleSpinBox()
        self.radius.setRange(0.1, 100000.)
        self.radius.setDecimals(2)
        self.radius.setValue(5.)
        self.radius.valueChanged.connect(self.draw_record)
        controls.addWidget(self.radius)
        controls.addWidget(W.QLabel('Arrow length (mm):'))
        self.arrow_length = W.QDoubleSpinBox()
        self.arrow_length.setRange(.01, 10000.)
        self.arrow_length.setDecimals(2)
        self.arrow_length.setValue(3.)
        self.arrow_length.valueChanged.connect(self.draw_record)
        controls.addWidget(self.arrow_length)
        self.fit_button = W.QPushButton('Fit recorded location')
        self.fit_button.clicked.connect(lambda: self.draw_record(fit=True))
        controls.addWidget(self.fit_button)
        root.addLayout(controls)

        self.samples = W.QComboBox()
        self.samples.currentIndexChanged.connect(self.show_sample)
        root.addWidget(self.samples)
        splitter = W.QSplitter(QtCore.Qt.Orientation.Horizontal)
        root.addWidget(splitter,1)
        self.view = W.QFrame()
        layout = W.QVBoxLayout(self.view)
        layout.setContentsMargins(0,0,0,0)
        self.plotter = QtInteractor(self.view, auto_update=False)
        layout.addWidget(self.plotter.interactor)
        self.plotter.set_background('#f2f5f9')
        self.plotter.add_axes(color='#41546a')
        self.plotter.enable_trackball_style()
        splitter.addWidget(self.view)
        side = W.QTabWidget()
        splitter.addWidget(side)
        splitter.setSizes([700,350])
        fields = W.QWidget()
        fields_layout = W.QVBoxLayout(fields)
        self.notes = W.QLabel()
        self.notes.setWordWrap(True)
        fields_layout.addWidget(self.notes)
        self.tree = W.QTreeWidget()
        self.tree.setHeaderLabels(['Actual recorded quantity','Value / units'])
        self.tree.setColumnWidth(0,180)
        fields_layout.addWidget(self.tree)
        side.addTab(fields, 'Recorded values')
        self.raw = W.QPlainTextEdit()
        self.raw.setReadOnly(True)
        self.raw.setPlainText(json.dumps(self.records if len(self.records) > 1 else self.record,
                                         indent=2, ensure_ascii=False, allow_nan=False))
        side.addTab(self.raw, 'Full JSON')
        self.tip = W.QLabel('Rotate: drag · Zoom: mouse wheel · Pan: middle drag / Shift+drag. '
                            'Direction arrows are displayed at the chosen length; their original components are shown at right.')
        self.tip.setWordWrap(True)
        root.addWidget(self.tip)
        close = W.QPushButton('Close')
        close.clicked.connect(self.close)
        root.addWidget(close, alignment=QtCore.Qt.AlignmentFlag.AlignRight)

        self.samples.blockSignals(True)
        if len(self.records) > 1:
            self.samples.addItem(f'All {len(self.records)} selected instructions / events', ('all', -1))
            for index, item in enumerate(self.records):
                self.samples.addItem(f'Event #{item.get("sequence", index + 1)}: {item.get("stage", "record")}',
                                     ('record', index))
        else:
            count = len((self.record.get('geometry_debug') or {}).get('recent_solver_evaluations', [])) if isinstance(self.record,dict) else 0
            self.samples.addItem('Recorded event / most recent solver evaluation', ('sample', -1))
            for index in range(count):
                self.samples.addItem(f'Solver call {index+1} of {count}', ('sample', index))
        self.samples.blockSignals(False)
        self.samples.setVisible(self.samples.count() > 1)
        self.show_sample()

    def show_sample(self, *_):
        mode, index = self.samples.currentData() or ('sample', -1)
        self.geo = (geometry_from_many(self.records) if mode == 'all' else
                    geometry_from_json(self.records[index]) if mode == 'record' else
                    geometry_from_json(self.record, index))
        frames = self.geo.frames()
        previous = self.coordinate_frame.currentData()
        self.coordinate_frame.blockSignals(True)
        self.coordinate_frame.clear()
        for frame in frames:self.coordinate_frame.addItem('Part / model space' if frame=='part' else 'World / machine space',frame)
        if previous in frames:self.coordinate_frame.setCurrentIndex(frames.index(previous))
        self.coordinate_frame.blockSignals(False)
        location = ', '.join(f'{key}: {self.geo.context[key]}' for key in ('chunk','layer','contour','instruction','point') if key in self.geo.context)
        self.headline.setText(f'{self.geo.stage} · {location or "No planning index recorded"}')
        self.draw_record(fit=True)

    def _row(self, parent, name, value):
        item = W.QTreeWidgetItem(parent, [str(name),str(value)])
        item.setToolTip(0,str(name))
        return item

    def draw_record(self, *_, fit=False):
        if self._closing or self.geo is None:return
        frame = self.coordinate_frame.currentData()
        self.plotter.clear()
        self.plotter.add_axes(color='#41546a')
        self.tree.clear()
        self.notes.setText(self.geo.note)
        if frame is None:
            self._row(self.tree,'No recorded geometry','Only non-geometric JSON fields are available')
            self.plotter.add_text('No recorded points or vectors', font='arial', font_size=13, color='#274661')
            self.plotter.render()
            return
        center = self.geo.focus(frame)
        if frame == 'part' and center is not None:
            # Several selected instruction locations may be far apart. Show
            # the genuine mesh near each distinct focus, not only the first.
            # Bound repeated mesh searches and total rendered triangles.
            locations = [np.asarray(item['value'],dtype=float)
                         for item in self.geo.points['part']]
            if not locations:
                locations = [center]
            unique = []
            for point in locations:
                if not any(np.linalg.norm(point-other) < float(self.radius.value())*.6
                           for other in unique):
                    unique.append(point)
                if len(unique)>=8:break
            found = False
            for point in unique:
                source = _local_mesh(self.mesh, point, float(self.radius.value()),
                                     face_limit=max(1000, 25000//len(unique)))
                if source is not None:
                    found = True
                    self.plotter.add_mesh(source, color='#98aebf', opacity=.3, show_edges=True,
                                          edge_color='#8798a5', reset_camera=False, lighting=False)
            if self.mesh is not None and not found:
                self._row(self.tree,'Source mesh','No triangles within selected radius')
        # One label-actor across the scene prevents independent text actors
        # from placing their labels on top of one another. Near-coincident
        # target/actual TCP and target/actual direction arrows share a label.
        label_anchors=[]
        label_tolerance=max(.02,min(.5,max(float(self.radius.value()),
                                           float(self.arrow_length.value()))*.025))
        point_markers=[]
        vector_markers=[]
        point_group = self._row(self.tree,'POINTS (mm)','Actual coordinates')
        for item in self.geo.points[frame]:
            value = np.asarray(item['value'],dtype=float)
            color = POINT_COLORS.get(item['name'],'#c04b75')
            marker_radius = max(0.08, min(.6,float(self.radius.value())*.035))
            if not any(np.linalg.norm(value - old) <= label_tolerance for old in point_markers):
                self.plotter.add_mesh(pv.Sphere(radius=marker_radius,center=value),color=color,
                                      reset_camera=False,lighting=False)
                point_markers.append(value)
            label_anchors.append((item.get('caption', item['name']), value))
            self._row(point_group,f"{item['name']} [{item['source']}]",np.array2string(value,precision=5))
        vector_group = self._row(self.tree,'VECTORS','Actual components · magnitude')
        tips = {item.get('record_id', 0): np.asarray(item['value'],dtype=float)
                for item in self.geo.points[frame] if item['name']=='Calculated tool tip'}
        targets = {item.get('record_id', 0): np.asarray(item['value'],dtype=float)
                   for item in self.geo.points[frame] if item['name']=='Target tool tip'}
        for item in self.geo.vectors[frame]:
            tip = tips.get(item.get('record_id', 0))
            target = targets.get(item.get('record_id', 0))
            value=np.asarray(item['value'],dtype=float)
            magnitude=float(np.linalg.norm(value))
            if magnitude < 1e-12:
                self._row(vector_group,item['name'],'zero vector (no direction)')
                continue
            origin = center
            if frame=='world':
                if item['name']=='Current tool direction' and tip is not None:origin=tip
                elif item['name'] in ('Requested tool direction','Tool-tip position error') and target is not None:origin=target
            if origin is None:
                self._row(vector_group,item['name'],'Direction recorded but no origin; not placed in the 3D scene')
                continue
            # All direction arrows use a chosen visible length; original
            # physical vector components/magnitude are given without scaling.
            length=float(self.arrow_length.value())
            if item['name']=='Tool-tip position error':
                length=magnitude  # physical displacement in millimeters
            color=VECTOR_COLORS.get(item['name'],'#6c39aa')
            direction=value/magnitude
            origin=np.asarray(origin)
            # A sub-pixel error must not create an enormous, artificial cone.
            # Its original physical magnitude is always preserved at right.
            tiny_error = item['name']=='Tool-tip position error' and length < .01
            end=origin+direction*length
            if not tiny_error:
                same_arrow = any(np.linalg.norm(origin-o)<=label_tolerance and
                                 np.linalg.norm(direction-d)<1e-3 and abs(length-l)<label_tolerance
                                 for o,d,l in vector_markers)
                if not same_arrow:
                    arrow=pv.Arrow(start=origin,direction=direction,scale=length,
                                   tip_length=.22,tip_radius=.09,shaft_radius=.03)
                    self.plotter.add_mesh(arrow,color=color,lighting=False,reset_camera=False)
                    vector_markers.append((origin.copy(),direction.copy(),length))
            label_anchors.append((item.get('caption', item['name']),end))
            value_text=f'{np.array2string(value,precision=5)} | {magnitude:.6g}'
            if tiny_error:value_text+=' (too small to draw at this scale)'
            self._row(vector_group,f"{item['name']} [{item['source']}]",value_text)
        path_group = self._row(self.tree,'RECORDED PATHS','Actual sampled coordinates')
        for item in self.geo.paths[frame]:
            points=np.asarray(item['value'])
            if len(points)>1:
                self.plotter.add_mesh(pv.lines_from_points(points),color='#1e6b9a',
                                      line_width=4,reset_camera=False,lighting=False)
            self._row(path_group,item['name'],f'{len(points)} recorded points')
        calc_group = self._row(self.tree,'SOLVER VALUES / CALCULATIONS','Exact recorded arrays and scalars')
        for item in self.geo.calculations:
            self._row(calc_group,item['name'],str(item['value']))
        matrix_group = self._row(self.tree,'MATRICES / JACOBIANS','Not 3D arrows')
        for item in self.geo.matrices:
            if item['key']=='finite_difference_jacobian':
                value=item['value']
                dims=f"{value.get('row_count','?')} × {value.get('column_count','?')} (observed columns: {len(value.get('columns',{}))})"
            else:dims=_shape(item['value'])
            child=self._row(matrix_group,item['name'],dims)
            if item['key']=='finite_difference_jacobian':
                self._row(child,'Provenance',item['value'].get('provenance',''))
                for key, column in item['value'].get('columns',{}).items():
                    self._row(child,'Joint '+key,'d(residual)/d(q) = '+str(column['derivatives']))
            elif item['key']=='jacobian':
                for j,row in enumerate(item['value']):self._row(child,f'Residual component {j}',str(row))
        # Single vtkLabelPlacementMapper: labels now compete for space with
        # each other. Coincident anchors receive ONE combined caption.
        clusters=merge_scene_labels(label_anchors,label_tolerance)
        if clusters:
            self.plotter.add_point_labels(
                np.asarray([group['position'] for group in clusters],dtype=float),
                [group['label'] for group in clusters],
                point_size=0, text_color='#18263b', font_family='arial', font_size=11,
                always_visible=False, show_points=False, shape='rounded_rect',
                fill_shape=True, shape_color='#f2f5f9', shape_opacity=.83,
                margin=3, reset_camera=False)
        self.tree.expandToDepth(1)
        if fit:
            self.plotter.reset_camera()
            positions = [np.asarray(item['value'], dtype=float) for item in self.geo.points[frame]]
            positions += [np.asarray(item['value'], dtype=float)[::max(1,len(item['value'])//512)]
                          for item in self.geo.paths[frame] if len(item['value'])]
            positions = [p.reshape(-1, 3) for p in positions if p.size]
            if positions:
                all_points = np.concatenate(positions)
                lo, hi = all_points.min(axis=0), all_points.max(axis=0)
                center = (lo + hi)/2
                radius = max(float(self.radius.value()), float(self.arrow_length.value()),
                             float(np.linalg.norm(hi-lo))*.65, 1.)
            elif center is not None:
                radius = max(float(self.radius.value()), float(self.arrow_length.value()), 1.)
            if center is not None:
                camera=self.plotter.camera
                camera.focal_point=center.tolist()
                camera.position=(center+np.array([radius*2,-radius*2,radius*1.4])).tolist()
                camera.up=(0,0,1)
        self.plotter.render()
        if self.focus_callback:
            try:
                focus_points = [item['value'] for item in self.geo.points['part']]
                if len(self.records)>1 and len(focus_points)>1:
                    self.focus_callback(focus_points, None)
                else:
                    self.focus_callback(self.geo.focus('part'),
                        next((v['value'] for v in self.geo.vectors['part'] if v['name']=='Surface normal'),None))
            except (RuntimeError,ValueError,TypeError,AttributeError):pass

    def closeEvent(self, event):
        self._closing=True
        if self.focus_callback:
            try:self.focus_callback(None,None)
            except (RuntimeError, ValueError, TypeError,AttributeError):pass
        try:self.plotter.close()
        except (RuntimeError,AttributeError):pass
        super().closeEvent(event)
