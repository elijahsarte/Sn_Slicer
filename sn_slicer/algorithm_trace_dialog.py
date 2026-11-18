"""Record-driven algorithm explorer: pan/zoom projections, playback, nested maths.

No operation-stage registry is required for new algorithm names. Every emitted
record is inspectable; stages with recorded geometry get geometry diagrams and
stages with scalars get a stage-specific data/decision diagram instead.
"""
from __future__ import annotations

import json
import sqlite3
import time
from bisect import bisect_left

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets as W

from .audit import json_value
from .algorithm_trace_playback import (adjacent_evaluation, animated_joints,
    recorded_joint_state, solver_breakdown, stage_story,
    measured_one_axis_difference, operation_reference)
from .algorithm_trace_visual import (trace_geometry, trace_location,
    scalar_details, mathematical_details, subdivision_frame, vector)
from .snapshot import algorithm_trace_window, trace_instruction_at
from .ui_data import display_text, display_data, diagnostic_preview


INK = {'Requested tool tip': '#15966c', 'Calculated tool tip': '#d47812',
       'Segment start': '#477da3', 'Segment end / requested point': '#15966c',
       'Subdivision midpoint': '#ac4cb5'}


class ProjectionCanvas(W.QWidget):
    """Independent 2D orthographic camera, with wheel zoom, drag pan, reset."""
    def __init__(self, axes, parent=None):
        super().__init__(parent)
        self.axes = axes
        self._diagram_geometry = trace_geometry({})
        self.stage = 'Evaluation'
        self.record = {}
        self.progress = 1.
        self.center = np.zeros(2)
        self.span = 1.
        self.offset = QtCore.QPointF(0, 0)
        self._drag = None
        self.setMinimumSize(200, 160)
        self.setMouseTracking(True)
        self.setToolTip('Wheel: zoom at cursor · left-drag: pan · double-click: fit')

    def set_record(self, event, *, phase=None, progress=1., fit=False):
        self.record = event
        self._diagram_geometry = trace_geometry(event)
        self.stage = phase or str(event.get('stage', 'Evaluation')).replace('_', ' ').capitalize()
        self.progress = float(progress)
        if fit:
            self.fit_geometry()
        self.update()

    def fit_geometry(self):
        items = list(self._diagram_geometry['points'].values())
        for _,a,b,kind in self._diagram_geometry['lines']:
            if kind == 'polyline':
                items.extend(a)
            else:
                items.extend((a,b))
        for _,a,v in self._diagram_geometry['vectors']:
            items.extend((a, a+v))
        coords = np.asarray([[p[self.axes[0]], p[self.axes[1]]] for p in items], dtype=float) if items else np.zeros((0,2))
        if len(coords):
            low, high = coords.min(axis=0), coords.max(axis=0)
            self.center = (low+high)/2
            # Keep small geometry readable without inventing an artificial object size.
            self.span = max(float(np.max(high-low))*1.35, 0.01)
        else:
            self.center = np.zeros(2)
            self.span = 1.
        self.offset = QtCore.QPointF(0,0)
        self.update()

    def _scale(self):
        return max(1., min(self.width()-42, self.height()-62)) / max(self.span,1.e-12)

    def project(self, p):
        x,y = self.axes
        scale = self._scale()
        return QtCore.QPointF(self.width()/2+(p[x]-self.center[0])*scale+self.offset.x(),
                              self.height()/2-(p[y]-self.center[1])*scale+self.offset.y())

    def unproject(self, xy):
        scale=self._scale()
        return (self.center[0]+(xy.x()-self.width()/2-self.offset.x())/scale,
                self.center[1]-(xy.y()-self.height()/2-self.offset.y())/scale)

    def wheelEvent(self, e):
        factor=1.3**(e.angleDelta().y()/120.)
        old=self.unproject(e.position())
        self.span=max(1.e-8, min(1.e10, self.span/max(factor,1.e-6)))
        new=self.unproject(e.position())
        self.center += np.asarray(old)-np.asarray(new)
        self.update();e.accept()

    def mousePressEvent(self,e):
        if e.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag = e.position(); self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
            e.accept()

    def mouseMoveEvent(self,e):
        if self._drag is not None:
            delta=e.position()-self._drag
            self.offset += delta
            self._drag=e.position()
            self.update()
        else:
            a,b=self.unproject(e.position())
            axes='XYZ'
            self.setToolTip(f'{axes[self.axes[0]]}: {a:.6g} mm · {axes[self.axes[1]]}: {b:.6g} mm\nWheel zoom · drag pan · double-click fit')
        e.accept()

    def mouseReleaseEvent(self,e):
        self._drag=None;self.unsetCursor();e.accept()

    def mouseDoubleClickEvent(self,e):
        self.fit_geometry();e.accept()

    def paintEvent(self,e):
        p=QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        fg=self.palette().text().color()
        p.fillRect(self.rect(),self.palette().base())
        # Always use NoBrush on boundary and lines. Previously the orange
        # tool-tip marker's brush carried over and flooded the X/Z panel.
        p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        p.setPen(QtGui.QPen(self.palette().mid().color(), 1))
        rect=QtCore.QRectF(1,1,max(1,self.width()-2),max(1,self.height()-2))
        p.drawRect(rect)
        axes='XYZ'
        p.setPen(fg)
        p.drawText(QtCore.QRectF(4,2,self.width()-8,22), QtCore.Qt.AlignmentFlag.AlignCenter,
                   f'{axes[self.axes[0]]} / {axes[self.axes[1]]} · {self._diagram_geometry["frame"]}')
        geometry=self._diagram_geometry
        if not geometry['points'] and not geometry['lines'] and not geometry['vectors']:
            metrics=scalar_details(self.record)
            title, explanation=stage_story(self.record)
            self._paint_process(p, title, explanation, metrics)
            p.end();return
        # Scale tick/grid spacing to a power of ten, independent of world size.
        step = 10.**np.floor(np.log10(max(self.span,1.e-12)/4))
        if max(self.width(),self.height())/max(step*self._scale(),1.e-12) > 18:
            step *= 2
        lo,hi=self.unproject(QtCore.QPointF(0,self.height())) ,self.unproject(QtCore.QPointF(self.width(),0))
        if (hi[0]-lo[0])/step < 30 and (hi[1]-lo[1])/step < 30:
            p.setPen(QtGui.QPen(QtGui.QColor('#d9e0e6'), 1))
            for a in np.arange(np.ceil(lo[0]/step)*step,hi[0]+step*.1,step):
                pt=np.zeros(3);pt[self.axes[0]]=a
                x=self.project(pt).x();p.drawLine(QtCore.QPointF(x,28),QtCore.QPointF(x,self.height()-5))
            for b in np.arange(np.ceil(lo[1]/step)*step,hi[1]+step*.1,step):
                pt=np.zeros(3);pt[self.axes[1]]=b
                y=self.project(pt).y();p.drawLine(QtCore.QPointF(3,y),QtCore.QPointF(self.width()-4,y))
        # For a subdivision, reveal the recorded child edges progressively.
        split=subdivision_frame(self.record,self.progress)
        if split is not None:
            start,mid,end,t=split
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.setPen(QtGui.QPen(QtGui.QColor('#aeb8c1'),2,QtCore.Qt.PenStyle.DashLine))
            p.drawLine(self.project(start),self.project(end))
            for a,b,begin,finish,c in ((start,mid,0.,.5,'#16966c'),(mid,end,.5,1.,'#9856bd')):
                fraction=np.clip((t-begin)/(finish-begin),0,1)
                if fraction>0:
                    p.setPen(QtGui.QPen(QtGui.QColor(c),4))
                    p.drawLine(self.project(a),self.project(a+(b-a)*fraction))
        for label,a,b,kind in geometry['lines']:
            if kind in ('first','second') and split is not None:
                continue
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.setPen(QtGui.QPen(QtGui.QColor('#477da3' if kind in ('source','polyline') else '#c13d57'),2,
                                 QtCore.Qt.PenStyle.DashLine if kind == 'error' else QtCore.Qt.PenStyle.SolidLine))
            if kind == 'polyline':
                for a1,a2 in zip(a[:-1],a[1:]):
                    p.drawLine(self.project(a1),self.project(a2))
            else:
                p.drawLine(self.project(a),self.project(b))
        for label,a,v in geometry['vectors']:
            length=np.linalg.norm(v)
            if length>1.e-12:
                # Draw vector unit length in actual coordinates; its dimension
                # is a direction only and must not be mistaken for mm scale.
                unit=v/length
                end=a+unit*(self.span*.20)
                p.setPen(QtGui.QPen(QtGui.QColor('#168463'),2))
                p.drawLine(self.project(a),self.project(end))
                p.setBrush(QtGui.QColor('#168463'))
                p.drawEllipse(self.project(end),2.5,2.5)
                p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        for label,pt in geometry['points'].items():
            color=QtGui.QColor(INK.get(label,'#9453a7'))
            pos=self.project(pt)
            p.setPen(QtGui.QPen(color,2))
            p.setBrush(color)
            p.drawEllipse(pos,4.5,4.5)
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        p.setPen(fg)
        p.drawText(QtCore.QRectF(5,self.height()-22,self.width()-10,18),
                   QtCore.Qt.AlignmentFlag.AlignRight,
                   f'View span {self.span:.6g} mm · wheel zoom / drag pan / double-click fit')
        p.end()

    def _paint_process(self,p,title,explanation,metrics):
        """Draw an honest process schematic when no coordinates were recorded."""
        fg=self.palette().text().color()
        width=max(1,self.width()-24)
        stages=[('INPUTS', 'Recorded context / source values'),
                ('ALGORITHM', display_text(title)),
                ('DECISION / OUTPUT', 'Recorded result; check data and mathematics below')]
        if metrics:
            stages[0]=(stages[0][0], ' · '.join(f'{k}: {v}' for k,v in metrics[:2]))
            stages[2]=(stages[2][0], ' · '.join(f'{k}: {v}' for k,v in metrics[-2:]))
        available=max(85,self.height()-42)
        box_h=max(24,min(52,(available-30)/3))
        gap=max(2,(available-3*box_h)/2)
        for i,(heading,content) in enumerate(stages):
            y=30+i*(box_h+gap)
            r=QtCore.QRectF(12,y,width,box_h)
            shade=('#e7f1f9','#f6f0df','#eaf5e8')[i]
            p.setBrush(QtGui.QColor(shade))
            p.setPen(QtGui.QPen(QtGui.QColor('#8ca1b0'),1))
            p.drawRoundedRect(r,6,6)
            p.setPen(QtGui.QColor('#25465b'))
            p.drawText(QtCore.QRectF(r.x()+6,y+2,r.width()-12,16),QtCore.Qt.AlignmentFlag.AlignCenter,heading)
            p.setPen(fg)
            p.drawText(QtCore.QRectF(r.x()+6,y+18,r.width()-12,max(0,box_h-19)),
                       int(QtCore.Qt.AlignmentFlag.AlignCenter|QtCore.Qt.TextFlag.TextWordWrap),
                       display_text(content)[:105])
            if i<2:
                middle_x=self.width()/2
                p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                p.setPen(QtGui.QPen(QtGui.QColor('#647c8f'),2))
                top=y+box_h+1
                bottom=top+max(1,gap-3)
                p.drawLine(QtCore.QPointF(middle_x,top),QtCore.QPointF(middle_x,bottom))
                p.drawLine(QtCore.QPointF(middle_x-4,bottom-4),QtCore.QPointF(middle_x,bottom))
                p.drawLine(QtCore.QPointF(middle_x+4,bottom-4),QtCore.QPointF(middle_x,bottom))


class SolverResidualChart(W.QWidget):
    """Actual sampled residual norms, not smoothed or interpolated guesses."""
    def __init__(self,parent=None):
        super().__init__(parent)
        self.values=[]
        self.selected=0
        self.setMinimumHeight(74)
        self.setMaximumHeight(100)

    def set_values(self,values):
        self.values=list(values)
        self.update()

    def paintEvent(self,event):
        p=QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),self.palette().base())
        p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        p.setPen(self.palette().text().color())
        p.drawText(QtCore.QRectF(6,0,self.width()-12,18),
                   QtCore.Qt.AlignmentFlag.AlignLeft,
                   'Solver residual ‖r‖₂ (logarithmic) — recorded sample points')
        good=[(i,v) for i,v in enumerate(self.values) if v is not None and np.isfinite(v)]
        if not good:
            p.drawText(QtCore.QRectF(6,24,self.width()-12,25),
                       QtCore.Qt.AlignmentFlag.AlignLeft,'No numerical residuals recorded in this stage')
            p.end();return
        logs=[(i,np.log10(max(v,1e-14))) for i,v in good]
        lo=min(v for i,v in logs);hi=max(v for i,v in logs)
        spread=max(hi-lo,1e-6)
        left,right,top,bottom=42,self.width()-18,24,self.height()-12
        points=[]
        for i,val in logs:
            x=left+i*(right-left)/max(1,len(self.values)-1)
            y=bottom-(val-lo)/spread*(bottom-top)
            points.append(QtCore.QPointF(x,y))
        p.setPen(QtGui.QPen(QtGui.QColor('#477da3'),2))
        for a,b in zip(points[:-1],points[1:]):p.drawLine(a,b)
        selected=next((i for i,v in logs if i==self.selected),None)
        if selected is not None:
            val=dict(logs)[selected]
            x=left+selected*(right-left)/max(1,len(self.values)-1)
            y=bottom-(val-lo)/spread*(bottom-top)
            p.setPen(QtGui.QPen(QtGui.QColor('#d47812'),2))
            p.setBrush(QtGui.QColor('#d47812'))
            p.drawEllipse(QtCore.QPointF(x,y),4,4)
        p.end()


def _add_math_tree(parent, key, value, depth=0):
    """Expandable nested source record, bounded so huge matrices can't lock Qt."""
    title=display_text(str(key))
    if isinstance(value, dict):
        node=W.QTreeWidgetItem(parent,(title, f'{len(value)} recorded fields'))
        if depth<8:
            for k,v in list(value.items())[:150]:_add_math_tree(node,k,v,depth+1)
        else:
            W.QTreeWidgetItem(node,('More structure','See raw evaluation'))
    elif isinstance(value, (list,tuple)):
        node=W.QTreeWidgetItem(parent,(title, f'{len(value)} values'))
        if len(value)>80:
            W.QTreeWidgetItem(node,('Shape / long array', f'First 32 of {len(value)} values; complete record is in log'))
        for i,v in enumerate(value[:32]):_add_math_tree(node,f'[{i}]',v,depth+1) if depth<6 else None
    else:
        txt=str(value)
        node=W.QTreeWidgetItem(parent,(title,display_text(txt[:240])))
        if len(txt)>240: node.setToolTip(1,txt[:4000])
    return node


class AlgorithmHistoryDialog(W.QDialog):
    """Sequence-aware debugger. Navigation updates parent replay and scene."""
    def __init__(self, reader, selection_sequence, selection_instruction, parent=None,
                 *, count=1, marked_start=None):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose,True)
        self.setWindowTitle('Visual algorithm debugger · Sn Slicer')
        self.resize(1320,930)
        self.reader=reader
        self.anchor_sequence=int(selection_sequence)
        self.anchor_instruction=int(selection_instruction)
        self.marked_start=marked_start
        self.lookback=count
        self.trace=None
        self.groups=[]
        self.samples=[]
        self.events_cache={}
        self.current_event=None
        self.playing=False
        self.timer=QtCore.QTimer(self);self.timer.setInterval(16)
        self.timer.timeout.connect(self.advance)
        self._loading=False
        self._active_sequence=None
        self._source_context_cache={}
        self._tween_start=None
        self._tween_duration=.20
        self._last_pose_frame=0.

        root=W.QVBoxLayout(self)
        root.addWidget(W.QLabel('Select a stage, then step through its real evaluations. Zoom and pan either projection independently.'))
        options=W.QHBoxLayout()
        options.addWidget(W.QLabel('History begins at'))
        self.range_mode=W.QComboBox();self.range_mode.addItems(('Previous N instructions','Marked right-pane instruction'))
        self.range_mode.currentIndexChanged.connect(self.update_mode);options.addWidget(self.range_mode)
        self.count=W.QSpinBox();self.count.setRange(0,1000000);self.count.setValue(count)
        options.addWidget(self.count)
        self.extend=W.QPushButton('Extend backwards');self.extend.clicked.connect(self.extend_backwards);options.addWidget(self.extend)
        self.apply=W.QPushButton('Show range');self.apply.clicked.connect(self.reset_range);options.addWidget(self.apply)
        root.addLayout(options)
        self.caption=W.QLabel();self.caption.setWordWrap(True);root.addWidget(self.caption)
        splitter=W.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.steps=W.QTreeWidget()
        self.steps.setHeaderLabels(('Algorithm / recorded evaluation','Count','Time (s)'))
        self.steps.setColumnWidth(0,320)
        self.steps.currentItemChanged.connect(self.inspect_item)
        self.steps.setUniformRowHeights(True)
        splitter.addWidget(self.steps)
        view=W.QWidget(); layout=W.QVBoxLayout(view)
        self.heading=W.QLabel();self.heading.setWordWrap(True)
        font=self.heading.font();font.setBold(True);self.heading.setFont(font);layout.addWidget(self.heading)
        self.where=W.QLabel('');self.where.setWordWrap(True);layout.addWidget(self.where)
        self.solver_step=W.QLabel('')
        self.solver_step.setWordWrap(True)
        layout.addWidget(self.solver_step)
        self.teaching_caption=W.QLabel('3D illustration: actual machine configuration at each recorded evaluation; intermediate frames are illustrative. Drag to orbit; scroll to zoom.')
        self.teaching_caption.setWordWrap(True)
        layout.addWidget(self.teaching_caption)
        try:
            from .algorithm_trace_3d import AlgorithmTeachingViewport
            self.illustration=AlgorithmTeachingViewport(parent, self) if parent is not None else None
            if self.illustration is not None:
                layout.addWidget(self.illustration,4)
        except (ImportError, RuntimeError, ValueError, OSError) as exc:
            self.illustration=None
            layout.addWidget(W.QLabel('3D GPU viewport unavailable: '+str(exc)))
        canvases=W.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.top_canvas=ProjectionCanvas((0,1)); self.side_canvas=ProjectionCanvas((0,2))
        canvases.addWidget(self.top_canvas);canvases.addWidget(self.side_canvas)
        canvases.setSizes([350,350]);layout.addWidget(canvases,3)
        legend=W.QLabel('● Green: requested point / first subdivision child  ·  ● Orange: calculated tool tip  ·  '
                        '● Purple: midpoint / second child  ·  Blue: source segment  ·  Dashed red: tool-tip error')
        legend.setWordWrap(True);layout.addWidget(legend)
        camera=W.QHBoxLayout()
        fit=W.QPushButton('Fit both views');fit.clicked.connect(self.fit_views);camera.addWidget(fit)
        camera.addWidget(W.QLabel('Each view: wheel zoom · drag pan · double-click fit'))
        camera.addStretch();layout.addLayout(camera)
        self.residual_chart=SolverResidualChart()
        layout.addWidget(self.residual_chart)
        player=W.QHBoxLayout()
        self.restart=W.QPushButton('⟲ Start')
        self.restart.setToolTip('Jump to the first recorded event in this history range, then use Next Evaluation')
        self.restart.clicked.connect(self.jump_start)
        player.addWidget(self.restart)
        self.prev_instruction=W.QPushButton('◀ Instruction')
        self.prev_instruction.clicked.connect(lambda:self.change_instruction(-1))
        player.addWidget(self.prev_instruction)
        self.previous=W.QPushButton('◀ Evaluation');self.previous.setToolTip('Go to the previous actual recorded event, not a sampled keyframe');self.previous.clicked.connect(lambda:self.change_sample(-1));player.addWidget(self.previous)
        self.play=W.QPushButton('▶ Animate');self.play.clicked.connect(self.toggle_play);player.addWidget(self.play)
        self.speed=W.QComboBox()
        self.speed.addItems(['0.5×','1×','2×','4×','8×'])
        self.speed.setCurrentText('2×')
        self.speed.setToolTip('How fast to move between successive actual recorded evaluations')
        player.addWidget(self.speed)
        self.next=W.QPushButton('Evaluation ▶');self.next.setToolTip('Go to the next actual recorded event, even if it is in the following operation');self.next.clicked.connect(lambda:self.change_sample(1));player.addWidget(self.next)
        self.next_instruction=W.QPushButton('Instruction ▶')
        self.next_instruction.clicked.connect(lambda:self.change_instruction(1))
        player.addWidget(self.next_instruction)
        self.progress=W.QSlider(QtCore.Qt.Orientation.Horizontal);self.progress.setRange(0,100)
        self.progress.valueChanged.connect(self.seek_frame);player.addWidget(self.progress,1)
        self.frame_label=W.QLabel('');player.addWidget(self.frame_label);layout.addLayout(player)
        self.description=W.QLabel('');self.description.setWordWrap(True);layout.addWidget(self.description)
        self.math_tree=W.QTreeWidget();self.math_tree.setHeaderLabels(('Algorithm / mathematics','Recorded / calculated value'))
        self.math_tree.header().setSectionResizeMode(0,W.QHeaderView.ResizeMode.ResizeToContents)
        self.math_tree.setMinimumHeight(170)
        layout.addWidget(self.math_tree,2)
        tech=W.QGroupBox('Raw event record (optional)');tech.setCheckable(True);tech.setChecked(False)
        v=W.QVBoxLayout(tech);self.raw=W.QPlainTextEdit();self.raw.setReadOnly(True)
        v.addWidget(self.raw);self.raw.setVisible(False);tech.toggled.connect(self.raw.setVisible)
        layout.addWidget(tech)
        self.scene_button=W.QPushButton('Focus this evaluation in main 3D scene')
        self.scene_button.clicked.connect(self.focus_scene);layout.addWidget(self.scene_button)
        self.center_button=W.QPushButton('Center main 3D camera on highlighted location')
        self.center_button.clicked.connect(self.center_scene);layout.addWidget(self.center_button)
        # Keep 3D, projections, and all controls accessible on short displays.
        scroller=W.QScrollArea()
        scroller.setWidgetResizable(True)
        scroller.setWidget(view)
        splitter.addWidget(scroller)
        splitter.setSizes([345,945]);root.addWidget(splitter,1)
        self.update_mode();self.load_range()

    def update_mode(self,*_):
        marked=self.range_mode.currentIndex()==1
        self.count.setEnabled(not marked);self.extend.setEnabled(not marked)

    def extend_backwards(self):
        self.lookback=min(self.count.maximum(),self.lookback+max(1,self.count.value()))
        self.load_range()

    def reset_range(self):
        self.lookback=self.count.value();self.load_range()

    def load_range(self):
        self.timer.stop();self.playing=False;self.play.setText('▶ Animate')
        start=self.marked_start if self.range_mode.currentIndex()==1 else None
        if self.range_mode.currentIndex()==1 and start is None:
            self.caption.setText('First mark an earlier instruction in the right pane.');return
        try:
            result=algorithm_trace_window(self.reader,self.anchor_sequence,self.anchor_instruction,
                                          previous=self.lookback,start_instruction=start)
        except (sqlite3.Error,OSError,ValueError) as exc:
            self.caption.setText('Could not load trace: '+str(exc));return
        self.trace=result;self.groups=result['groups'];self.events_cache.clear()
        total=sum(g['count'] for g in self.groups)
        text=f'Instructions {result["start_instruction"]+1:,}–{result["end_instruction"]+1:,} · {total:,} evaluations · {len(self.groups):,} distinct algorithm phases'
        if result['truncated']: text+=' · Earlier events omitted by safety limit'
        self.caption.setText(text)
        self._source_context_cache.clear()
        self._active_sequence=None
        self._loading=True
        self.steps.setUpdatesEnabled(False)
        self.steps.clear()
        for i,g in enumerate(self.groups):
            label=display_text(g['phase'])
            item=W.QTreeWidgetItem((label,f'{g["count"]:,}',f'{g["last_elapsed"]:.3f}'))
            item.setData(0,QtCore.Qt.ItemDataRole.UserRole,i)
            item.setToolTip(0,f'{g["first_message"]}\n{g["last_message"]}\nSelect to load sample evaluations')
            if g['level'] in ('ERROR','WARNING'):
                item.setForeground(0,QtGui.QBrush(QtGui.QColor('#c13755' if g['level']=='ERROR' else '#9a600d')))
            self.steps.addTopLevelItem(item)
        self.steps.setUpdatesEnabled(True);self._loading=False
        if self.groups:
            self.steps.setCurrentItem(self.steps.topLevelItem(len(self.groups)-1))
            self.steps.scrollToItem(self.steps.currentItem())
        else:
            self.heading.setText('No evaluations available in this range')

    def group_samples(self,group,limit=52):
        """Index-backed sampling: includes endpoints and evenly spaced records."""
        lo,hi=int(group['first_sequence']),int(group['last_sequence'])
        if group['count']<=limit:
            rows=self.reader.db.execute('SELECT sequence FROM events WHERE sequence BETWEEN ? AND ? ORDER BY sequence',(lo,hi)).fetchall()
            return [r[0] for r in rows]
        samples={lo,hi}
        for sought in np.linspace(lo,hi,limit).astype(int):
            row=self.reader.db.execute('SELECT sequence FROM events WHERE sequence>=? AND sequence<=? ORDER BY sequence LIMIT 1',(int(sought),hi)).fetchone()
            if row:samples.add(row[0])
        return sorted(samples)

    def get_event(self,sequence):
        if sequence not in self.events_cache:
            event=self.reader.event(sequence,arrays=False)
            # Recover only small coordinate arrays for the visible event.
            for container,key in ((event.get('math'),'points'),
                                  (event.get('visual'),'contour'),
                                  (event.get('visual'),'field_points'),
                                  (event.get('visual'),'field_vectors'),
                                  (event.get('visual',{}).get('mesh'),'vertices'),
                                  (event.get('visual',{}).get('deformed_mesh'),'vertices')):
                if isinstance(container,dict) and isinstance(container.get(key),dict) and '$array' in container[key]:
                    try:
                        row=self.reader.db.execute('SELECT length(data) FROM blobs WHERE hash=?',(container[key]['$array'],)).fetchone()
                        if row and row[0]<250000:
                            container[key]=self.reader.decode(container[key])
                    except (ValueError,OSError,sqlite3.Error):pass
            self.events_cache[sequence]=event
            if len(self.events_cache)>90:
                self.events_cache.pop(next(iter(self.events_cache)))
        return self.events_cache[sequence]

    def inspect_item(self,current,previous):
        if current is None or self._loading:return
        item=current
        if item.parent() is not None:
            group_index=int(item.parent().data(0,QtCore.Qt.ItemDataRole.UserRole))
            selection=int(item.data(0,QtCore.Qt.ItemDataRole.UserRole))
        else:
            group_index=int(item.data(0,QtCore.Qt.ItemDataRole.UserRole))
            selection=-1
        self.timer.stop();self.playing=False;self.play.setText('▶ Animate')
        self.group=self.groups[group_index]
        try:self.samples=self.group_samples(self.group)
        except (sqlite3.Error,OSError,ValueError) as exc:
            self.heading.setText(str(exc));return
        if not self.samples:return
        has_split=subdivision_frame(self.get_event(self.samples[0]),1.) is not None
        can_animate=(len(self.samples)>1 or has_split or
                     self.group['last_sequence']<self.trace['end_sequence'])
        self.play.setEnabled(can_animate)
        self.progress.setEnabled(can_animate)
        self.play.setToolTip('Recorded evaluations or an exact subdivided edge' if can_animate else
                             'Only a static diagram was recorded for this operation')
        norms=[]
        for seq in self.samples:
            m=self.get_event(seq).get('math') or {}
            try:
                r=np.asarray(m.get('residual'),dtype=float)
                norms.append(float(np.linalg.norm(r)) if r.ndim==1 and np.isfinite(r).all() else None)
            except (TypeError,ValueError):norms.append(None)
        self.residual_chart.set_values(norms)
        # Reveal independently selectable samples only for the selected group.
        if item.parent() is None:
            if not item.childCount():
                for index,seq in enumerate(self.samples):
                    label=f'Evaluation {seq:,}'
                    child=W.QTreeWidgetItem((label,'', ''))
                    child.setData(0,QtCore.Qt.ItemDataRole.UserRole,index)
                    item.addChild(child)
            sample_index=len(self.samples)-1
        else:sample_index=selection
        self.progress.blockSignals(True)
        self.progress.setRange(0,(len(self.samples)-1)*100 if len(self.samples)>1 else 100)
        self.progress.setValue(sample_index*100 if len(self.samples)>1 else 100)
        self.progress.blockSignals(False)
        self.show_sample(sample_index,fit=True)

    def show_sample(self,index,*,fit=False,fraction=1.,sequence=None):
        if not self.samples:return
        index=max(0,min(len(self.samples)-1,index))
        try:event=self.get_event(self.samples[index] if sequence is None else sequence)
        except (OSError,sqlite3.Error,IndexError,ValueError) as exc:
            self.heading.setText('Record could not be read: '+str(exc));return
        self.current_event=event
        self._active_sequence=int(event['sequence'])
        if self.trace is not None:
            self.previous.setEnabled(event['sequence']>self.trace['after_sequence']+1)
            self.next.setEnabled(event['sequence']<self.trace['end_sequence'])
        title, story=stage_story(event)
        stage=display_text(str(event.get('stage','Evaluation')).replace('_',' ').capitalize())
        self.heading.setText(f'{title} · {stage} · event {event["sequence"]:,}')
        ctx=event.get('context') or {}
        where=' · '.join(f'{k}: {ctx[k]}' for k in ('chunk','layer','contour','instruction','point') if k in ctx)
        self.where.setText('Planning location: '+(where or 'not specified for this event'))
        probe=None
        if event.get('stage')=='ik_iteration' and self.trace is not None:
            previous_sequence=adjacent_evaluation(self.reader.db,event['sequence'],-1,
                             self.trace['after_sequence'],self.trace['end_sequence'])
            if previous_sequence is not None:
                previous=self.get_event(previous_sequence)
                probe=measured_one_axis_difference(previous,event,self.machine_axes())
        if probe is not None:
            note=('Tiny one-axis change (consistent with a finite-difference probe)' if probe['small_probe_like']
                else 'One-axis change measured between consecutive residual evaluations')
            self.solver_step.setText(f'{note}: Δ{probe["axis"]} = {probe["joint_difference"]:.10g}. '
                'Expand “measured residual difference” under Equations to see how the residual responds.')
        elif event.get('stage')=='ik_iteration':
            self.solver_step.setText('The optimizer evaluates this joint vector. A function evaluation is not necessarily an accepted optimization update.')
        else:self.solver_step.setText('')
        self.top_canvas.set_record(event,phase=self.group['phase'],progress=fraction,fit=fit)
        self.side_canvas.set_record(event,phase=self.group['phase'],progress=fraction,fit=fit)
        self.frame_label.setText(f'event {event["sequence"]:,} · {event["elapsed"]:.3f} s')
        self.residual_chart.selected=index;self.residual_chart.update()
        geometry=trace_geometry(event)
        if subdivision_frame(event,fraction) is not None:
            explanation='Recorded geometric split: original segment → first child → second child. Playback reveals recorded geometry, not an additional optimization iteration.'
        elif geometry['points'] or geometry['lines']:
            explanation='Geometry is projected from this exact recorded evaluation; the orange/green points may coincide when the solver converges. Projections are independent, zoomable views.'
        else:
            explanation='No drawable coordinates were logged for this event. The diagram displays its recorded scalar inputs/results. Expand the mathematics below to inspect the actual values.'
        self.description.setText(story+'\n\n'+display_text(str(event.get('message','')))+'\n'+explanation)
        explain=solver_breakdown(event)
        if explain and 'objective' in explain:
            self.teaching_caption.setText('3D pose solver · joint vector q moves the ACTUAL machine assembly. '
                f'Weighted sum of squared errors = {explain["objective"]:.6g}; '
                'green target, orange nozzle, red position-error line, green/orange normal directions. '
                'Each logged state may be a Jacobian probe—not necessarily an accepted step. Drag to orbit, wheel to zoom.')
        else:
            self.teaching_caption.setText(story+' · Actual recorded world/part geometry is shown in 3D. '
                'Any interpolation between records is for visual continuity only.')
        self.math_tree.setUpdatesEnabled(False)
        self.math_tree.clear()
        overview=W.QTreeWidgetItem(self.math_tree,('1 · Decision and context','Expand for location and outcome'))
        _add_math_tree(overview,'Stage',event.get('stage'))
        _add_math_tree(overview,'Description',display_text(event.get('message','')))
        _add_math_tree(overview,'Location / instruction',ctx)
        derived=W.QTreeWidgetItem(self.math_tree,('2 · Equations and substituted results','Derived solely from recorded values'))
        formulas=mathematical_details(event)
        if not formulas:
            _add_math_tree(derived,'Not enough inputs','No exact numerical derivation was recorded for this event.')
        for name,value in formulas:_add_math_tree(derived,name,value)
        reference=operation_reference().get(event.get('stage'))
        if reference is not None:
            guided=W.QTreeWidgetItem(derived,('Plain-language operation reference', 'Expand for meaning and math'))
            _add_math_tree(guided,'What this stage does',reference['summary'])
            _add_math_tree(guided,'Mathematics for this operation family (not necessarily used by this event)',reference['general_math'])
        ik=solver_breakdown(event)
        if ik is not None:
            record=W.QTreeWidgetItem(derived,('IK objective: step by step', 'Expand to see each weighted term'))
            for name,equation,raw,weighted,square in ik['terms']:
                _add_math_tree(record, name, {'formula': equation, 'unweighted_difference': raw,
                            'weighted_residual': weighted, 'contribution_to_sum_of_squares': square})
            for key in ('objective','residual_norm','residual_length'):
                if key in ik:_add_math_tree(record,key,ik[key])
            for note in ik['notes']:_add_math_tree(record,'How the solver works',note)
            if probe is not None:
                _add_math_tree(record,'Measured residual difference',probe)
            if self.machine_axes():
                q=recorded_joint_state(event,len(self.machine_axes()))
                if q is not None:
                    _add_math_tree(record,'Proposed joint coordinates',dict(zip(self.machine_axes(),q.tolist())))
        for n,title,key in ((3,'Recorded geometric inputs','visual'),(4,'Recorded mathematical inputs / outputs','math'),
                             (5,'Algorithm decisions / results','data')):
            root=W.QTreeWidgetItem(self.math_tree,(f'{n} · {title}', 'Click to inspect'))
            for k,v in (event.get(key) or {}).items():_add_math_tree(root,k,v)
        self.math_tree.setUpdatesEnabled(True)
        self.raw.setPlainText(json.dumps(display_data(json_value(diagnostic_preview(event))),ensure_ascii=False,indent=2)[:95000])
        if self.illustration is not None:
            try:
                self.illustration.set_event(self._with_source_segment(event),progress=fraction)
            except (RuntimeError, ValueError, TypeError) as exc:
                self.teaching_caption.setText('3D frame unavailable: '+str(exc))
        if getattr(self, '_focused_sequence', None) != event['sequence']:
            self._focused_sequence=event['sequence']
            self.focus_scene()

    def _with_source_segment(self,event):
        """Recover actual source segment for numerical solver evaluations.

        The source segment was recorded earlier than the IK samples and is
        intentionally kept in part coordinates (NOT overlaid onto world tips).
        """
        loc=trace_location(event)
        if loc['start'] is not None and loc['end'] is not None:
            return event
        ctx=event.get('context') or {}
        key=(ctx.get('chunk'),ctx.get('layer'),ctx.get('contour'),ctx.get('instruction'))
        if key not in self._source_context_cache:
            try:
                row=self.reader.db.execute(
                    "SELECT sequence FROM events WHERE stage='segment_begin' AND sequence<=? "
                    'ORDER BY sequence DESC LIMIT 1',(event['sequence'],)).fetchone()
                if row is not None:
                    found=self.get_event(int(row[0]))
                    check=found.get('context') or {}
                    if key==(check.get('chunk'),check.get('layer'),check.get('contour'),check.get('instruction')):
                        self._source_context_cache[key]=trace_location(found)
                    else:self._source_context_cache[key]=None
                else:self._source_context_cache[key]=None
            except (OSError,sqlite3.Error,ValueError):
                self._source_context_cache[key]=None
        source=self._source_context_cache[key]
        if source is None:return event
        augmented={**event,'math':dict(event.get('math') or {})}
        if source['start'] is not None:
            augmented['math'].setdefault('source_start',source['start'].tolist())
        if source['end'] is not None:
            augmented['math'].setdefault('source_end',source['end'].tolist())
        return augmented

    def jump_start(self):
        """Avoid the confusing initial situation of being at the final failure."""
        if self.groups:
            self.timer.stop();self.playing=False;self.play.setText('▶ Animate')
            self._select_exact_sequence(self.groups[0]['first_sequence'])

    def machine_axes(self):
        main=self.parent()
        return [axis.name for axis in main.machine.axes] if main is not None and getattr(main,'machine',None) else []

    def seek_frame(self,value):
        if not self.samples:return
        if len(self.samples)==1:
            self.show_sample(0,fraction=value/100.)
            return
        index=min(len(self.samples)-1,value//100)
        fraction=(value%100)/100. if index<len(self.samples)-1 else 1.
        self.show_sample(index,fraction=fraction)

    def change_instruction(self,direction):
        """Navigate committed commands without mistaking evaluation indices for commands."""
        if not self.current_event or not self.groups:return
        current=trace_instruction_at(self.reader,self.current_event['sequence'],self.current_event)
        target=current+direction
        if target<self.trace['start_instruction'] or target>self.trace['end_instruction']:
            self.frame_label.setText('Instruction boundary reached')
            return
        row=self.reader.db.execute('SELECT sequence FROM instructions WHERE idx=?',(target,)).fetchone()
        if row is None:
            if target==self.anchor_instruction:sequence=self.anchor_sequence
            else:
                self.frame_label.setText('No committed instruction exists at this index')
                return
        else:sequence=int(row[0])
        self._select_exact_sequence(sequence)

    def _select_exact_sequence(self,sequence):
        """Display any event, including those omitted from the 52-keyframe slider."""
        if sequence is None or not self.groups:return
        ends=[g['last_sequence'] for g in self.groups]
        group_index=min(len(ends)-1,bisect_left(ends,int(sequence)))
        if group_index<0:return
        item=self.steps.topLevelItem(group_index)
        was_playing=self.playing
        if self.steps.currentItem() is not item:
            # Inspect changes the sparse keyframe set for this phase.
            self.steps.setCurrentItem(item)
            self.steps.scrollToItem(item)
        seq=int(sequence)
        index=max(0,bisect_left(self.samples,seq)-1) if self.samples else 0
        self.show_sample(index,sequence=seq)
        if was_playing:
            self.playing=True
            self.play.setText('Ⅱ Pause')
        # Slider remains a coarse *seek*; it never determines button stepping.
        if self.samples:
            self.progress.blockSignals(True)
            self.progress.setValue(index*100)
            self.progress.blockSignals(False)

    def change_sample(self,direction,*,keep_playing=False):
        if self.current_event is None or self.trace is None:return
        if not keep_playing:
            self.timer.stop();self.playing=False;self.play.setText('▶ Animate')
        sequence=adjacent_evaluation(self.reader.db,self.current_event['sequence'],direction,
                           self.trace['after_sequence'],self.trace['end_sequence'])
        if sequence is None:
            self.frame_label.setText('End of recorded history' if direction>0 else 'Beginning of recorded history')
            return
        self._select_exact_sequence(sequence)

    def toggle_play(self):
        if self.playing:
            self.timer.stop();self.playing=False;self.play.setText('▶ Animate')
            return
        if not self.current_event:return
        self.playing=True
        self._tween_start=None
        self.play.setText('Ⅱ Pause')
        self.timer.start()

    def advance(self):
        """Render at up to 60 FPS; main scene at 30 to avoid GPU contention."""
        if not self.current_event:return
        now=time.perf_counter()
        if self._tween_start is None:
            next_sequence=adjacent_evaluation(self.reader.db,self.current_event['sequence'],1,
                              self.trace['after_sequence'],self.trace['end_sequence'])
            if next_sequence is None:
                # Last step can still illustrate exact recorded midpoint split.
                split=subdivision_frame(self.current_event,1.)
                if split is None:
                    self.toggle_play()
                    self.frame_label.setText('End of recorded history')
                    return
                self._tween_next=None
                self._tween_duration=.75
            else:
                self._tween_next=self.get_event(next_sequence)
                self._tween_duration=(1.2 if subdivision_frame(self.current_event,1.) is not None else .18) / float(self.speed.currentText().rstrip('×'))
            self._tween_from=self.current_event
            self._tween_start=now
        t=min(1.,(now-self._tween_start)/self._tween_duration)
        before=self._tween_from
        after=self._tween_next
        main=self.parent()
        axes=self.machine_axes()
        qa=recorded_joint_state(before,len(axes)) if axes else None
        qb=recorded_joint_state(after,len(axes)) if axes and after is not None else None
        if subdivision_frame(before,t) is not None:
            for canvas in (self.top_canvas,self.side_canvas):
                canvas.progress=t;canvas.update()
            if self.illustration is not None:
                try:self.illustration.set_event(self._with_source_segment(before),progress=t)
                except (RuntimeError,ValueError,TypeError):pass
            if main is not None and hasattr(main,'viewport'):
                main.viewport.preview_trace_subdivision(t)
            self.teaching_caption.setText('Source subdivision: gray original edge A→B; green A→M; purple M→B. '
                'The two child edges and midpoint come directly from this logged event, including a true arc midpoint when applicable.')
        elif qa is not None and qb is not None:
            # Explicit visual interpolation, NOT a SciPy solver evaluation.
            q=animated_joints(qa,qb,t)
            if self.illustration is not None:
                try:self.illustration.set_event(self._with_source_segment(before),q=q,previous_q=qa)
                except (RuntimeError,ValueError,TypeError):pass
            if main is not None and hasattr(main,'preview_trace_pose') and now-self._last_pose_frame>=1/30.:
                main.preview_trace_pose(q)
                self._last_pose_frame=now
            self.teaching_caption.setText('Orange: calculated nozzle · Green: target · Purple: previous recorded nozzle pose. '
                'The machine is tweening between TWO actual logged evaluations; only endpoints are solver samples. '
                'Scroll to zoom / drag to orbit.')
        elif after is None:
            for canvas in (self.top_canvas,self.side_canvas):
                canvas.progress=t;canvas.update()
            if self.illustration is not None:
                try:self.illustration.set_event(self._with_source_segment(before),progress=t)
                except (RuntimeError,ValueError,TypeError):pass
        if t>=1.:
            self._tween_start=None
            if after is None:
                self.toggle_play()
            else:
                self._select_exact_sequence(after['sequence'])
                # Group changes may stop the timer; restart only if playback is active.
                if self.playing and not self.timer.isActive():self.timer.start()

    def fit_views(self):
        self.top_canvas.fit_geometry();self.side_canvas.fit_geometry()

    def focus_scene(self):
        if self.current_event is not None and self.parent() is not None:
            self.parent().show_trace_scene(self.current_event)

    def center_scene(self):
        if self.current_event is not None and self.parent() is not None:
            self.parent().show_trace_scene(self.current_event,center_camera=True)

    def closeEvent(self,event):
        self.timer.stop()
        self.reader.close()
        if self.illustration is not None:
            try:self.illustration.close()
            except (RuntimeError,AttributeError):pass
        if self.parent() is not None:
            self.parent()._trace_highlight_seq=None
            self.parent()._trace_replay_seq=None
            self.parent()._trace_scene_seq=None
        if self.parent() is not None and getattr(self.parent(),'_trace_dialog',None) is self:
            self.parent()._trace_dialog=None
        if self.parent() is not None and hasattr(self.parent(),'viewport'):
            try:
                self.parent().viewport.clear_trace_focus()
                self.parent().viewport.redraw()
            except RuntimeError:
                pass
        super().closeEvent(event)
