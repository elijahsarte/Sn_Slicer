"""GPU-rendered, interactive 3D teaching viewport for logged algorithm states.

Actual machine assembly comes from the currently loaded machine profile. A pose
at a logged q uses exact forward kinematics. Inter-frame motion is an explicitly
illustrative display tween, never a claimed optimizer iteration.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6 import QtCore, QtWidgets as W

from .algorithm_trace_playback import recorded_joint_state
from .algorithm_trace_visual import trace_location, choose
from .geometry import geometry_mesh
from .math3d import transform_points


class AlgorithmTeachingViewport(W.QFrame):
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.kinematics = getattr(main_window.viewport, 'kinematics', None)
        self.machine = getattr(main_window, 'machine', None)
        self.actors = {}
        self.marker_actors = {}
        self.strokes = {}
        self._current_event = None
        self._last_q = None
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        self.plotter = QtInteractor(self, auto_update=False)
        layout.addWidget(self.plotter.interactor)
        self.plotter.set_background('#f2f6fa', top='#ffffff')
        self.plotter.add_axes(color='#4d6276')
        self.plotter.enable_trackball_style()
        self.plotter.enable_parallel_projection()
        self.plotter.view_isometric()
        self._build_scene()
        self.setMinimumHeight(240)
        self.setToolTip('3D machine and actual recorded geometry. Drag to rotate; scroll to zoom; Shift+drag to pan. Between-record frames are illustrative interpolation.')

    def _build_scene(self):
        from .gui import polydata
        if self.machine is not None:
            for component in self.machine.components:
                try:
                    geometry = geometry_mesh(component.geometry)
                    if geometry is None:
                        continue
                    mesh = geometry if isinstance(geometry, pv.PolyData) else polydata(geometry)
                    actor = self.plotter.add_mesh(mesh, color=component.color,
                        opacity=.38 if component.name == self.machine.bed else .78,
                        lighting=True, smooth_shading=False, render=False,
                        reset_camera=False, name='algorithm-component-'+component.name)
                    self.actors[component.name] = actor
                except (ValueError, RuntimeError, OSError):
                    continue
            # Show the actual part shape if it is small enough for a second
            # graphics context; otherwise use its truthful bounding envelope.
            document = getattr(self.main_window, 'document', None)
            if document is not None:
                try:
                    mesh = document.mesh
                    if len(mesh.faces) <= 50000:
                        visual = polydata(mesh)
                    else:
                        lo, hi = np.asarray(mesh.bounds, dtype=float)
                        visual = pv.Box(bounds=(lo[0],hi[0],lo[1],hi[1],lo[2],hi[2]))
                    self.part_actor = self.plotter.add_mesh(visual, style='wireframe',
                        color='#8094aa', opacity=.23, lighting=False,
                        reset_camera=False, render=False)
                    self.part_envelope_only = len(mesh.faces) > 50000
                except (ValueError, TypeError, RuntimeError):
                    self.part_actor = None
        for key, color, scale in (
            ('target','#00a783',1.2), ('tip','#e88416',1.1),
            ('previous','#8f68bd',.65), ('source_a','#477da3',.7),
            ('source_b','#15966c',.7), ('midpoint','#a153b3',.75)):
            sphere = pv.Sphere(radius=scale, theta_resolution=12, phi_resolution=10)
            actor = self.plotter.add_mesh(sphere, color=color, lighting=False,
                                          reset_camera=False, render=False,
                                          name='alg-marker-'+key)
            actor.visibility = False
            self.marker_actors[key] = actor
        for key,color,width in (
            ('error','#d23e5c',5), ('target_normal','#13966d',4),
            ('tool_normal','#db861a',4), ('source','#7b8d9c',3),
            ('child_1','#13966d',7), ('child_2','#9951c0',7)):
            mesh = pv.PolyData(np.zeros((2,3),dtype=float),
                               lines=np.array([2,0,1],dtype=np.int64))
            actor = self.plotter.add_mesh(mesh, color=color, line_width=width,
                           render_lines_as_tubes=True, lighting=False,
                           reset_camera=False, render=False, name='alg-line-'+key)
            actor.visibility = False
            self.strokes[key] = (mesh,actor)
        self.plotter.reset_camera()
        self.plotter.render()

    def _marker(self,key,position):
        actor = self.marker_actors[key]
        if position is None:
            actor.visibility = False
            return
        arr = np.asarray(position, dtype=float)
        if arr.shape != (3,) or not np.isfinite(arr).all():
            actor.visibility = False
            return
        transform = np.eye(4)
        transform[:3,3] = arr
        actor.user_matrix = transform
        actor.visibility = True

    def _stroke(self,key,a,b):
        mesh,actor = self.strokes[key]
        if a is None or b is None:
            actor.visibility=False
            return
        pts=np.asarray([a,b],dtype=float)
        if pts.shape!=(2,3) or not np.isfinite(pts).all() or np.linalg.norm(pts[1]-pts[0])<1e-10:
            actor.visibility=False
            return
        mesh.points = pts
        mesh.Modified()
        actor.visibility=True

    def set_event(self,event, *, q=None, progress=1.0, previous_q=None):
        """Update existing OpenGL actors, never rebuild the scene per frame."""
        self._current_event = event
        m=event.get('math') or {}
        if not isinstance(m,dict):m={}
        if q is None and self.machine is not None:
            q=recorded_joint_state(event,len(self.machine.axes))
        pose=None
        if q is not None and self.kinematics is not None:
            try:
                pose=self.kinematics.forward(q)
                self._last_q=np.asarray(q,dtype=float)
                for name,actor in self.actors.items():
                    actor.user_matrix=pose.frames[name]
                if getattr(self,'part_actor',None) is not None:
                    self.part_actor.user_matrix=pose.frames[self.machine.bed]
            except (ValueError, TypeError):
                pose=None
        target=choose(m,('target','target_world'))
        tip=choose(m,('TCP','tcp_world'))
        if pose is not None and tip is not None:
            # At a tweened q the exact FK tip is authoritative, never linearly
            # interpolate logged TCP (that would be geometrically false).
            tip=pose.tip
        elif tip is None and pose is not None and event.get('stage') in ('ik_iteration','ik_candidate'):
            tip=pose.tip
        self._marker('target',target)
        self._marker('tip',tip)
        self._stroke('error',target,tip)
        normal=choose(m,('target_up',))
        tool_up=choose(m,('tool_up',))
        if pose is not None and tool_up is not None:tool_up=pose.up
        self._stroke('target_normal',target,target+normal*8 if target is not None and normal is not None else None)
        self._stroke('tool_normal',tip,tip+tool_up*8 if tip is not None and tool_up is not None else None)
        if previous_q is not None and self.kinematics is not None:
            try:self._marker('previous',self.kinematics.forward(previous_q).tip)
            except (TypeError,ValueError):self._marker('previous',None)
        else:self._marker('previous',None)
        where=trace_location(event)
        a,b,mid=where['start'],where['end'],where['midpoint']
        if pose is not None:
            bed=pose.frames[self.machine.bed]
            if a is not None:a=transform_points(bed,a)
            if b is not None:b=transform_points(bed,b)
            if mid is not None:mid=transform_points(bed,mid)
        self._marker('source_a',a)
        self._marker('source_b',b)
        self._marker('midpoint',mid)
        self._stroke('source',a,b)
        if a is not None and b is not None and mid is not None:
            fraction=float(np.clip(progress,0.,1.))
            self._stroke('child_1',a,a+(mid-a)*min(1.,fraction*2))
            self._stroke('child_2',mid,mid+(b-mid)*max(0.,min(1.,(fraction-.5)*2)))
        else:
            self._stroke('child_1',None,None);self._stroke('child_2',None,None)
        self.plotter.render()

    def close(self):
        try:self.plotter.close()
        except (RuntimeError,AttributeError):pass
        return super().close()
