"""Dimension outlines in part coordinates and numerical machine-space axes."""
import weakref
import numpy as np
import pyvista as pv

from .math3d import transform_points


class ViewGuides:
    def __init__(self, plotter):
        self.plotter = plotter
        self.dimensions = True
        self.axes = True
        self.bounds = None
        self.outline = None
        self.labels = []
        self.positions = []
        self.matrix = np.eye(4)
        self.axes_actor = None
        self.bed_bounds = np.array([[-110,-110,-8],[110,110,0.]])
        self.axis_items=[]; self.axis_key=None
        owner=weakref.ref(self)
        def camera_changed(*_):
            guide=owner()
            if guide is not None: guide.refresh_axes()
        self.camera_observer=plotter.camera.AddObserver("ModifiedEvent", camera_changed)

    def set_model(self, mesh):
        if self.outline is not None:
            self.plotter.remove_actor(self.outline, render=False)
        for label, _ in self.labels:
            self.plotter.remove_actor(label, render=False)
        self.labels, self.positions = [], []
        self.bounds = mesh.bounds.copy()
        low, high = self.bounds
        pad = max(1., np.max(high-low)*.08)
        lines = []
        for axis, name in enumerate('XYZ'):
            a = low-np.full(3, pad)
            b = a.copy()
            a[axis], b[axis] = low[axis], high[axis]
            lines.extend((a, b))
            for endpoint in (a, b):
                tick = np.zeros(3); tick[(axis+1)%3] = pad*.15
                lines.extend((endpoint-tick, endpoint+tick))
            label_points = pv.PolyData(np.array([(a+b)/2]))
            label = self.plotter.add_point_labels(label_points, [f'{name}  {high[axis]-low[axis]:.3f} mm'],
                always_visible=True, show_points=False, font_family='arial', font_size=14, text_color='#243447',
                shape_color='white', shape_opacity=.85, render=False, reset_camera=False)
            self.labels.append((label, label_points))
            self.positions.append((a+b)/2)
        data = pv.PolyData(np.array(lines))
        data.lines = np.column_stack((np.full(len(lines)//2, 2), np.arange(len(lines)).reshape(-1, 2))).ravel()
        data.verts=np.empty(0,dtype=int)
        self.outline = self.plotter.add_mesh(data, color='#50687d', line_width=1.5, render=False,
                                             reset_camera=False, pickable=False)
        self.update(self.matrix)

    def update(self, matrix):
        self.matrix = matrix
        if self.outline is None:
            self.refresh_axes(); return
        self.outline.user_matrix = matrix
        self.outline.visibility = self.dimensions
        for (label, points), position in zip(self.labels, transform_points(matrix, np.array(self.positions))):
            points.points = np.array([position])
            label.SetVisibility(self.dimensions)
        self.refresh_axes()

    def set_bed(self, mesh):
        if mesh is not None: self.bed_bounds=mesh.bounds.copy()
        self.axis_key=None; self.refresh_axes()

    def refresh_axes(self):
        if not hasattr(self, 'axis_items'): return
        camera=self.plotter.camera
        span=2*camera.parallel_scale if camera.parallel_projection else np.linalg.norm(np.array(camera.position)-camera.focal_point)*.55
        span=max(.01,float(span)); power=10**np.floor(np.log10(span/8)); fraction=span/8/power
        step=power*(1 if fraction<1.5 else 2 if fraction<3.5 else 5 if fraction<7.5 else 10)
        extent=max(float(np.max(np.abs(self.bed_bounds))),span)*1.2
        extent=np.ceil(extent/step)*step
        focus=transform_points(np.linalg.inv(self.matrix),np.array(camera.focal_point))
        key=(step,extent,self.axes,tuple(np.floor(focus/step)),self.matrix.tobytes())
        if key==self.axis_key:return
        self.axis_key=key
        for actor in self.axis_items:self.plotter.remove_actor(actor,render=False)
        self.axis_items=[]; lines=[]; positions=[]; labels=[]
        # Fixed bed-origin axes. Tick density follows the visible camera scale.
        values=None
        for axis in range(3):
            a=np.zeros(3); b=np.zeros(3); a[axis]=-extent; b[axis]=extent; lines.extend((a,b))
            values=np.arange(np.floor((focus[axis]-span)/step),np.ceil((focus[axis]+span)/step)+1)*step
            for value in values:
                p=np.zeros(3); p[axis]=value; tick=np.zeros(3); tick[(axis+1)%3]=span*.006
                lines.extend((p-tick,p+tick)); positions.append(p+tick*2); labels.append(f'{"XYZ"[axis]} {value:g}')
        for axis in (0,1):
            for value in np.arange(np.floor((focus[axis]-span)/step),np.ceil((focus[axis]+span)/step)+1)*step:
                a=np.zeros(3); b=np.zeros(3); a[axis]=b[axis]=value
                a[1-axis]=focus[1-axis]-span; b[1-axis]=focus[1-axis]+span; lines.extend((a,b))
        data=pv.PolyData(transform_points(self.matrix,np.array(lines))); data.lines=np.column_stack((np.full(len(lines)//2,2),np.arange(len(lines)).reshape(-1,2))).ravel()
        data.verts=np.empty(0,dtype=int)
        actor=self.plotter.add_mesh(data,color='#687c90',line_width=1,render=False,reset_camera=False,pickable=False); actor.SetUseBounds(False); actor.visibility=self.axes
        self.axes_actor=actor; self.axis_items.append(actor)
        label=self.plotter.add_point_labels(transform_points(self.matrix,np.array(positions)),labels,show_points=False,always_visible=False,font_family='arial',font_size=11,shape=None,text_color='#334455',render=False,reset_camera=False)
        label.SetVisibility(self.axes); label.SetUseBounds(False); self.axis_items.append(label)

    def set_visible(self, name, visible):
        setattr(self, name, visible)
        self.update(self.matrix)
        self.plotter.render()
