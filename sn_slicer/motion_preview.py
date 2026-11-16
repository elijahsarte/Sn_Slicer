import numpy as np
from PySide6 import QtCore, QtWidgets as W
from .windowing import ResponsiveDialog
from .kinematics import Kinematics
from .machine_verification import MachineReport, machine_key

class MotionPreview(ResponsiveDialog):
    preferred_size=(900,650)
    def __init__(self,machine,component,selected,parent):
        super().__init__(parent)
        from .gui import Viewport
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.machine=machine.model_copy(deep=True); self.component=component
        ancestors={component}; current=component
        while current != "world":
            current=next(c.parent for c in machine.components if c.name==current); ancestors.add(current)
        self.indices=[i for i,a in enumerate(machine.axes) if a.component in ancestors] if selected is None else [selected[0]]
        if selected is not None: self.machine.axes[selected[0]].transforms=[self.machine.axes[selected[0]].transforms[selected[1]]]
        self.setWindowTitle(('Preview operation: ' if selected is not None else 'Preview component: ')+component)
        layout=W.QVBoxLayout(self); self.label=W.QLabel(); layout.addWidget(self.label)
        self.verification = MachineReport(machine_key(self.machine), machine=self.machine.model_dump(),
            coverage="Geometry animation only; verification runs when saving the configuration.")
        self.warning_keys = set()
        self.warning = W.QLabel(); self.warning.setWordWrap(True)
        warning_font = self.warning.font(); warning_font.setBold(True); self.warning.setFont(warning_font)
        self.warning.hide()
        self.warning_details = W.QPushButton("Verification details")
        self.warning_details.setIcon(self.style().standardIcon(W.QStyle.StandardPixmap.SP_MessageBoxWarning))
        self.warning_details.clicked.connect(self.show_verification)
        self.warning_details.hide()
        parents = {c.name: c.parent for c in machine.components}
        def follows(name):
            while name != "world":
                name = parents[name]
                if name == component: return True
            return False
        following = [c.name for c in machine.components if c.name != component and follows(c.name)]
        self.following = W.QLabel("Attached components following this frame: "+(", ".join(following) or "none"))
        self.following.setWordWrap(True); layout.addWidget(self.following)
        self.view=Viewport(self); layout.addWidget(self.view); self.view.set_machine(self.machine)
        self.kin=Kinematics(self.machine); self.phase=0
        self.marker=self.view.plotter.add_mesh(__import__('pyvista').Sphere(radius=2),color='red',reset_camera=False)
        points=[]
        for i in self.indices:
            for value in np.linspace(machine.axes[i].minimum,machine.axes[i].maximum,40):
                q=self.kin.home.copy(); q[i]=value; points.append(self.kin.forward(q).frames[component][:3,3])
        if points:
            points=np.asarray(points); self.view.plotter.add_points(points,color='red',point_size=4,render_points_as_spheres=True)
        self.view.plotter.reset_camera()
        self.timer=QtCore.QTimer(self); self.timer.timeout.connect(self.safe_advance); self.timer.start(33); self.advance()
    def safe_advance(self):
        try: self.advance()
        except Exception as exc:
            self.timer.stop()
            self.label.setText(f"Preview stopped at step {self.phase}: {exc}")
            self.warning.setText("WARNING: invalid motion. Correct its expression, pivot or limits before continuing.")
    def advance(self):
        q=self.kin.home.copy(); index=(self.phase//180)%max(1,len(self.indices)); u=(self.phase%180)/90; u=u if u<=1 else 2-u
        if self.indices:
            i=self.indices[index]; a=self.machine.axes[i]; q[i]=a.minimum+(a.maximum-a.minimum)*u
            self.label.setText(f'{self.component} / {a.component}: {a.name} = {q[i]:.3f} {a.unit}   [{a.minimum:g}, {a.maximum:g}]')
        else:self.label.setText('Static component: no independent motion')
        self.view.update_joints(q); self.marker.user_matrix=self.kin.forward(q).frames[self.component]
        self.view.plotter.render(); self.phase+=1
    def show_verification(self):
        from .machine_editor_checks import show_machine_report
        show_machine_report(self, self.verification)
    def closeEvent(self,event):
        self.timer.stop(); self.view.plotter.close(); super().closeEvent(event)
