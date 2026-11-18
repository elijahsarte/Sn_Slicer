import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets as W

class ViewCube(W.QWidget):
    def __init__(self,parent,plotter):
        super().__init__(parent); self.plotter=plotter; self.faces=[]; self.setFixedSize(120,120)
        parent.installEventFilter(self); self.timer=QtCore.QTimer(self); self.timer.timeout.connect(self.update); self.timer.start(150); self.show(); self.raise_()
    def hideEvent(self,event):
        self.timer.stop(); super().hideEvent(event)
    def showEvent(self,event):
        self.timer.start(150); super().showEvent(event)
    def eventFilter(self,obj,event):
        if event.type()==QtCore.QEvent.Type.Resize:self.move(max(0,obj.width()-125),5)
        return False
    def paintEvent(self,event):
        camera=self.plotter.camera; direction=np.array(camera.position)-np.array(camera.focal_point); direction/=max(np.linalg.norm(direction),1e-10)
        right=np.cross(np.array(camera.up),direction); right/=max(np.linalg.norm(right),1e-10); up=np.cross(direction,right)
        painter=QtGui.QPainter(self); painter.setFont(QtGui.QFont('Segoe UI', 9)); painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing); self.faces=[]
        for axis,names in enumerate((('LEFT','RIGHT'),('FRONT','BACK'),('BOTTOM','TOP'))):
            for sign,name in zip((-1,1),names):
                normal=np.eye(3)[axis]*sign
                if normal@direction<=0:continue
                other=[i for i in range(3) if i!=axis]; vertices=[]
                for a,b in ((-1,-1),(1,-1),(1,1),(-1,1)):
                    v=normal.copy(); v[other]=[a,b]; vertices.append(QtCore.QPointF(60+v@right*30,60-v@up*30))
                polygon=QtGui.QPolygonF(vertices); painter.setBrush(QtGui.QColor(210+int(30*(normal@direction)),220,230)); painter.setPen(QtGui.QColor('gray')); painter.drawPolygon(polygon)
                painter.setPen(QtGui.QColor('black')); painter.drawText(polygon.boundingRect(),QtCore.Qt.AlignmentFlag.AlignCenter,name); self.faces.append((polygon,normal))
    def mouseDoubleClickEvent(self,event):
        self.plotter.view_isometric(); self.plotter.render(); self.update()
    def wheelEvent(self,event):
        self.plotter.camera.azimuth += 90 if event.angleDelta().y()>0 else -90
        self.plotter.render(); self.update()
    def mousePressEvent(self,event):
        for polygon,normal in self.faces:
            if polygon.containsPoint(event.position(),QtCore.Qt.FillRule.OddEvenFill):
                camera=self.plotter.camera; center=np.array(camera.focal_point); distance=np.linalg.norm(np.array(camera.position)-center)
                camera.position=center+normal*distance; camera.up=(0,1,0) if abs(normal[2])>.5 else (0,0,1); self.plotter.render(); self.update(); break
