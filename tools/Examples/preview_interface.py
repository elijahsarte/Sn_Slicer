from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from PySide6 import QtCore, QtWidgets as W
import numpy as np
from sn_slicer.gui import MainWindow
from sn_slicer.geometry import Document
from sn_slicer.examples import demo_mesh
app=W.QApplication([]); window=MainWindow(); window.set_document(Document(demo_mesh('cylinder'),'Cylinder','preview',np.zeros(3))); window.show()
def capture():
    window.viewport.plotter.render()
    path=Path('artifacts/interface/native-ui.png'); path.parent.mkdir(exist_ok=True,parents=True)
    window.grab().save(str(path)); window.close(); app.quit()
QtCore.QTimer.singleShot(1600,capture); app.exec()
