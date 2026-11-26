"""Render the real application and dialogs for layout QA."""
import sys
from pathlib import Path
import numpy as np
from PySide6 import QtCore, QtWidgets

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from sn_slicer.axes_dialog import AxesDialog
from sn_slicer.config import Settings
from sn_slicer.dialogs import SettingsDialog
from sn_slicer.geometry import Document
from sn_slicer.examples import demo_mesh
from sn_slicer.gui import MainWindow
from sn_slicer.windowing import fit_window


def main():
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window=MainWindow();window.resize(1200,760)
    mesh=demo_mesh("mushroom");window.set_document(Document(mesh,"Overhanging blocks","preview",np.zeros(3)))
    window.show()
    def capture():
        output=Path("artifacts");output.mkdir(exist_ok=True)
        window.viewport.fit_model(mesh);window.viewport.redraw()
        window.grab().save(str(output/"sn-slicer-desktop.png"))
        axes=AxesDialog(window.machine,window);axes.show();fit_window(axes,(960,740),QtCore.QRect(0,0,1000,800))
        def capture_axes():
            axes.grab().save(str(output/"sn-slicer-axes.png"));axes.close()
            settings=SettingsDialog(Settings(),window);settings.show();fit_window(settings,(800,700),QtCore.QRect(0,0,800,560))
            def finish():
                settings.grab().save(str(output/"sn-slicer-settings-small.png"));settings.close();window.close();app.quit()
            QtCore.QTimer.singleShot(300,finish)
        QtCore.QTimer.singleShot(400,capture_axes)
    QtCore.QTimer.singleShot(800,capture);app.exec()


if __name__=="__main__":main()
