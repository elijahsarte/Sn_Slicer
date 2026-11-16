from PySide6 import QtCore, QtWidgets

from sn_slicer.axes_dialog import AxesDialog
from sn_slicer.config import default_machine
from sn_slicer.gui import MainWindow
from sn_slicer.windowing import fit_window


def test_component_first_axes_roundtrip_and_edit(qtbot):
    machine=default_machine(); dialog=AxesDialog(machine); qtbot.addWidget(dialog)
    assert dialog.windowTitle()=="Axes"
    assert [dialog.component_choice.itemText(i) for i in range(dialog.component_choice.count())].count("bed")==1
    assert dialog.component_choice.currentText()=="bed"
    assert dialog.motions.rowCount()==3
    assert dialog.build().model_dump()==machine.model_dump()
    dialog.motions.setCurrentCell(0,0)
    dialog.motions.item(0,1).setText("1")
    dialog.motions.item(0,2).setText("1")
    assert dialog.build().axes[3].transforms[0].vector==("1","1","0")
    dialog.new_motion("translate")
    built=dialog.build()
    assert len(built.axes)==7 and built.axes[-1].component=="bed"
    assert built.axes[-1].transforms[0].kind=="translate"
    dialog.delete_motion()
    assert len(dialog.build().axes)==6
    dialog.new_component()
    assert dialog.components.rowCount()==len(machine.components)+1


def test_axes_resizing_and_light_brand(qtbot):
    dialog=AxesDialog(default_machine()); qtbot.addWidget(dialog); dialog.show()
    fit_window(dialog,(960,720),QtCore.QRect(0,0,800,560)); qtbot.wait(40)
    buttons=dialog.findChild(QtWidgets.QDialogButtonBox)
    assert dialog.rect().contains(buttons.mapTo(dialog,buttons.rect().bottomRight()))
    window=MainWindow();qtbot.addWidget(window)
    assert window.windowTitle().startswith("Sn Slicer")
    assert window.actions["Axes…"].shortcut().toString()=="Ctrl+M"
    window.close();dialog.close()
