"""Closed-choice editors retain table items as the validated backing model."""
from PySide6 import QtWidgets as W

class Choices(W.QStyledItemDelegate):
    def __init__(self, values, parent):
        super().__init__(parent); self.values = values
    def sizeHint(self, option, index):
        size=super().sizeHint(option,index); size.setWidth(size.width()+25); return size
    def paint(self, painter, option, index):
        style = W.QStyleOptionComboBox(); style.rect = option.rect; style.currentText = str(index.data()); style.state = option.state
        W.QApplication.style().drawComplexControl(W.QStyle.ComplexControl.CC_ComboBox, style, painter)
        W.QApplication.style().drawControl(W.QStyle.ControlElement.CE_ComboBoxLabel, style, painter)
    def createEditor(self, parent, option, index):
        combo = W.QComboBox(parent); combo.addItems(self.values(index)); return combo
    def setEditorData(self, editor, index): editor.setCurrentText(str(index.data()))
    def setModelData(self, editor, model, index): model.setData(index, editor.currentText())

class Choice(W.QComboBox):
    def text(self): return self.currentText()
    def setText(self, text):
        if text and self.findText(text)<0: self.addItem(text)
        self.setCurrentText(text)

def install_choices(dialog):
    dialog.components.setColumnCount(15); dialog.components.setHorizontalHeaderItem(14,W.QTableWidgetItem("Preview"))
    names = lambda: [dialog.components.item(r,0).text() for r in range(dialog.components.rowCount()) if dialog.components.item(r,0) is not None]
    def parents(index):
        current=dialog.components.item(index.row(),0).text()
        links={dialog.components.item(r,0).text():dialog.components.item(r,1).text() for r in range(dialog.components.rowCount()) if dialog.components.item(r,0) and dialog.components.item(r,1)}
        choices=['world']
        for name in names():
            ancestor=name; seen=set()
            while ancestor in links and ancestor not in seen and ancestor!=current:
                seen.add(ancestor); ancestor=links[ancestor]
            if ancestor!=current and name!=current: choices.append(name)
        return choices
    dialog.components.setItemDelegateForColumn(1, Choices(parents, dialog.components))
    for column, values in ((2,['box','cylinder','sphere','cone','mesh','none']), (10,['true','false'])):
        dialog.components.setItemDelegateForColumn(column, Choices(lambda i,v=values: v,dialog.components))
    dialog.axes.setItemDelegateForColumn(1,Choices(lambda i:names(),dialog.axes))
    dialog.axes.setItemDelegateForColumn(3,Choices(lambda i:['deg','mm'],dialog.axes))
    dialog.transforms.setItemDelegateForColumn(0,Choices(lambda i:['rotate','translate'],dialog.transforms))
    old = dialog.control_fields[2]; letter=Choice(); letter.addItems(['']+[c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' if c not in 'EGFMNOST']); letter.setText(old.text())
    old.parentWidget().layout().replaceWidget(old,letter); old.hide(); dialog.control_fields[2]=letter
    letter.currentTextChanged.connect(lambda:dialog.control_edited(2))
    old = dialog.control_fields[3]; combo=Choice(); combo.addItems(['deg','mm']); combo.setCurrentText(old.text())
    old.parentWidget().layout().replaceWidget(old,combo); old.hide(); dialog.control_fields[3]=combo
    combo.currentTextChanged.connect(lambda:dialog.control_edited(3))
    for key in ('bed','tool'):
        old=dialog.tool_widgets[key]; combo=Choice(); combo.addItems(names()); combo.setCurrentText(old.text())
        old.parentWidget().layout().replaceWidget(old,combo); old.hide(); dialog.tool_widgets[key]=combo
    def refresh(*_):
        for row in range(dialog.components.rowCount()):
            if dialog.components.item(row,0) is None: continue
            button=W.QPushButton("Preview")
            def preview(checked=False,r=row):
                dialog.component_choice.setCurrentText(dialog.components.item(r,0).text()); dialog.preview_component()
            button.clicked.connect(preview); dialog.components.setCellWidget(row,14,button)
        for key in ('bed','tool'):
            w=dialog.tool_widgets[key]; value=w.currentText(); w.blockSignals(True); w.clear(); w.addItems(names()); w.setCurrentText(value); w.blockSignals(False)
    dialog.components.itemChanged.connect(refresh); dialog.components.model().rowsInserted.connect(refresh); dialog.components.model().rowsRemoved.connect(refresh)

    refresh()
