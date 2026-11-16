"""Window geometry in logical pixels, respecting the current monitor's work area."""
from PySide6 import QtCore, QtWidgets as W


def fit_window(widget, desired=(1100, 760), available=None):
    screen = widget.screen() or W.QApplication.primaryScreen()
    area = QtCore.QRect(available or screen.availableGeometry())
    area.adjust(12, 32, -12, -12)
    width, height = min(desired[0], area.width()), min(desired[1], area.height())
    widget.resize(max(1, width), max(1, height))
    widget.move(area.x()+(area.width()-width)//2, area.y()+(area.height()-height)//2)


class ResponsiveDialog(W.QDialog):
    preferred_size = (760, 720)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlag(QtCore.Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setSizeGripEnabled(True)
        self.setMinimumSize(340, 240)
        self._first_show = True

    def showEvent(self, event):
        if self._first_show:
            self._first_show = False
            fit_window(self, self.preferred_size)
            if self.windowHandle():
                self.windowHandle().screenChanged.connect(lambda screen: fit_window(self, (self.width(), self.height())))
        super().showEvent(event)


def scroll_page(widget):
    scroll = W.QScrollArea()
    scroll.setWidgetResizable(True); scroll.setMinimumSize(0, 0)
    scroll.setWidget(widget)
    return scroll


def show_error(parent, title, message):
    dialog = ResponsiveDialog(parent)
    dialog.preferred_size = (680, 420); dialog.setWindowTitle(title)
    layout = W.QVBoxLayout(dialog)
    layout.setSizeConstraint(W.QLayout.SizeConstraint.SetNoConstraint)
    text = W.QPlainTextEdit(str(message)); text.setReadOnly(True); text.setMinimumSize(0, 0)
    layout.addWidget(text, 1)
    buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Close)
    buttons.rejected.connect(dialog.reject); layout.addWidget(buttons)
    dialog.exec()
