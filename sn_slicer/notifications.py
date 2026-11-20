"""Desktop build outcomes and their persistent unread taskbar count."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from PySide6 import QtCore, QtGui, QtWidgets as W

from .machine_profile import active_machine_path


def _preferences():
    return QtCore.QSettings(str(active_machine_path().with_name("notifications.ini")), QtCore.QSettings.Format.IniFormat)


def _record(preferences, title, message):
    key = f"unread/{datetime.now().astimezone().isoformat(timespec='microseconds')}_{uuid4().hex}"
    preferences.setValue(key, [title, message])
    preferences.sync()
    return key


def set_windows_identity():
    if sys.platform == "win32":
        import ctypes
        identify = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
        identify.argtypes = (ctypes.c_wchar_p,)
        identify.restype = ctypes.c_long
        identify("SnSlicer.Desktop")


class BuildNotifications(QtCore.QObject):
    def __init__(self, window, action, preferences=None, standalone=False):
        super().__init__(window)
        self.action = action
        self.preferences = preferences if preferences is not None else _preferences()
        self.standalone = standalone
        self.tray = W.QSystemTrayIcon(window)
        icon = window.windowIcon()
        if icon.isNull():
            icon = window.style().standardIcon(W.QStyle.StandardPixmap.SP_ComputerIcon)
            window.setWindowIcon(icon)
        self.tray.setIcon(icon)
        self.tray.setToolTip("Sn Slicer")
        self.tray.messageClicked.connect(self.show_unread)
        self.tray.activated.connect(self._tray_activated)
        if W.QApplication.platformName() == "windows":
            self.tray.show()
            if not standalone:
                directory = Path(self.preferences.fileName()).parent
                directory.mkdir(parents=True, exist_ok=True)
                self.watcher = QtCore.QFileSystemWatcher([str(directory)], self)
                self.watcher.directoryChanged.connect(self.refresh_badge)
        self.dialog = None
        action.triggered.connect(self.show_unread)
        W.QApplication.instance().applicationStateChanged.connect(self._application_state)
        # Windows needs a taskbar window before it can apply the overlay.
        QtCore.QTimer.singleShot(0, window, self.refresh_badge)

    @property
    def window(self):
        return self.parent()

    def _keys(self):
        self.preferences.sync()
        return sorted(k for k in self.preferences.allKeys() if k.startswith("unread/"))

    @QtCore.Slot()
    def refresh_badge(self):
        count = len(self._keys())
        self.action.setText(f"Build notifications ({count} unread)…")
        W.QApplication.instance().setBadgeNumber(count)

    def post(self, title, message, *, failed=False):
        self.present(_record(self.preferences, title, message), failed)

    def present(self, key, failed):
        self.refresh_badge()
        record = self.preferences.value(key, [], type=list)
        if len(record) == 2 and self.tray.isVisible() and self.tray.supportsMessages():
            icon = W.QSystemTrayIcon.MessageIcon.Critical if failed else W.QSystemTrayIcon.MessageIcon.Information
            self.tray.showMessage(*record, icon)

    def _tray_activated(self, reason):
        if reason == W.QSystemTrayIcon.ActivationReason.Trigger:
            self.show_unread()

    def _application_state(self, state):
        if state == QtCore.Qt.ApplicationState.ApplicationActive:
            self.refresh_badge()

    @QtCore.Slot()
    def show_unread(self):
        if not self.standalone:
            if self.window.isMinimized():
                self.window.setWindowState(self.window.windowState() & ~QtCore.Qt.WindowState.WindowMinimized)
            self.window.show()
            self.window.raise_()
            self.window.activateWindow()
        if self.dialog is None:
            self.dialog = W.QDialog(self.window)
            if self.standalone:
                self.dialog.finished.connect(W.QApplication.instance().quit)
            self.dialog.setWindowTitle("Build notifications")
            self.dialog.resize(460, 270)
            layout = W.QVBoxLayout(self.dialog)
            self.messages = W.QPlainTextEdit(readOnly=True)
            layout.addWidget(self.messages)
            close = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Close)
            close.rejected.connect(self.dialog.close)
            layout.addWidget(close)
        keys = self._keys()
        if keys or not self.dialog.isVisible():
            records = [self.preferences.value(key, type=list) for key in reversed(keys)]
            self.messages.setPlainText("\n\n".join("\n".join(record) for record in records)
                                       or "No unread build notifications.")
        self.dialog.show()
        self.dialog.raise_()
        for key in keys:
            self.preferences.remove(key)
        self.refresh_badge()


def terminal_notification():
    from .ui_data import display_text
    title, message, failed = json.loads(sys.stdin.buffer.read())
    key = _record(_preferences(), title, display_text(message))
    if os.environ.get("QT_QPA_PLATFORM", "windows") != "windows":
        return 0
    set_windows_identity()
    application = W.QApplication(sys.argv[:1])
    application.setApplicationName("Sn Slicer")
    window = W.QMainWindow()
    notices = BuildNotifications(window, QtGui.QAction(window), standalone=True)
    if not W.QSystemTrayIcon.isSystemTrayAvailable():
        return 0
    notices.present(key, failed)
    QtCore.QTimer.singleShot(15000, lambda: application.quit() if notices.dialog is None else None)
    return application.exec()


if __name__ == "__main__":
    sys.exit(terminal_notification())
