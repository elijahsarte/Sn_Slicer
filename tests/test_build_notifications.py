from PySide6 import QtCore, QtGui, QtWidgets as W

from sn_slicer.notifications import BuildNotifications


def test_unread_outcomes_persist_and_opening_inbox_clears_badge(qtbot, tmp_path, monkeypatch):
    counts, notices = [], []
    monkeypatch.setattr(W.QApplication, "setBadgeNumber", lambda self, count: counts.append(count))
    monkeypatch.setattr(W.QSystemTrayIcon, "isVisible", lambda self: True)
    monkeypatch.setattr(W.QSystemTrayIcon, "supportsMessages", staticmethod(lambda: True))
    monkeypatch.setattr(W.QSystemTrayIcon, "showMessage", lambda self, *message: notices.append(message))
    window = W.QMainWindow()
    qtbot.addWidget(window)
    def inbox():
        settings = QtCore.QSettings(str(tmp_path/"notices.ini"), QtCore.QSettings.Format.IniFormat)
        return BuildNotifications(window, QtGui.QAction(window), settings)
    first = inbox()
    first.post("Build succeeded", "cube")
    first.post("Build failed", "mushroom", failed=True)
    assert counts[-2:] == [1, 2]
    assert notices[-1][-1] == W.QSystemTrayIcon.MessageIcon.Critical
    restored = inbox()
    restored.refresh_badge()
    assert counts[-1] == 2
    restored.action.trigger()
    assert "Build failed\nmushroom" in restored.messages.toPlainText()
    assert "Build succeeded\ncube" in restored.messages.toPlainText()
    assert counts[-1] == 0
    restored.post("Build cancelled", "cylinder")
    assert counts[-1] == 1
    restored.tray.messageClicked.emit()
    assert counts[-1] == 0 and "cylinder" in restored.messages.toPlainText()


def test_terminal_outcome_reaches_open_desktop_inbox(qtbot, tmp_path, monkeypatch):
    import sys
    import pytest
    from sn_slicer.__main__ import _post_terminal_notification
    if sys.platform != 'win32':
        pytest.skip("Windows desktop notifications")
    monkeypatch.setenv("SN_SLICER_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(W.QApplication, "platformName", staticmethod(lambda: "windows"))
    monkeypatch.setattr(W.QSystemTrayIcon, "show", lambda self: None)
    monkeypatch.setattr(W.QSystemTrayIcon, "isVisible", lambda self: True)
    monkeypatch.setattr(W.QSystemTrayIcon, "supportsMessages", staticmethod(lambda: True))
    window = W.QMainWindow()
    qtbot.addWidget(window)
    inbox = BuildNotifications(window, QtGui.QAction(window))
    _post_terminal_notification("Build failed", "A terminal build stopped", failed=True)
    qtbot.waitUntil(lambda: "1 unread" in inbox.action.text(), timeout=10000)
    inbox.show_unread()
    assert "0 unread" in inbox.action.text()
    assert "Build failed\nA terminal build stopped" in inbox.messages.toPlainText()
