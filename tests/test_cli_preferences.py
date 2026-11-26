import json
from types import SimpleNamespace

import pytest
from PySide6 import QtWidgets

from sn_slicer import __main__ as cli
from sn_slicer.config import Settings, default_machine
from sn_slicer.gui import MainWindow
from sn_slicer.preferences import sidebar_preferences
from sn_slicer.sidebar_controls import SidebarControls
from sn_slicer.snapshot import StateReader


def recorded_settings(folder):
    journal, = folder.glob("*/session.snlog")
    reader = StateReader(journal)
    try:
        sequence, = reader.db.execute("SELECT sequence FROM events WHERE stage='run'").fetchone()
        return reader.event(sequence)["data"]["settings"]
    finally:
        reader.close()


@pytest.mark.parametrize("shortcut", [False, True])
def test_headless_uses_ordinary_gui_saved_settings(tmp_path, monkeypatch, qtbot, shortcut):
    monkeypatch.setenv("SN_SLICER_CONFIG_DIR", str(tmp_path/"config"))
    monkeypatch.setattr("sn_slicer.crash.install_crash_handler", lambda: None)
    monkeypatch.setattr(cli, "_post_terminal_notification", lambda *args, **kwargs: None)
    destination = tmp_path/"gui-runs"
    saved = Settings(fast_slicing=not shortcut, parallel_slicing=True,
                     position_tolerance=.025, run_directory=str(destination))
    preferences = sidebar_preferences()
    window = SimpleNamespace(settings=saved, sidebar_preferences=preferences, machine=default_machine(),
                             worker=None, edit_machine=lambda: None, update_labels=lambda: None,
                             export_button=QtWidgets.QPushButton())
    window.save_sidebar_preference = lambda key, value: MainWindow.save_sidebar_preference(window, key, value)
    sidebar = SidebarControls(window)
    qtbot.addWidget(window.export_button)
    qtbot.addWidget(sidebar)
    sidebar.widgets["fast_slicing"].click()
    assert json.loads(preferences.value("slicing"))["fast_slicing"] is shortcut

    assert cli.main(["--headless", "--demo", "cube", "--list-chunks", "--no-parallel"]) == 0
    actual = recorded_settings(destination)
    assert actual["fast_slicing"] is shortcut
    assert actual["position_tolerance"] == .025
    assert actual["parallel_slicing"] is False
    assert json.loads(preferences.value("slicing"))["parallel_slicing"] is True

    override = tmp_path/"override.json"
    other_destination = tmp_path/"explicit-runs"
    override.write_text(Settings(fast_slicing=not shortcut, run_directory=str(other_destination)).model_dump_json(),
                        encoding="utf-8")
    assert cli.main(["--headless", "--demo", "cube", "--list-chunks", "--settings", str(override)]) == 0
    actual = recorded_settings(other_destination)
    assert actual["fast_slicing"] is not shortcut
    assert actual["position_tolerance"] == Settings().position_tolerance
