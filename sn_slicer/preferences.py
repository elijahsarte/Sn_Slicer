"""Slicing defaults shared by the desktop and headless entry points."""

import json

from .config import Settings
from .machine_profile import active_machine_path


def sidebar_preferences():
    from PySide6.QtCore import QSettings

    path = active_machine_path().with_name("sidebar.ini")
    return QSettings(str(path), QSettings.Format.IniFormat)


def load_user_settings(preferences=None):
    if preferences is None:
        preferences = sidebar_preferences()
    saved = json.loads(preferences.value("slicing", "{}", type=str))
    if not isinstance(saved, dict):
        raise ValueError("Expected saved slicing settings")
    # Older GUI versions saved only the sidebar fields. Missing fields keep
    # their defaults, and preferences from other versions may have extra keys.
    return Settings.model_validate({key: value for key, value in saved.items() if key in Settings.model_fields})
