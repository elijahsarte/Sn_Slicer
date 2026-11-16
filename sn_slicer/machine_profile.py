"""The user-selected machine, shared by GUI launches and headless runs."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import Machine, load_machine
from .geometry import allowed_path


def active_machine_path():
    override = os.environ.get("SN_SLICER_CONFIG_DIR")
    if override:
        directory = Path(override)
    elif os.name == "nt":
        directory = Path(os.environ.get("LOCALAPPDATA") or Path.home()/"AppData/Local")/"Sn Slicer"
    else:
        directory = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home()/".config")/"sn-slicer"
    return allowed_path(directory/"machine.json")


def load_active_machine():
    try:
        return load_machine(active_machine_path())
    except FileNotFoundError:
        return None


def save_machine_profile(machine, path):
    path = allowed_path(path)
    profile = machine.model_copy(deep=True)
    for component in profile.components:
        if component.geometry.kind == "mesh":
            source = allowed_path(component.geometry.mesh_path)
            try:
                component.geometry.mesh_path = Path(os.path.relpath(source, path.parent)).as_posix()
            except ValueError:  # Windows volumes can differ.
                component.geometry.mesh_path = str(source)
    # Validate before touching the previous profile. Relative assets resolve
    # from the profile directory regardless of the launch directory.
    payload = Machine.model_validate(profile.model_dump()).model_dump_json(indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".machine-",
                                suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            file.write(payload+"\n")
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path
