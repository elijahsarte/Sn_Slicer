from pathlib import Path

import pytest

from sn_slicer.config import Axis, Geometry, Transform, default_machine, load_machine
from sn_slicer.machine_profile import active_machine_path, load_active_machine, save_machine_profile


def test_active_profile_round_trips_axes_and_mesh_references(tmp_path, monkeypatch):
    monkeypatch.setenv("SN_SLICER_CONFIG_DIR", str(tmp_path/"config"))
    monkeypatch.chdir(tmp_path)
    assert load_active_machine() is None
    machine = default_machine()
    machine.axes.append(Axis(name="arm_pitch", component="arm", speed=35, home=4,
                             transforms=[Transform(vector=("1", "1", "0"), origin=(0, 2, 4)),
                                         Transform(kind="translate", vector=("0", "q/180", "0"))]))
    arm = next(c for c in machine.components if c.name == "arm")
    arm.geometry = Geometry(kind="mesh", mesh_path="custom-arm.stl")
    save_machine_profile(machine, active_machine_path())
    (tmp_path/"different-working-directory").mkdir()
    monkeypatch.chdir(tmp_path/"different-working-directory")
    restored = load_active_machine()
    assert restored.axes == machine.axes
    assert next(c for c in restored.components if c.name == "arm").geometry.mesh_path == str(tmp_path/"custom-arm.stl")
    assert arm.geometry.mesh_path == "custom-arm.stl"


def test_failed_profile_replace_preserves_previous_machine(tmp_path, monkeypatch):
    monkeypatch.setenv("SN_SLICER_CONFIG_DIR", str(tmp_path))
    original = default_machine()
    save_machine_profile(original, active_machine_path())
    changed = original.model_copy(update={"name": "New machine"})

    def unavailable(*_):
        raise PermissionError("simulated lock")

    monkeypatch.setattr(Path, "replace", unavailable)
    with pytest.raises(PermissionError, match="simulated lock"):
        save_machine_profile(changed, active_machine_path())
    assert load_active_machine() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["machine.json"]


def test_profile_mesh_relocates_with_its_directory(tmp_path):
    original = tmp_path/"original"
    original.mkdir()
    asset = original/"arm.stl"
    asset.touch()
    machine = default_machine()
    arm = next(c for c in machine.components if c.name == "arm")
    arm.geometry = Geometry(kind="mesh", mesh_path=str(asset))
    save_machine_profile(machine, original/"machine.json")

    destination = original.rename(tmp_path/"relocated")
    restored = load_machine(destination/"machine.json")
    restored_arm = next(c for c in restored.components if c.name == "arm")
    assert Path(restored_arm.geometry.mesh_path) == destination/"arm.stl"
