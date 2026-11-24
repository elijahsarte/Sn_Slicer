import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Component, Geometry, Settings, default_machine
from sn_slicer.geometry import Document, mesh_from_polygon
from sn_slicer.homogeneity import homogeneous_regions
from sn_slicer.planner import Planner
from sn_slicer.recovery import load_saved_slice


class GeometryAudit:
    def checkpoint(self):
        pass

    def emit(self, *args, **kwargs):
        pass


def settings(**values):
    # These fixtures put obstacles in the filled centre and measure a repeated
    # solid raster. A hollow cube has different geometry and legal clearances.
    return Settings(layer_height=.4, walls=1, solid_layers=0, infill=1., hollow=False,
                    record_replay=False, visual_enabled=False, **values)


def box():
    mesh = trimesh.creation.box([4, 4, 4])
    mesh.apply_translation([0, 0, 2])
    return mesh


def test_homogeneity_distinguishes_taper_holes_and_between_layer_shelves():
    plain = box()
    config = settings()
    assert len(homogeneous_regions(plain, config, GeometryAudit())) == 1
    tapered = plain.copy()
    vertices = tapered.vertices.copy()
    vertices[vertices[:, 2] > 2, :2] *= 1.01
    tapered.vertices = vertices
    assert not homogeneous_regions(tapered, config, GeometryAudit())

    outside = [(-3, -3), (3, -3), (3, 3), (-3, 3)]
    hole = [(-1, -1), (-1, 1), (1, 1), (1, -1)]
    lower = mesh_from_polygon(Polygon(outside), 0, 4)
    upper = mesh_from_polygon(Polygon(outside, [hole]), 4, 8)
    holed = trimesh.boolean.union([lower, upper], engine="manifold")
    regions = homogeneous_regions(holed, config, GeometryAudit())
    assert [r.record()["holes"] for r in regions] == [0, 1]
    assert regions[0].top == regions[1].bottom == 4

    slab = trimesh.creation.box([6, 6, .02])
    slab.apply_translation([0, 0, 2.03])
    shelf = trimesh.boolean.union([plain, slab], engine="manifold")
    regions = homogeneous_regions(shelf, config, GeometryAudit())
    assert all(not (r.bottom < 2.02 and r.top > 2.04) for r in regions)


@pytest.mark.parametrize('version', [2, 3])
def test_instruction_cycle_skips_planner_and_resumes_at_batch_boundary(tmp_path, monkeypatch, version):
    config = settings(record_state=True, instruction_math=True, instruction_shortcut_version=version,
                      output_directory=str(tmp_path/"outputs"))
    events = []
    audit = Audit(config, tmp_path/"first", callback=events.append)
    planner = Planner(Document(box(), "cube", "cube", np.zeros(3)), default_machine(), config, audit)
    planned_layers = []
    ordinary = planner._plan_path

    def capture(chunk, path, *args):
        planned_layers.append(path.layer)
        return ordinary(chunk, path, *args)

    monkeypatch.setattr(planner, "_plan_path", capture)
    try:
        plan = planner.run()
    finally:
        audit.close()
    assert plan.complete and plan.stats["shortcut_layers"] == 6
    assert plan.stats["shortcut_instructions"] > 0
    assert not set(range(3, 9)).intersection(planned_layers)
    copied = [e for e in events if e["stage"] == "instruction"
              and e["context"].get("evaluation") == "instruction_shortcut"
              and e["data"]["instruction"]["kind"] == "extrude"]
    if version == 2:
        assert copied and len({e["context"]["contour"] for e in copied}) > 1
        assert all(e["math"]["instruction_calculations"]["source_extrusion"]["template_extrusion_mm"]
                   == e["data"]["instruction"]["extrusion"] for e in copied)
    else:
        assert not copied
        assert len([e for e in events if e['stage'] == 'chunk_complete']) == 1
    saved = load_saved_slice(audit.state_path)
    # Select the last shortcut boundary by its stored layer's instructions.
    boundary = max((c for c in saved.checkpoints
                    if saved.instructions[c["instructions"]-1].layer == 8),
                   key=lambda c: c["instructions"])
    resumed = saved.at(boundary["instructions"])
    assert resumed.checkpoint is not None
    second = Audit(config, tmp_path/"resumed")
    try:
        restored = Planner(saved.document, saved.machine, config, second, saved.component_meshes).run(resume=resumed)
    finally:
        second.close()
    assert restored.instructions == plan.instructions


def test_instruction_shortcut_never_admits_a_future_joint_limit_violation(tmp_path):
    machine = default_machine()
    machine.axes[2].home = 3
    machine.axes[2].maximum = 3.5
    # Keep the top physically out of reach even after the general pose search
    # tilts the bed. The nominal carriage limit alone does not establish this.
    for axis in machine.axes[3:]:
        axis.minimum, axis.maximum = -0.1, 0.1
    config = settings(record_state=False, output_directory=str(tmp_path/"outputs"))
    events = []
    audit = Audit(config, tmp_path, callback=events.append)
    planner = Planner(Document(box(), "limited cube", "cube", np.zeros(3)), machine, config, audit)
    try:
        with pytest.raises(PlanningError):
            planner.run()
    finally:
        audit.close()
    assert any(e["stage"] == "shortcut_declined" for e in events)
    assert not planner.plan.complete
    assert not list((tmp_path/"outputs").glob("*.snjob"))


def test_instruction_shortcut_excludes_fixed_obstacle_from_future_material(tmp_path):
    machine = default_machine()
    machine.components.append(Component(
        name="overhead_obstacle", origin=(0., 0., 3.),
        geometry=Geometry(size=(.3, .3, .3)),
        # Suppress fixture/machine box pairs only; fixture/deposited-material
        # collisions remain active, so later ordinary planning must stop.
        ignore_collisions_with=[c.name for c in machine.components]))
    config = settings(record_state=False, instruction_shortcut_version=3,
                      output_directory=str(tmp_path/"outputs"))
    events = []
    audit = Audit(config, tmp_path, callback=events.append)
    planner = Planner(Document(box(), "obstructed cube", "cube", np.zeros(3)), machine, config, audit)
    try:
        with pytest.raises(PlanningError):
            planner.run()
    finally:
        audit.close()
    reasons = [e["data"]["reason"] for e in events if e["stage"] == "shortcut_declined"]
    assert "Copied material can reach a fixed machine component" in reasons
    assert not planner.plan.complete
    assert not planner.plan.stats.get("shortcut_instructions")


def test_copy_storage_failure_propagates_without_replanning_partial_output(tmp_path, monkeypatch):
    from sn_slicer.instruction_shortcuts import InstructionShortcuts
    config = settings(record_state=False, instruction_shortcut_version=2, output_directory=str(tmp_path/"outputs"))
    audit = Audit(config, tmp_path)
    planner = Planner(Document(box(), "cube", "cube", np.zeros(3)), default_machine(), config, audit)
    ordinary = planner._plan_path
    planned_layers = []
    def planned(chunk, path, *args):
        planned_layers.append(path.layer)
        return ordinary(chunk, path, *args)
    monkeypatch.setattr(planner, "_plan_path", planned)
    write = InstructionShortcuts._write
    def storage_failure(self, commands, traces, shapes, dz, *args):
        if dz:
            write(self, commands[:1], {}, {}, dz, *args)
            raise PlanningError("LOG_STORAGE", "Test storage failure after committing a copied command")
        return write(self, commands, traces, shapes, dz, *args)
    monkeypatch.setattr(InstructionShortcuts, "_write", storage_failure)
    try:
        with pytest.raises(PlanningError, match="Test storage failure") as error:
            planner.run()
    finally:
        audit.close()
    assert error.value.code == "LOG_STORAGE"
    assert not set(range(3, 9)).intersection(planned_layers)
    assert not planner.plan.complete
