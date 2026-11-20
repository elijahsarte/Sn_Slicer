import json

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit
from sn_slicer.config import Settings, default_machine
from sn_slicer.export import export_program, load_program
from sn_slicer.geometry import Document
from sn_slicer.planner import Instruction, Plan, Planner
from sn_slicer.simulation import load_generated_gcode, simulate_program


def test_independent_simulation_executes_bed_rotation_and_filament_debt(tmp_path):
    machine, settings = default_machine(), Settings()
    plan = Plan(machine.model_dump(), settings.model_dump(), "test", "test", complete=True)
    # The target positions and normals are deliberately wrong. The actual TCP
    # traces a quarter circle in bed coordinates while world XYZ stays fixed.
    bogus_target, bogus_normal = [100,100,100], [1,0,0]
    plan.instructions = [
        Instruction("retract",[0,0,120,0,0,0],bogus_target,bogus_normal,.1,-.8),
        Instruction("travel",[2,0,.4,0,0,0],bogus_target,bogus_normal,1.,0.),
        Instruction("unretract",[2,0,.4,0,0,0],bogus_target,bogus_normal,.1,.8),
        Instruction("extrude",[2,0,.4,0,0,90],bogus_target,bogus_normal,3.,.3),
    ]
    from sn_slicer.support import verify_program_support
    audit = Audit(settings, tmp_path)
    try:
        plan.stats['deposition_support'] = verify_program_support(plan, settings, audit)
    finally:
        audit.close()
    native = load_program(export_program(plan,tmp_path/"arc.snjob"))
    result = simulate_program(native,pitch=.1)
    assert result.mesh.is_volume
    assert result.metrics["blob_samples"] == 0
    assert result.metrics["commanded_material_mm3"] == pytest.approx(.3*np.pi*(machine.filament_diameter/2)**2)
    middle_bead = result.beads[len(result.beads)//2]
    midpoint = (middle_bead.start+middle_bead.end)/2
    np.testing.assert_allclose(midpoint, [np.sqrt(2),-np.sqrt(2),.2],atol=.002)
    assert result.joints_at(2.7)[-1] == pytest.approx(45.)
    # Same sampled space and part frame. A displaced target gets zero overlap.
    matching = simulate_program(native, result.mesh, pitch=.1)
    assert matching.metrics["similarity"] > .95
    shifted = result.mesh.copy(); shifted.apply_translation([5,0,0])
    assert simulate_program(native,shifted,pitch=.1).metrics["similarity"] == 0
    text = load_generated_gcode(export_program(plan,tmp_path/"arc.gcode"),machine,settings)
    assert simulate_program(text,pitch=.1).metrics["simulated_material_mm3"] == pytest.approx(result.metrics["simulated_material_mm3"])


def test_solid_cube_fills_wall_seams_and_layer_interiors(tmp_path):
    settings = Settings(layer_height=.4, walls=2, hollow=False, solid_layers=0, infill=1, record_state=False,
                        visual_enabled=False, record_replay=False)
    mesh = trimesh.creation.box([4,4,1.6]); mesh.apply_translation([0,0,.8])
    audit = Audit(settings,tmp_path)
    try:
        plan = Planner(Document(mesh,"solid cube","cube",np.zeros(3)),default_machine(),settings,audit).run()
    finally:
        audit.close()
    result = simulate_program(plan, mesh, pitch=.08)
    assert result.metrics["coverage"] > .99
    assert result.mesh.is_volume
    assert len(result.mesh.split()) == 1


def test_batched_stock_poses_match_general_fk_and_preserve_yaw_height():
    from sn_slicer.kinematics import Kinematics
    from sn_slicer.simulation import _part_pose, _part_poses
    kin = Kinematics(default_machine())
    q = np.tile(kin.home, (150, 1))
    rng = np.random.default_rng(4)
    q[:, :3] = rng.uniform([-10, -10, 1], [10, 10, 20], (150, 3))
    q[:, 3:] = rng.uniform([-100, -100, -360], [100, 100, 360], (150, 3))
    batched = _part_poses(kin, q)
    for pose, coordinates in zip(batched, q):
        np.testing.assert_allclose(pose, _part_pose(kin, coordinates), rtol=1e-12, atol=1e-12)
    q[:, 3:5] = 0
    points, normals = zip(*_part_poses(kin, q))
    np.testing.assert_array_equal(np.array(points)[:, 2], q[:, 2])
    np.testing.assert_array_equal(normals, np.tile([0., 0., 1.], (len(q), 1)))


def test_continuous_bead_join_keeps_its_full_height():
    from sn_slicer.simulation import _stroke, _rasterize
    origin = np.array([-1., -1., 0.])
    occupied = np.zeros((41, 41, 6), dtype=bool)
    normal = np.array([0., 0., 1.])
    a, b, c = np.array([-.8, 0., .25]), np.array([0., 0., .25]), np.array([0., .8, .25])
    for start, end in ((a, b), (b, c)):
        _rasterize(occupied, _stroke(start, end, normal, .125, .225, 0., 1.), origin, .05)
    # This point is inside the nozzle's circular footprint at the bend, near
    # the bottom of the layer. Tapering a cap in Z incorrectly left it empty.
    assert occupied[23, 17, 1]


@pytest.mark.parametrize('bed_roll',[0.,90.])
def test_flow_area_controls_width_at_observed_nozzle_standoff(bed_roll):
    machine,settings=default_machine(),Settings(layer_height=.4,line_width=.45)
    area=np.pi*(machine.filament_diameter/2)**2
    plan=Plan(machine.model_dump(),settings.model_dump(),'width test','test',complete=True)
    # Bogus target annotations must not supply either width or bead height.
    plan.instructions=[Instruction('travel',[-1,-1,.4,bed_roll,0,0],[99,99,99],[1,0,0],1.),
                       Instruction('extrude',[1,-1,.4,bed_roll,0,0],[99,99,99],[1,0,0],1.,2*.4*.2/area),
                       Instruction('travel',[-1,-1,.6,bed_roll,0,0],[99,99,99],[1,0,0],1.),
                       Instruction('extrude',[1,-1,.6,bed_roll,0,0],[99,99,99],[1,0,0],1.,2*.2*.3/area)]
    result=simulate_program(plan,pitch=.05)
    first=[b for b in result.beads if b.start_time<2]
    last=[b for b in result.beads if b.start_time>=3]
    assert all(b.radii[2]*2==pytest.approx(.4) and b.radii[1]*2==pytest.approx(.2) for b in first)
    assert all(b.radii[2]*2==pytest.approx(.2) and b.radii[1]*2==pytest.approx(.3) for b in last)
    legacy=simulate_program(plan,pitch=.05,bead_model='legacy')
    assert legacy.metrics['material_model_version']==2 and result.metrics['material_model_version']==3
    assert legacy.metrics['commanded_material_mm3']==result.metrics['commanded_material_mm3']


def test_fixed_width_full_height_legacy_and_new_beads_are_identical():
    machine,settings=default_machine(),Settings(layer_height=.4,line_width=.45)
    area=np.pi*(machine.filament_diameter/2)**2
    plan=Plan(machine.model_dump(),settings.model_dump(),'control','test',complete=True)
    plan.instructions=[Instruction('travel',[-1,0,.4,0,0,0],[0,0,0],[0,0,1],1.),
                       Instruction('extrude',[1,0,.4,0,0,0],[0,0,0],[0,0,1],1.,2*.4*.45/area)]
    a=simulate_program(plan,pitch=.05);b=simulate_program(plan,pitch=.05,bead_model='legacy')
    np.testing.assert_array_equal(a.mesh.vertices,b.mesh.vertices)
    np.testing.assert_array_equal(a.mesh.faces,b.mesh.faces)
    assert a.metrics['simulated_material_mm3']==b.metrics['simulated_material_mm3']


@pytest.mark.parametrize("enabled",[False,True])
def test_instruction_calculation_toggle_lists_inputs_and_results(tmp_path, enabled):
    settings = Settings(layer_height=.5,walls=1,solid_layers=0,infill=0,record_state=False,
                        visual_enabled=False,record_replay=False,instruction_math=enabled)
    mesh = trimesh.creation.box([2,2,.5]); mesh.apply_translation([0,0,.25])
    audit = Audit(settings,tmp_path)
    try:
        plan = Planner(Document(mesh,"box","box",np.zeros(3)),default_machine(),settings,audit).run()
    finally:
        audit.close()
    events = [json.loads(line) for line in audit.events_path.read_text(encoding="utf-8").splitlines()]
    instructions = [e for e in events if e["stage"] == "instruction"]
    assert len(instructions) == len(plan.instructions)
    for event in instructions:
        assert ("instruction_calculations" in event.get("math",{})) is enabled
    if enabled:
        event = next(e for e in instructions if e["data"]["instruction"]["kind"] == "extrude")
        math = event["math"]["instruction_calculations"]
        assert math["timing"]["inverse_time_feed"] == pytest.approx(60/event["data"]["instruction"]["seconds"])
        assert math["motion_selection"]["collision_sweep_passed"]
        assert math["source_extrusion"]["source_length_mm"] > 0
        assert math["kinematics"]["equations"]


def test_simulation_dialog_animates_material_and_exports_mesh(qtbot, tmp_path, monkeypatch):
    from PySide6 import QtWidgets as W
    from sn_slicer.simulation_dialog import SimulationDialog

    machine, settings = default_machine(), Settings()
    plan = Plan(machine.model_dump(), settings.model_dump(), "test", "test", complete=True)
    plan.instructions = [Instruction("travel",[-1,0,.4,0,0,0],[0,0,0],[0,0,1],1.),
                         Instruction("extrude",[1,0,.4,0,0,0],[0,0,0],[0,0,1],2.,.16)]
    reference = trimesh.creation.box([2,1,.4]); reference.apply_translation([0,0,.2])
    dialog = SimulationDialog(plan, Document(reference,"reference","test",np.zeros(3)))
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.run_simulation()
    qtbot.waitUntil(lambda: dialog.result is not None and not dialog.worker.isRunning(), timeout=25000)
    assert "Similarity" in dialog.metrics.text()
    dialog.render_at(2.01)
    assert "print-active" in dialog.viewport.part_actors
    dialog.render_at(2.02)
    np.testing.assert_allclose(dialog.viewport.current_q, dialog.result.joints_at(2.02))
    dialog.timeline.setValue(10000)
    assert "finished-print" in dialog.viewport.part_actors
    target = tmp_path/"simulated.stl"
    monkeypatch.setattr(W.QFileDialog,"getSaveFileName",lambda *args: (str(target),""))
    dialog.save_mesh()
    assert trimesh.load_mesh(target).is_volume
    dialog.close()
