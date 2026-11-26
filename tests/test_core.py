import json

import numpy as np
import pytest
import trimesh
from shapely.geometry import Point, Polygon

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.chunks import decompose
from sn_slicer.collision import CollisionWorld, box_overlap, signed_shape_distance
from sn_slicer.config import Axis, Component, Geometry, Machine, Settings, Transform, default_machine
from sn_slicer.contours import classify_contour
from sn_slicer.conventional import conventional_paths, parse_gcode
from sn_slicer.export import export_program, load_replay, save_replay
from sn_slicer.field import RotationField
from sn_slicer.geometry import Document, load_document, mesh_from_polygon
from sn_slicer.examples import demo_mesh
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import expression, rotation, transform_points
from sn_slicer.notebook_math import barycentric_coordinates
from sn_slicer.planner import Planner


def test_batched_cone_distance_retains_conservative_staircase():
    geometry = Geometry(kind='cone', radius=2, height=6, offset=(1, 2, 3))
    local = np.random.default_rng(9).uniform([-3, -3, -7], [3, 3, 1], (400, 3))
    expected = []
    planes = np.linspace(0, geometry.height, 25)
    for low, high in zip(planes[:-1], planes[1:]):
        q = np.column_stack((np.linalg.norm(local[:, :2], axis=1)-geometry.radius*high/geometry.height,
                             np.abs(local[:, 2]+geometry.height-(low+high)/2)-(high-low)/2))
        expected.append(np.linalg.norm(np.maximum(q, 0), axis=1)+np.minimum(q.max(axis=1), 0))
    actual = signed_shape_distance(local+geometry.offset, geometry, np.zeros((2, 3)))
    np.testing.assert_allclose(actual, np.min(expected, axis=0), rtol=1e-13, atol=1e-13)


def test_individual_bead_bounds_cull_matches_full_shape_checks(tmp_path, monkeypatch):
    import sn_slicer.collision as collision
    settings = Settings(record_state=False, record_replay=False, visual_enabled=False)
    audit = Audit(settings, tmp_path)
    try:
        kin = Kinematics(default_machine())
        world = CollisionWorld(kin, settings, audit)
        for z in (.4, .8, 1.2, 3.6, 4., 4.4):
            for y in (-2., 0., 2.):
                world.deposit(np.array([-3., y, z]), np.array([3., y, z]))
        rng = np.random.default_rng(13)
        q = np.tile(kin.home, (100, 1))
        q[:, :3] = rng.uniform([-4., -4., .4], [4., 4., 7.], (100, 3))
        q[:, -1] = rng.uniform(-180, 180, len(q))
        optimized = [world.check_pose(kin.forward(j)).clear for j in q]
        monkeypatch.setattr(collision, '_within_bounds', lambda points, bounds, radii: np.ones(len(points), bool))
        original = [world.check_pose(kin.forward(j)).clear for j in q]
        assert optimized == original
        assert any(optimized) and not all(optimized)
    finally:
        audit.close()


def test_material_bounds_pruning_matches_detailed_collision_checks(tmp_path):
    settings = Settings(record_state=False, record_replay=False, visual_enabled=False)
    audit = Audit(settings, tmp_path)
    try:
        kin = Kinematics(default_machine())
        world = CollisionWorld(kin, settings, audit)
        world.deposit(np.array([-3., 0., .4]), np.array([3., 0., .4]))
        bounds = world.material_bounds.copy()
        for x, z, tilt in [(0, .4, 0), (0, 2, 0), (10, 5, 0), (0, 1, 20), (-4, 3, -25)]:
            q = kin.home.copy(); q[0], q[2], q[3] = x, z, tilt
            pose = kin.forward(q)
            world.material_bounds = None
            detailed = world.check_pose(pose)
            world.material_bounds = bounds.copy()
            bounded = world.check_pose(pose)
            assert (bounded.clear, bounded.pair) == (detailed.clear, detailed.pair)
    finally:
        audit.close()


def test_collision_query_includes_beads_taller_than_line_width(tmp_path):
    settings = Settings(layer_height=5, line_width=.45, record_state=False, record_replay=False)
    audit = Audit(settings, tmp_path)
    try:
        kin = Kinematics(default_machine())
        world = CollisionWorld(kin, settings, audit)
        world.deposit(np.array([-.1, 0., 5.]), np.array([.1, 0., 5.]))
        q = kin.home.copy(); q[2] = 7.3
        collision = world.check_pose(kin.forward(q))
        assert not collision.clear
        assert collision.pair == (kin.machine.tool, 'printed_material')
    finally:
        audit.close()


def test_principal_rotations_match_reference_and_preserve_fixed_axis():
    from scipy.spatial.transform import Rotation
    for axis in np.r_[np.eye(3), -np.eye(3)]:
        fixed = np.flatnonzero(axis)[0]
        for degrees in (-360., -109., -.1, 0., 23., 180., 359.):
            matrix = rotation(axis, degrees)
            np.testing.assert_allclose(matrix[:3, :3], Rotation.from_rotvec(axis*np.deg2rad(degrees)).as_matrix(), atol=1e-14)
            np.testing.assert_array_equal(matrix[fixed, :3], np.eye(3)[fixed])


@pytest.fixture
def settings():
    # Full state capture is checked by test_state_log and GUI integration;
    # numerical checks do not need large residual-history files.
    return Settings(layer_height=.5, walls=1, infill=0, solid_layers=0, segment_length=3, ik_seeds=4, log_steps=False, record_replay=False, record_state=False, visual_enabled=False)


@pytest.fixture
def audit(tmp_path, settings):
    log = Audit(settings, tmp_path)
    yield log
    log.close()


def test_arbitrary_line_rotation_and_safe_expressions():
    assert np.allclose(transform_points(rotation([1, 1, 0], 180, [2, 2, 0]), [3, 1, 0]), [1, 3, 0])
    assert expression("sin(radians(q))*2")(90) == pytest.approx(2)
    for bad in ["__import__('os')", "q.__class__", "[q][0]", "2**1000000"]:
        with pytest.raises((ValueError, SyntaxError)):
            expression(bad)(1)


def test_coupled_transform_and_parent_chain():
    machine = default_machine()
    machine.axes[-1].transforms.append(Transform(kind="translate", vector=("0", "0", "q/360*5")))
    kin = Kinematics(machine); q = kin.home.copy(); q[-1] = 180
    pose = kin.forward(q)
    assert pose.frames["bed"][2, 3] == pytest.approx(2.5)
    assert np.allclose(pose.tip, [0, 0, 120])


def test_machine_rejects_cycles_duplicate_letters_and_invalid_domains():
    data = default_machine().model_dump()
    data["components"][0]["parent"] = "bed"
    with pytest.raises(ValueError):
        Machine.model_validate(data)
    data = default_machine().model_dump(); data["axes"][1]["letter"] = "X"
    with pytest.raises(ValueError):
        Machine.model_validate(data)


def test_intent_preserves_facets_and_detects_curve():
    square = np.array([[0,0],[10,0],[10,10],[0,10],[0,0]])
    circle = np.column_stack((np.cos(np.linspace(0, 2*np.pi, 65)), np.sin(np.linspace(0, 2*np.pi, 65))))
    assert not classify_contour(square).curved
    assert classify_contour(circle).curved
    assert not classify_contour(circle, "faceted").curved
    assert classify_contour(square, "curved").curved


def test_barycentric_signed_outside_and_degenerate():
    vertices = np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
    assert np.allclose(barycentric_coordinates(vertices, [.25,.25,.25]), [.25]*4)
    assert barycentric_coordinates(vertices, [2,0,0]).min() < 0
    with pytest.raises(ValueError):
        barycentric_coordinates(np.zeros((4, 3)), [0,0,0])


def test_modal_gcode_handles_absolute_relative_and_reset():
    text = "G21\nG90\nM82\nG1 X0 Y0 Z.2\nG1 X10 E1\nG92 E0\nG1 Y10 E1\nM83\nG1 X0 E1\nG1 E-.8\n"
    paths = list(parse_gcode(text, spacing=3))
    assert sum(p.extrusion.sum() for p in paths) == pytest.approx(3)
    assert np.allclose(paths[-1].points[-1], [0,10,.2])
    with pytest.raises(PlanningError):
        list(parse_gcode("G2 X5 Y5 I1 E1"))


def test_conventional_infill_respects_holes(audit, settings):
    polygon = Polygon([[-6,-6],[6,-6],[6,6],[-6,6]], holes=[[[-2,-2],[-2,2],[2,2],[2,-2]]])
    mesh = mesh_from_polygon(polygon, 0, 1)
    settings.infill = .5
    for path in conventional_paths(mesh, settings, audit):
        for point in path.points:
            assert polygon.buffer(1e-6).covers(Point(point[:2]))


def test_mushroom_core_then_two_side_chunks_conserves_volume(audit, settings):
    mesh = demo_mesh("mushroom")
    chunks = decompose(mesh, settings, audit)
    assert len(chunks) == 3
    assert sum(c.mesh.volume for c in chunks) == pytest.approx(mesh.volume, rel=1e-4)
    assert all(c.parent == chunks[0].id for c in chunks[1:])
    assert all(abs(c.to_part[:3, 2][1]) > .99 for c in chunks[1:])


def test_ik_side_build_rolls_bed(audit, settings):
    machine = default_machine(); kin = Kinematics(machine)
    candidates = kin.solve([0,10,10], [0,1,0], [1,0,0], kin.home, settings, audit, broad=True)
    assert candidates
    pose = candidates[0].pose
    assert np.linalg.norm(pose.tip-transform_points(pose.frames["bed"], [0,10,10])) < settings.position_tolerance
    assert np.dot(pose.up, pose.frames["bed"][:3,:3] @ [0,1,0]) > .999


def test_round_bed_rejects_corners_inside_its_bounding_box(audit, settings):
    machine = default_machine()
    machine.components[0].geometry = Geometry(kind="cylinder", radius=5, height=8, offset=(0,0,-4))
    mesh = trimesh.creation.box((8,8,1)); mesh.apply_translation((0,0,.5))
    document = Document(mesh, "square-on-round-bed", "test", np.zeros(3))
    with pytest.raises(PlanningError, match="footprint"):
        Planner(document, machine, settings, audit).run()


def test_rotary_orientation_uses_a_tangent_perpendicular_to_custom_tool_up(audit, settings):
    machine = default_machine(); machine.tool_up = (0, 2, 0)
    kin = Kinematics(machine)
    assert abs(np.dot(kin.tool_tangent, machine.tool_up)) < 1e-12
    candidates = kin.solve([0,0,10], [0,1,0], [0,0,-1], kin.home, settings, audit, rotary=True)
    assert candidates and candidates[0].tangent_error < settings.orientation_tolerance


def test_collision_rejects_bed_penetration_and_swept_obstacle(audit, settings):
    machine = default_machine(); kin = Kinematics(machine); world = CollisionWorld(kin, settings, audit)
    bad = kin.home.copy(); bad[2] = -2
    assert not world.check_pose(kin.forward(bad)).clear
    assert world.check_pose(kin.forward(kin.home)).clear
    obstacle = Component(name="fixture", geometry=Geometry(size=(3,3,3), offset=(0,0,40)))
    machine.components.append(obstacle); kin = Kinematics(machine); world = CollisionWorld(kin, settings, audit)
    start = kin.home.copy(); end = start.copy(); start[0] = -15; end[0] = 15; start[2] = end[2] = 20
    assert not world.sweep(start, end).clear


def test_field_identity_roundtrip(audit, settings):
    mesh = demo_mesh("cube")
    field = RotationField(mesh, settings, audit)
    for point in ([0,0,1], [2,2,4], [-2,-1,6]):
        position, normal, scale = field.map_point(np.array(point))
        assert np.allclose(position, point, atol=1e-6)
        assert np.allclose(normal, [0,0,1], atol=1e-6)
        assert scale == pytest.approx(1, abs=1e-6)
    with pytest.raises(PlanningError):
        field.map_point(np.array([100,100,100]))


def test_field_exact_containment_handles_vtk_locator_miss(audit, settings, monkeypatch):
    field = RotationField(demo_mesh("cube"), settings, audit)
    monkeypatch.setattr(type(field.grid), "find_containing_cell", lambda *args, **kwargs: -1)
    point, normal, scale = field.map_point(np.array([0.,0,4]))
    assert np.allclose(point, [0,0,4], atol=1e-6)
    assert scale == pytest.approx(1)


def test_inverse_cell_window_restores_exact_tree_tie_order(audit):
    from sn_slicer.field import _CellWindow

    class ReverseWindowTree:
        def __init__(self):
            self.queries = []

        def intersection(self, bounds):
            window = bounds[3]-bounds[0] > 1e-4
            self.queries.append(window)
            return iter((1, 0) if window else (0, 1))

    field = RotationField.__new__(RotationField)
    field.audit = audit
    field.layer_spacing = None
    field.original = field.warped = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                                              [0., 0., 1.], [0., 0., -1.]])
    field.cells = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    field.normals = np.tile([0., 0., 1.], (2, 1))
    field.vertex_normals = np.tile([0., 0., 1.], (5, 1))
    field.cell_inverses = field.jacobians = np.array([np.eye(3), np.diag([1., 1., -1.])])
    field.scales = np.array([2., 3.])
    field.cell_index = ReverseWindowTree()
    tetrahedra = field.warped[field.cells]
    field._cell_window = _CellWindow(field.cell_index, tetrahedra.min(axis=1), tetrahedra.max(axis=1), .3)

    assert field.map_point([.2, .3, 0.])[2] == 2.
    assert field.map_point([.2, .3, -.05])[2] == 3.
    assert field.cell_index.queries == [True, False]


def test_end_to_end_cube_export_replay_and_no_skipped_extrusion(tmp_path, settings):
    settings.record_replay = True; settings.visual_enabled = True
    mesh = trimesh.creation.box([4,4,1]); mesh.apply_translation([0,0,.5])
    doc = Document(mesh, "cube", "test", np.zeros(3)); machine = default_machine()
    log = Audit(settings, tmp_path)
    try:
        plan = Planner(doc, machine, settings, log).run()
    finally:
        log.close()
    assert plan.complete
    assert all(i.seconds > 0 for i in plan.instructions)
    assert any(i.kind == "extrude" and i.extrusion > 0 for i in plan.instructions)
    target = export_program(plan, tmp_path/"cube.gcode")
    text = target.read_text()
    assert "G93" in text and "M83" in text and "main.ipynb" in text
    save_replay(tmp_path/"cube.snreplay", doc, machine, settings, log.events_path, plan)
    metadata, replay_machine, _, replay_mesh, events = load_replay(tmp_path/"cube.snreplay")
    assert metadata["complete"] and len(events) > 1
    assert np.allclose(replay_mesh.bounds, mesh.bounds)
    plan.complete = False
    with pytest.raises(PlanningError):
        export_program(plan, tmp_path/"invalid.gcode")


def test_open_mesh_fails_with_actionable_diagnostic(tmp_path):
    mesh = trimesh.creation.box(); mesh.update_faces(np.arange(len(mesh.faces)-1))
    file = tmp_path/"open.stl"; mesh.export(file)
    with pytest.raises(PlanningError, match="watertight"):
        load_document(file)
