"""Regression checks for resolution-bounded search and topology-neutral recovery."""
import numpy as np
import trimesh
from sn_slicer.audit import Audit
from sn_slicer.config import Settings
from sn_slicer.geometry import Document
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import transform_points
from sn_slicer.planner import Planner
from sn_slicer.quality import candidate_quality, pose_quality
from sn_slicer.local_motion import can_refine_source_edge
from sn_slicer.field_charts import planar_layer_order
from test_generic_ik import _arbitrary_machine

class QuietAudit:
    def checkpoint(self): pass

def test_measured_failed_run_edge_cannot_refine_indefinitely():
    settings=Settings()
    a=np.array([-.5279648650436833,24.531297797500272,15.934115626956425])
    b=np.array([-.5279258149491641,24.53129845221744,15.93411533597494])
    assert not can_refine_source_edge(np.linalg.norm(b-a),12,.1,settings)
    assert not can_refine_source_edge(np.linalg.norm(b-a),0,.1,settings)
    assert can_refine_source_edge(.16,0,.1,settings)

def test_tcp_projection_on_nonlinear_nested_machine():
    kin=Kinematics(_arbitrary_machine())
    seed=kin.home.astype(float)
    goal=seed.copy();goal[:4]+=[.2,.3,-.4,.1]
    actual=kin.forward(goal)
    target=transform_points(np.linalg.inv(actual.frames[kin.machine.bed]),actual.tip)
    proposed=kin.generic_ik.project_tcp(target,seed)
    assert proposed is not None
    np.testing.assert_allclose(proposed.tip,transform_points(proposed.frames[kin.machine.bed],target),atol=1e-8)
    assert np.all(proposed.q>=kin.minimum) and np.all(proposed.q<=kin.maximum)
    np.testing.assert_array_equal(proposed.q[4:],seed[4:])

def test_undeformed_chart_requires_real_preceding_material():
    child=trimesh.creation.box(extents=[4,4,1]);child.apply_translation([0,0,.5])
    parent=trimesh.creation.box(extents=[4,4,1]);parent.apply_translation([0,0,-.5])
    settings=Settings(layer_height=.2)
    assert planar_layer_order(child,parent,settings,QuietAudit())
    floating=parent.copy();floating.apply_translation([0,0,-3])
    assert not planar_layer_order(child,floating,settings,QuietAudit())
    overlapping=parent.copy();overlapping.apply_translation([0,0,.7])
    assert not planar_layer_order(child,overlapping,settings,QuietAudit())


def test_curved_attachment_witness_uses_mapped_layer_spacing():
    from shapely.geometry import box
    from sn_slicer.field_substrate import parent_witness

    original = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [0., 0., 2.]])
    chart = original * [1., 1., .5]
    cells = np.array([[0, 1, 2, 3]])
    jacobians = np.diag([1., 1., 2.])[None]
    normals = np.tile([0., 0., 1.], (4, 1))
    parent = trimesh.creation.box(extents=[4., 4., .2])
    parent.apply_translation([0., 0., -.1])
    settings = Settings(layer_height=.4)
    area = box(.1, .1, .3, .3)
    witness = parent_witness(chart, original, cells, jacobians, normals,
                             parent, settings, QuietAudit())
    assert witness(.4, .4, area)

    adjacent = trimesh.creation.box(extents=[2., 4., .2])
    adjacent.apply_translation([-1.05, 0., -.1])
    lateral = parent_witness(chart, original, cells, jacobians, normals,
                             adjacent, settings, QuietAudit())
    assert lateral(.4, .4, area)

    parent.apply_translation([0., 0., -1.])
    floating = parent_witness(chart, original, cells, jacobians, normals,
                              parent, settings, QuietAudit())
    assert not floating(.4, .4, area)


def test_curved_parent_search_finds_surface_inside_slab_when_nearest_is_outside():
    from sn_slicer.field_substrate import _triangle_in_support_slab

    triangle = np.array([[-.05, -.1, .1], [-.05, .1, .1], [.4, 0., -.1]])
    point = np.zeros(3)
    normal = np.array([0., 0., 1.])
    nearest = trimesh.triangles.closest_point(triangle[None], point[None])[0]
    assert abs(nearest@normal) > .02
    assert _triangle_in_support_slab(triangle, point, normal, .02, .3)
    assert not _triangle_in_support_slab(triangle, point, normal, .02, .1)
    assert not _triangle_in_support_slab(triangle+[0., 0., 1.], point, normal, .02, .3)


def test_bounded_tcp_offsets_are_ranked_against_source_on_general_machine(tmp_path):
    machine = _arbitrary_machine()
    settings = Settings(record_state=False, position_tolerance=.08)
    audit = Audit(settings, tmp_path)
    try:
        planner = Planner(Document(trimesh.creation.box(), "offset", "offset", np.zeros(3)),
                          machine, settings, audit)
        kin = planner.kinematics
        assert not kin.wrist_sequence
        planner.q = kin.home.astype(float)
        pose = kin.forward(planner.q)
        bed = pose.frames[machine.bed]
        planner.current_point = transform_points(np.linalg.inv(bed), pose.tip)
        normal = bed[:3, :3].T @ pose.up
        tangent = bed[:3, :3].T @ pose.frames[machine.tool][:3, :3] @ kin.tool_tangent
        target = planner.current_point + .2*tangent
        options = planner._spatial_contact_candidates(target, normal, tangent, normal)
        assert options and not planner.plan.instructions
        assert [candidate_quality(c) for c in options] == sorted(candidate_quality(c) for c in options)
        lateral = []
        for candidate in options:
            frame = candidate.pose.frames[machine.bed]
            expected = pose_quality(kin, candidate.pose, transform_points(frame, target), planner.q)
            np.testing.assert_array_equal(candidate.score, expected)
            assert 0 < expected[2] <= settings.position_tolerance+1e-9
            offset = transform_points(np.linalg.inv(frame), candidate.pose.tip)-target
            lateral.append(abs(offset@np.cross(normal, tangent)))
        assert max(lateral) > settings.position_tolerance*.25
    finally:
        audit.close()


def test_stroke_normal_proposals_require_earlier_material(tmp_path):
    machine = _arbitrary_machine()
    settings = Settings(record_state=False)
    audit = Audit(settings, tmp_path)
    try:
        planner = Planner(Document(trimesh.creation.box(), "stroke", "stroke", np.zeros(3)),
                          machine, settings, audit)
        kin = planner.kinematics
        planner.q = kin.home.astype(float)
        pose = kin.forward(planner.q)
        bed = pose.frames[machine.bed]
        normal = bed[:3, :3].T @ pose.up
        tangent = bed[:3, :3].T @ pose.frames[machine.tool][:3, :3] @ kin.tool_tangent
        start = planner._actual_point()
        end = start + .2*tangent
        planner.support.bed = None
        planner._layer_thickness = .4
        assert not planner._supported_straight_postures(end, normal, tangent, normal, False)

        planner.support.add(start-.4*normal, end-.4*normal, normal, .4)
        witnesses = planner._supported_straight_postures(end, normal, tangent, normal, False)
        assert witnesses
        assert not planner.plan.instructions
        for candidate in witnesses:
            nominal = transform_points(candidate.pose.frames[machine.bed], end)
            assert np.linalg.norm(candidate.pose.tip-nominal) <= settings.position_tolerance
    finally:
        audit.close()
def test_tilted_parent_witness_uses_real_surface_and_the_bounded_height(tmp_path):
    from sn_slicer.field_substrate import _tilted_parent_support

    audit = Audit(Settings(record_state=False), tmp_path)
    try:
        substrate = trimesh.creation.box([.1, .1, .1])
        substrate.apply_translation([.8, 0., -.05])
        point, normal = np.array([0., 0., .4]), np.array([0., 0., 1.])
        assert _tilted_parent_support(point, normal, .4, .02, substrate, audit)
        substrate.apply_translation([1., 0., 0.])
        assert not _tilted_parent_support(point, normal, .4, .02, substrate, audit)
        substrate.apply_translation([-1., 0., .9])
        assert _tilted_parent_support(point, normal, .4, .02, substrate, audit)
    finally:
        audit.close()
