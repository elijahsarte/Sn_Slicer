from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.chunks import decompose
from sn_slicer.config import Axis, Settings, Transform, default_machine
from sn_slicer.deformation import GradientDeformation, untangle_local
from sn_slicer.field import RotationField
from sn_slicer.geometry import load_document
from sn_slicer.kinematics import Kinematics
from sn_slicer.notebook_field import support_routes
from sn_slicer.snapshot import StateReader


def settings():
    return Settings(record_state=True, state_solver_iterations=False, visual_enabled=False, record_replay=False)


def test_logged_arm_topology_carries_nozzle_and_can_reach_downward_pose():
    machine = default_machine()
    next(c for c in machine.components if c.name == "nozzle").parent = "arm"
    for index, vector in enumerate((("1","0","0"), ("0","0","1"), ("0","1","0"))):
        machine.axes.append(Axis(name=f"arm_rotate_{index+1}",component="arm",
                                transforms=[Transform(vector=vector)]))
    kin = Kinematics(machine)
    q = np.array([5.,0.,60.,0.,0.,0.,180.,0.,0.])
    kin.check_limits(q)
    pose = kin.forward(q)
    np.testing.assert_allclose(pose.tip, [5.,0.,60.], atol=1e-12)
    np.testing.assert_allclose(pose.up, [0.,0.,-1.], atol=1e-12)
    np.testing.assert_allclose(pose.frames["nozzle"], pose.frames["arm"], atol=1e-12)


def test_benchy_partition_retains_upper_island_without_second_subtraction(tmp_path):
    document = load_document(Path(__file__).resolve().parents[2]/"examples/benchy upsidedown tilted.stl")
    audit = Audit(settings(), tmp_path)
    try:
        chunks = decompose(document.mesh, settings(), audit)
        assert len(chunks) > 1
        assert chunks[0].mesh.volume == pytest.approx(471.353896, abs=.002)
        assert sum(c.mesh.volume for c in chunks) == pytest.approx(document.mesh.volume, abs=1e-4)
        # Nonzero upper-hull solids must remain in the unprinted branches.
        assert max(c.mesh.bounds[1, 2] for c in chunks[1:]) > 20
    finally:
        audit.close()


def test_point_neighbour_support_routes_include_vertex_only_connection():
    vertices = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1],
                         [-1,0,0], [0,-1,0], [0,0,-1]], dtype=float)
    cells = np.array([[0,1,2,3], [0,4,5,6]])
    centers = vertices[cells].mean(axis=1)
    graph, distances, roots, highest = support_routes(vertices, cells, centers, np.array([0]))
    assert graph[0,1] > 0 and distances[1] > 0
    assert roots.tolist() == [0,0]
    assert highest[1] == centers[0,2] > centers[1,2]


@pytest.mark.parametrize("height", [1., 1e-7])
def test_gradient_energy_reproduces_rigid_rotation_and_keeps_anchor(height, tmp_path):
    original = np.array([[0,0,0], [2,0,0], [0,3,0], [0,0,height]], dtype=float)
    cells = np.array([[0,1,2,3]])
    edges = (original[1:]-original[0]).T[None]
    matrix = Rotation.from_euler("xyz", [20,10,-30], degrees=True).as_matrix()
    audit = Audit(settings(), tmp_path)
    try:
        solver = GradientDeformation(original, cells, edges, np.linalg.det(edges), np.array([0]), original[[0]])
        warped, stats = solver.solve(matrix[None], audit)
        np.testing.assert_allclose(warped, original @ matrix.T, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(warped[0], original[0])
        assert all(entry["status"] in (0,1,2) for entry in stats)
    finally:
        audit.close()


def test_local_repair_restores_positive_volume_without_moving_fixed_base(tmp_path):
    original = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,.1]], dtype=float)
    cells = np.array([[0,1,2,3]])
    candidate = original.copy(); candidate[3,2] = -.02
    audit = Audit(settings(), tmp_path)
    try:
        repaired, stats = untangle_local(original,cells,np.array([.1]),candidate,np.array([0,1,2]),audit,.1)
        assert stats["success"] and repaired is not None
        np.testing.assert_array_equal(repaired[:3], original[:3])
        assert np.linalg.det((repaired[1:]-repaired[0]).T)/.1 > .05
        assert np.max(np.abs(repaired-candidate)) <= .1
    finally:
        audit.close()


def test_reduced_repair_splits_only_across_inactive_constraints(tmp_path):
    from sn_slicer.deformation import _repair_displacement

    first = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., -.02]])
    second = first.copy()
    second[3, 2] = -.03
    bridge = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    base = np.array([first, second, *([bridge]*80)])
    indices = np.array([[-1, -1, -1, 0], [-1, -1, -1, 1], *([[-1, -1, 0, 1]]*80)])
    determinants = np.full(len(base), .1)
    audit = Audit(settings(), tmp_path)
    try:
        correction, report = _repair_displacement(base, indices, determinants, 2, audit, .1)
        assert report['success']
        assert report['maximum_active_components'] == 2
        assert report['optimized_cell_constraints'] == 2
        np.testing.assert_allclose(correction, [[0., 0., .0251], [0., 0., .0351]], atol=1e-10)
        moved = indices >= 0
        base[moved] += correction[indices[moved]]
        edges = (base[:, 1:]-base[:, :1]).transpose(0, 2, 1)
        assert np.all(np.linalg.det(edges)/determinants >= .051-1e-7)
    finally:
        audit.close()


def test_geodesic_strengths_reuse_one_unchanged_base_coordinate(tmp_path, monkeypatch):
    from sn_slicer import deformation

    original = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., .1]])
    cells = np.arange(4).reshape(1, 4)
    fixed = np.array([0, 1, 2])
    audit = Audit(settings(), tmp_path)
    shortest_paths = deformation.attachment_distance
    calls = []

    def count(*args):
        calls.append(1)
        return shortest_paths(*args)

    monkeypatch.setattr(deformation, 'attachment_distance', count)
    try:
        coordinate = deformation.attachment_coordinate(original, cells, fixed, original[fixed], audit)
        base = coordinate(0.).copy()
        smoothed = [coordinate(strength) for strength in (.01, .1, 1.)]
        assert calls == [1]
        np.testing.assert_array_equal(coordinate(0.), base)
        for strength, result in zip((.01, .1, 1.), smoothed):
            fresh = deformation.attachment_coordinate(original, cells, fixed, original[fixed], audit)
            np.testing.assert_array_equal(result, fresh(strength))
            np.testing.assert_array_equal(result[fixed], base[fixed])
    finally:
        audit.close()


def test_disconnected_repairs_match_independent_tetrahedra(tmp_path):
    first = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., .1]])
    original = np.concatenate((first, first+[3., 0., 0.]))
    candidate = original.copy()
    candidate[[3, 7], 2] = [-.02, -.04]
    cells = np.arange(8).reshape(2, 4)
    fixed = np.array([0, 1, 2, 4, 5, 6])
    audit = Audit(settings(), tmp_path)
    try:
        repaired, stats = untangle_local(original, cells, np.array([.1, .1]), candidate, fixed, audit, .1,
                                         ratios=np.array([-.2, -.4]), minimum_z=-.01)
        assert stats["independent_components"] == 2
        assert stats["success"] and not stats.get("joint_fallback")
        expected = np.concatenate([
            untangle_local(original[region], cells[:1], np.array([.1]), candidate[region],
                           np.array([0, 1, 2]), audit, .1)[0]
            for region in (slice(0, 4), slice(4, 8))
        ])
        np.testing.assert_array_equal(repaired, expected)
        np.testing.assert_array_equal(repaired[fixed], original[fixed])
    finally:
        audit.close()


@pytest.mark.parametrize('roof,feasible', [(.02, True), (.009, False)])
def test_reduced_local_repair_checks_previously_valid_incident_cells(tmp_path, roof, feasible):
    from sn_slicer.deformation import _repair_displacement

    def at_height(z):
        return np.array([[0., 0., z], [1., 0., z], [0., 1., z], [0., 0., -.02]])

    base = np.array([at_height(0.), at_height(roof), *([at_height(-.5)]*80)])
    indices = np.tile([-1, -1, -1, 0], (len(base), 1))
    old = np.full(len(base), .1)
    old[1] *= -1
    audit = Audit(settings(), tmp_path)
    try:
        result, report = _repair_displacement(base, indices, old, 1, audit, .1)
        if feasible:
            assert report['optimized_cell_constraints'] == 1
            assert report['reduced_constraint_passes'] == 1
            base[:, 3] += result[0]
            edges = (base[:, 1:]-base[:, :1]).transpose(0, 2, 1)
            assert np.all(np.linalg.det(edges)/old >= .051-1e-7)
        else:
            assert result is None
            assert report['reduced_constraint_passes'] >= 2
    finally:
        audit.close()


def test_bounded_repair_rejects_unreachable_substrate_height_before_solving(tmp_path, monkeypatch):
    original = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., .1]])
    candidate = original.copy()
    candidate[3, 2] = -.2
    cells = np.arange(4).reshape(1, 4)
    fixed = np.array([0, 1, 2])
    monkeypatch.setattr("sn_slicer.deformation.minimize", lambda *a, **kw: pytest.fail("infeasible repair entered SLSQP"))
    audit = Audit(settings(), tmp_path)
    try:
        _, report = untangle_local(original, cells, np.array([.1]), candidate, fixed, audit, .1, minimum_z=-.02)
        assert report == {"attempted": False, "reason": "below_bounded_repair"}
        candidate[3, 2] = -.02
        candidate[0, 2] = -.03
        _, report = untangle_local(original, cells, np.array([.1]), candidate, fixed, audit, .1,
                                   ratios=np.array([-.2]), minimum_z=-.02)
        assert report == {"attempted": False, "reason": "below_at_unmoved_vertex"}
    finally:
        audit.close()


def test_curved_attachment_reports_fixed_cell_contradiction_before_optimization(tmp_path, monkeypatch):
    vertices = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype=float)
    mesh = trimesh.Trimesh(vertices, [[0,2,1],[0,1,3],[0,3,2],[1,2,3]], process=False)
    audit = Audit(settings(), tmp_path)
    monkeypatch.setattr("sn_slicer.notebook_field.rotation_vectors", lambda *a: pytest.fail("Optimizer must not run"))
    try:
        with pytest.raises(PlanningError) as error:
            RotationField(mesh, settings(), audit, vertices)
        assert error.value.code == "FIELD_SUBSTRATE_CHART"
        assert not error.value.details["kinematics_evaluated"]
        assert len(error.value.details["locked_cells"]) > 0
    finally:
        audit.close()
    reader = StateReader(audit.state_path)
    try:
        assert len(reader.state("field_domain")["locked_cells"]) > 0
    finally:
        reader.close()


def test_rejected_quartic_candidate_does_not_discard_valid_linear_solution(tmp_path, monkeypatch):
    mesh = trimesh.creation.box([2,2,2]); mesh.apply_translation([0,0,1])
    monkeypatch.setattr("sn_slicer.notebook_field.rotation_vectors", lambda p,c,*a: np.tile([0.,.01,0.],(len(c),1)))
    monkeypatch.setattr("sn_slicer.notebook_field.refine_deformation", lambda a,free,cells,rhs,initial,audit: initial+1e4)
    audit = Audit(settings(), tmp_path)
    try:
        field = RotationField(mesh, settings(), audit)
        assert field.mesh.is_volume
    finally:
        audit.close()
    reader = StateReader(audit.state_path)
    try:
        attempts = reader.state("field_attempts")
        assert attempts[0]["method"] == "quartic_compatibility" and not attempts[0]["accepted"]
        assert attempts[1]["method"] == "linear_compatibility" and attempts[1]["accepted"]
        assert attempts[1]["strength"] == 1
    finally:
        reader.close()


def test_noninverting_reentrant_chart_is_not_reported_as_a_tetrahedral_fold(tmp_path,monkeypatch):
    mesh=trimesh.creation.box([2.,2.,2.])
    support=mesh.vertices[mesh.vertices[:,2]==1.]
    # Isolate the unchanged-coordinate candidate family. The real domain and
    # every determinant/substrate test still run; other charts are outside
    # this diagnostic regression's scope.
    monkeypatch.setattr('sn_slicer.math3d.build_alignment_vectors',lambda direction,*args:np.zeros_like(direction))
    monkeypatch.setattr('sn_slicer.deformation.geodesic_build_candidate',lambda *args, **kwargs:(None,{'reason':'not part of this candidate family'}))
    audit=Audit(settings(),tmp_path)
    try:
        with pytest.raises(PlanningError) as error:
            RotationField(mesh,settings(),audit,support)
        assert error.value.code=='FIELD_SUBSTRATE_ORDER'
        assert error.value.details['machine_printability']=='undetermined'
        candidates=error.value.details['candidates']
        assert any(c['minimum_volume_ratio']>.99 and not c['above_substrate'] for c in candidates)
        assert all(c['supported_order'] is None for c in candidates)
    finally:audit.close()
