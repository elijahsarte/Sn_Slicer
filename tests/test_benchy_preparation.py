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
    document = load_document(Path(__file__).resolve().parents[1]/"examples/benchy upsidedown tilted.stl")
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
    monkeypatch.setattr('sn_slicer.field.build_alignment_vectors',lambda direction,*args:np.zeros_like(direction))
    monkeypatch.setattr('sn_slicer.deformation.geodesic_build_candidate',lambda *args:(None,{'reason':'not part of this candidate family'}))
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
