"""General regression: curved contour rotary priority and axis-independent terminal tips.

No model names or captured instruction indices are present in production code.
The eight-axis topology is a real-world configuration used to test arbitrary
machine graphs, not an exception in the planner.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.config import Machine, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import transform_points, unit
from sn_slicer.quality import deposition_mode_rank
from sn_slicer.subdomain_split import terminal_prism_cut


class Audit:
    def checkpoint(self):
        pass

    def emit(self, *args, **kwargs):
        pass

    def set_state(self, *args, **kwargs):
        pass

    def optional_search_deadline(self, *args):
        from contextlib import nullcontext
        return nullcontext()


def _recorded_machine():
    file = Path(__file__).parent / 'fixtures' / 'recorded_eight_axis_machine_v23.json'
    return Machine.model_validate(json.loads(file.read_text()))


def _curved_target(kin):
    q = kin.home.copy()
    q[:3] = [2., -8., 30.]
    q[3:] = [20., 8., 12., -10., 6.]
    pose = kin.forward(q)
    bed = pose.frames[kin.machine.bed]
    tool = pose.frames[kin.machine.tool]
    point = transform_points(np.linalg.inv(bed), pose.tip) + [0.1, 0., 0.02]
    normal = bed[:3, :3].T @ pose.up
    initial = bed[:3, :3].T @ tool[:3, :3] @ kin.tool_tangent
    # A chord turning less than the configured 3 degree orientation tolerance
    # is precisely where the old affine fast path continually froze the axes.
    tangent = unit(np.cos(np.radians(.7)) * initial +
                   np.sin(np.radians(.7)) * np.cross(normal, initial))
    return q, point, normal, tangent


def test_small_curved_chord_prefers_actually_rotating_continuation():
    kin = Kinematics(_recorded_machine())
    q, point, normal, tangent = _curved_target(kin)
    settings = Settings()
    held = kin.generic_ik.affine_continuation(point, normal, tangent, q,
                                              settings, rotary=True)
    assert held is not None  # the old premature exit was available
    assert np.array_equal(held.pose.q[kin.rotary], q[kin.rotary])
    chosen = kin.solve(point, normal, tangent, q, settings, Audit(), rotary=True)
    assert chosen
    assert np.any(np.abs(chosen[0].pose.q[kin.rotary] - q[kin.rotary]) > 1e-7)
    assert chosen[0].orientation_error <= settings.orientation_tolerance


def test_straight_contour_still_uses_fast_conventional_axes():
    kin = Kinematics(_recorded_machine())
    q, point, normal, tangent = _curved_target(kin)
    chosen = kin.solve(point, normal, tangent, q, Settings(), Audit(), rotary=False)
    assert chosen
    assert np.array_equal(chosen[0].pose.q[kin.rotary], q[kin.rotary])


def test_progressive_field_reorientation_improves_normal_without_moving_tcp_off_edge():
    from sn_slicer.math3d import angle
    from sn_slicer.planner import Planner

    kin = Kinematics(_recorded_machine())
    settings = Settings()
    q = kin.home.copy()
    q[3] = 80.
    pose = kin.forward(q)
    held_normal = pose.frames[kin.machine.bed][:3, :3].T @ pose.up
    start = np.array([0., 0., 1.])
    end = start + [.2, 0., 0.]
    normal = np.array([0., 0., 1.])
    tangent = np.array([1., 0., 0.])
    held = kin.generic_ik.affine_continuation(start, held_normal, tangent, q, settings)
    assert held is not None
    planner = Planner.__new__(Planner)
    planner.kinematics, planner.machine = kin, kin.machine
    planner.settings, planner.audit = settings, Audit()
    planner.q, planner.current_point, planner._curve = held.pose.q, start, None
    nominal = kin.generic_ik.rotary_orientation_continuation(
        end, normal, tangent, planner.q, settings, rotary=False)
    assert nominal is not None
    proposals = list(planner._field_normal_recovery(end, normal, tangent, held_normal, [nominal]))
    assert proposals
    assert all(k.orientation_error < angle(held_normal, normal) for k in proposals)
    assert all(k.position_error < 1e-8 for k in proposals)
    assert all(planner._candidate_direct_interpolation_ok(k, end) for k in proposals)


def test_checked_field_adjustment_is_reused_only_within_its_original_normal_cone(monkeypatch):
    from sn_slicer.planner import Planner
    import sn_slicer.normal_clearance as clearance

    kin = Kinematics(_recorded_machine())
    q = kin.home.copy()
    q[3] = 12.
    pose = kin.forward(q)
    held_normal = pose.frames[kin.machine.bed][:3, :3].T @ pose.up
    normal = np.array([0., 0., 1.])
    tangent = np.array([1., 0., 0.])
    start = np.array([0., 0., 1.])
    end = start + [.2, 0., 0.]
    settings = Settings()
    held = kin.generic_ik.affine_continuation(start, held_normal, tangent, q, settings)
    assert held is not None
    planner = Planner.__new__(Planner)
    planner.kinematics, planner.machine = kin, kin.machine
    planner.settings, planner.audit = settings, Audit()
    planner.q, planner.current_point, planner._curve = held.pose.q, start, None
    planner._target_start_normal, planner._field_active = normal, True
    planner._contour_fallback, planner._supported_path = False, object()
    planner._field_adjustment = (held.pose.q.copy(), normal, 12.)
    planner._path_beads = [object()]
    planner.plan = SimpleNamespace(instructions=[SimpleNamespace(mode='quality_fallback')])
    planner.world = SimpleNamespace()
    monkeypatch.setattr(clearance, 'bed_arm_normal_obstruction', lambda *args: False)

    class BroadSearch(Exception):
        pass

    def numerical(*args, broad=False, expand=True):
        if broad:
            raise BroadSearch
        assert not expand
        return []

    planner._candidates = numerical
    monkeypatch.setattr(kin, 'affine_seed_candidates', lambda *args: iter(()))
    planner._candidate_direct_interpolation_ok = lambda candidate, target: planner._affine_deposition(candidate.pose.q)
    drifted = unit(normal + [0., -.001, 0.])
    accepted, mode = next(planner._deposition_candidate_groups(end, drifted, tangent, True))
    assert mode == 'quality_fallback'
    assert accepted[0].orientation_error > 12.
    with pytest.raises(BroadSearch):
        next(planner._deposition_candidate_groups(end, unit(normal + [0., -.1, 0.]), tangent, True))


def test_curved_contour_keeps_stationary_fallback_when_rotary_solve_fails(monkeypatch):
    kin = Kinematics(_recorded_machine())
    q, point, normal, tangent = _curved_target(kin)
    monkeypatch.setattr(kin.generic_ik, 'rotary_orientation_continuation',
                        lambda *a, **k: None)
    chosen = kin.solve(point, normal, tangent, q, Settings(), Audit(), rotary=True)
    assert chosen
    assert np.array_equal(chosen[0].pose.q[kin.rotary], q[kin.rotary])


def test_actual_joint_motion_breaks_equal_quality_ties():
    candidate = SimpleNamespace(score=(0., 0., 0., 0.5, 1),
                                orientation_error=0.)
    moving = deposition_mode_rank(candidate, 'rotary', True, True,
                                  executed_rotary=True)
    fixed = deposition_mode_rank(candidate, 'rotary', True, True,
                                 executed_rotary=False)
    assert moving < fixed
    assert deposition_mode_rank(candidate, 'conventional', False, True,
                                executed_rotary=False) == deposition_mode_rank(
                                    candidate, 'conventional', False, True,
                                    executed_rotary=True)


def test_terminal_prism_cut_preserves_support_side_independent_of_direction():
    # The shape proof is in homogeneous_regions; this predicate uses only its
    # certificate and the attachment coordinates in whichever chart is chosen.
    region = SimpleNamespace(bottom=7., top=13.)
    assert terminal_prism_cut([region], (-2., 13.),
                              np.array([[0, 0, -1.], [0.1, 0.1, 0.]]),
                              0.4, 1e-6) is not None
    assert terminal_prism_cut([region], (-2., 13.),
                              np.array([[0, 0, 9.]]), 0.4, 1e-6) is None


def test_curved_wall_candidate_precedes_stationary_fast_candidate(monkeypatch):
    # Exercise the actual generator's ordering; no collision/route acceptance
    # is claimed by this unit test. That remains the slicer's physical check.
    from sn_slicer.planner import Planner
    import sn_slicer.normal_clearance as clearance
    monkeypatch.setattr(clearance, 'bed_arm_normal_obstruction',
                        lambda *a, **k: False)
    kin = Kinematics(_recorded_machine())
    q, point, normal, tangent = _curved_target(kin)
    rotary = kin.generic_ik.rotary_orientation_continuation(
        point, normal, tangent, q, Settings(), rotary=True)
    assert rotary is not None
    planner = Planner.__new__(Planner)
    planner.kinematics = kin
    planner.machine = kin.machine
    planner.q = q
    planner.settings = Settings()
    planner.current_point = point - [0.1, 0., 0.02]
    planner._curve = None
    planner._field_active = False
    planner._contour_fallback = False
    planner._target_start_normal = normal
    planner._supported_path = object()
    planner._candidate_direct_interpolation_ok = lambda candidate, target: True
    planner._candidates = lambda *a, **k: [rotary]
    planner.world = SimpleNamespace()
    result = next(planner._deposition_candidate_groups(point, normal, tangent,
                                                       rotary=True))
    assert result[1] == 'rotary'
    assert np.any(np.abs(result[0][0].pose.q[kin.rotary] - q[kin.rotary]) > 1e-7)


def test_axis_independent_terminal_partition_keeps_original_branch_frame(monkeypatch):
    from sn_slicer.chunks import Chunk
    import sn_slicer.core_staging as staging
    import sn_slicer.preparation as prep
    import sn_slicer.homogeneity as homogeneity

    settings = Settings(layer_height=.1, max_chunk_depth=3,
                        minimum_chunk_volume=.01)
    root = trimesh.creation.box([4, 4, 1.])
    root.apply_translation([0, 0, .5])
    branch = trimesh.creation.box([2, 2, 12.])
    branch.apply_translation([0, 0, 6.])
    anchor = branch.vertices[np.isclose(branch.vertices[:, 0], -1.)]
    frame = np.eye(4)
    frame[0, 3] = 3.
    nodes = [Chunk('root', root, np.eye(4)),
             Chunk('branch', branch, frame, 'root', anchor, 1)]
    monkeypatch.setattr(staging, '_unsupported', lambda *a, **k: False)
    monkeypatch.setattr(prep, 'classify_chunk', lambda node, cfg:
                        {'field': node.id == 'branch'})

    def shape_proof(oriented, cfg, audit):
        # Signed direction +X maps the long original Z to the local Y and
        # the original short X to local Z. Only this chart is certified.
        if np.allclose(oriented.extents, [2., 12., 2.], atol=1e-8):
            return [SimpleNamespace(bottom=0., top=1.)]
        return []
    monkeypatch.setattr(homogeneity, 'homogeneous_regions', shape_proof)
    monkeypatch.setattr('sn_slicer.proximity.surface_contacts',
                        lambda *a, **k: np.ones(len(a[1]), dtype=bool))

    def exact_box_split(inputs, operation):
        solid, slab = inputs
        bounds = solid.bounds.copy()
        cut = slab.bounds[1, 2]
        if operation == 'intersection':
            bounds[1, 2] = cut
        else:
            bounds[0, 2] = cut
        mesh = trimesh.creation.box(bounds[1] - bounds[0])
        mesh.apply_translation(bounds.mean(axis=0))
        return mesh
    monkeypatch.setattr(staging, 'boolean', exact_box_split)
    output = staging.stage_supported_cores(nodes, settings, Audit())
    assert len(output) == 3
    assert output[1].parent == output[0].id
    assert output[2].parent == output[1].id
    assert not output[1].internal_top and output[2].internal_bottom
    assert np.allclose(output[1].to_part, frame)  # branch unchanged
    assert np.allclose(output[2].to_part[:3, 2], frame[:3, 0])
    assert abs(sum(c.mesh.volume for c in output) -
               sum(c.mesh.volume for c in nodes)) <= 1e-6


def test_curved_constant_section_is_not_conventional_terminal_prism():
    # Both solids are perfectly constant-section. Curvature, not section
    # homogeneity or a hard-coded primitive identifier, distinguishes the
    # mechanically rotary wall from a faceted rectilinear terminal shape.
    from sn_slicer.core_staging import _section_has_rotary_curvature
    from sn_slicer.geometry import section
    cfg = Settings()
    rod = trimesh.creation.cylinder(radius=2., height=8., sections=48)
    block = trimesh.creation.box(extents=[4., 4., 8.])
    assert _section_has_rotary_curvature(section(rod, 0.), cfg)
    assert not _section_has_rotary_curvature(section(block, 0.), cfg)
