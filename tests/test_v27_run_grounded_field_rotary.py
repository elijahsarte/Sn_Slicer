"""Run-grounded general geometry and actuator preference regressions.

The production changes do not depend on recorded coordinates, named models,
fixed test shapes, or on the number/order of machine axes.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sn_slicer.config import Machine, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.local_motion import rotary_heading_reentry
from sn_slicer.math3d import transform_points, unit
from sn_slicer.planner import Planner


class Audit:
    def checkpoint(self): pass
    def emit(self, *args, **kwargs): pass


def configured_machine():
    source = Path(__file__).parent / 'fixtures' / 'recorded_eight_axis_machine_v23.json'
    return Machine.model_validate(json.loads(source.read_text()))


def setup_field(normal_deviation):
    kin = Kinematics(configured_machine())
    q = kin.home.copy()
    q[:3] = [0., 0., 14.]
    pose = kin.forward(q)
    point = transform_points(np.linalg.inv(pose.frames[kin.machine.bed]), pose.tip)
    end = point + np.array([.2, 0., 0.])
    normal = unit([0., normal_deviation, 1.])
    tangent = np.array([1., 0., 0.])
    planner = Planner.__new__(Planner)
    planner.kinematics, planner.machine = kin, kin.machine
    planner.settings, planner.audit = Settings(), Audit()
    planner.q, planner.current_point = q, point
    planner._curve = None
    planner._field_active = True
    planner._source_heading_required = False
    planner._contour_fallback = False
    planner._target_start_normal = np.array([0., 0., 1.])
    planner._supported_path = object()
    planner._candidate_direct_interpolation_ok = lambda candidate, _: True
    return planner, end, normal, tangent


def test_varying_field_normal_can_rotate_without_forcing_straight_stroke_heading():
    p, end, normal, tangent = setup_field(.015)
    held = p.kinematics.generic_ik.affine_continuation(
        end, normal, tangent, p.q, p.settings, rotary=False)
    assert held is not None
    assert np.array_equal(held.pose.q[p.kinematics.rotary], p.q[p.kinematics.rotary])
    (options, mode) = next(p._deposition_candidate_groups(end,normal,tangent,rotary=False))
    chosen = options[0]
    assert mode == 'rotary'
    assert chosen.orientation_error < held.orientation_error
    assert np.any(np.abs(chosen.pose.q[p.kinematics.rotary]-p.q[p.kinematics.rotary])>1e-7)
    assert chosen.tangent_error == 0.  # No imposed raster yaw on a normal-field stroke.


def test_curved_wall_heading_not_silently_relabelled_normal_only_rotary():
    p, end, normal, tangent = setup_field(.015)
    p._source_heading_required = True
    p._candidates = lambda *args, **kwargs: []
    # A source wall with mandatory tangent following cannot take the
    # normal-only early path even while a contour fallback is active.
    assert next(p._deposition_candidate_groups(end,normal,tangent,rotary=False))[1] != 'rotary'


def test_fallback_reentry_uses_actually_executed_heading_and_machine_tolerance():
    settings = Settings(orientation_tolerance=3., segment_length=2.)
    anchor = np.zeros(3)
    current = np.array([2.1, 0., 0.])
    actual = np.array([1., 0., 0.])
    small = unit([1., .01, 0.])
    rotated = unit([1., .08, 0.])
    assert not rotary_heading_reentry(actual, small, current, anchor, settings)
    assert rotary_heading_reentry(actual, rotated, current, anchor, settings)
    assert not rotary_heading_reentry(actual, rotated, np.array([1.,0.,0.]), anchor, settings)
    assert not rotary_heading_reentry(rotated,rotated,current,anchor,settings)
    # The same physical orientation mismatch should respect the machine's
    # configured tolerance instead of any fixed contour turn threshold.
    loose = Settings(orientation_tolerance=6., segment_length=2.)
    assert not rotary_heading_reentry(actual,rotated,current,anchor,loose)


def test_heading_projection_does_not_modify_the_source_normal_array():
    settings = Settings(orientation_tolerance=3., segment_length=.1)
    normal = unit([0., .4, 1.])
    before = normal.copy()
    # The deposition tangent can include an along-normal component from a
    # deformed chart; the comparison must project without modifying geometry.
    tangent = unit([1., .2, .3])
    actual = unit(tangent-normal*np.dot(normal,tangent))
    assert not rotary_heading_reentry(actual,tangent,np.ones(3),np.zeros(3),settings,normal)
    np.testing.assert_array_equal(normal,before)
