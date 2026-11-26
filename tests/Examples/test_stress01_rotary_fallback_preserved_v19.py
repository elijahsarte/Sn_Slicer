"""Regression derived from Stress 01's November 22 archived machine/run.

This test intentionally DOES NOT demand rotary-only printing.  Conventional
fallback is a first-class safety/feasibility option when rotary poses fail.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sn_slicer.circle_path import fit_circle, best_joint_circle
from sn_slicer.config import Machine, Settings
from sn_slicer.contours import classify_contour, local_intent
from sn_slicer.kinematics import Kinematics

FIXTURES=Path(__file__).resolve().parents[1]/'fixtures'


class QuietAudit:
    def checkpoint(self): pass


class Unobstructed:
    def check_pose(self,*args):
        return SimpleNamespace(clear=True)


class WindingProbe:
    """Uses genuine eight-axis FK, but substitutes an empty air-route scene."""
    def __init__(self):
        machine=Machine.model_validate(json.loads((FIXTURES/'stress01_eight_axis_machine.json').read_text()))
        self.kinematics=Kinematics(machine)
        self.settings=Settings()
        self.audit=QuietAudit()
        self.world=Unobstructed()
        self.q=np.array([-5.323324829362716,0.,4.4,0.,0.,84.31035648558692,0.,0.])
        self.current_point=np.array([5.7734,0.,4.4])

    def _travel_routes(self,*args):
        return []


def contour():
    return np.load(FIXTURES/'stress01_small_column_layer11_contour.npy')


def fitted():
    points=contour()
    settings=Settings()
    classification=classify_contour(points,local_intent(points.mean(axis=0),settings),
                                    settings.chord_tolerance,settings.smoothing,settings.smoothing_length)
    assert classification.curved
    assert np.all(classification.segment_rotary)
    return fit_circle(points,min(settings.chord_tolerance*.6,settings.line_width*.1),
                      max_chord_error=settings.chord_tolerance*.2)


def test_real_column_remains_certified_and_small_arc():
    anchors,arc=fitted()
    assert len(contour())==247
    assert len(anchors)==61
    assert arc['radius']==pytest.approx(5.773441129161227,abs=1e-6)
    assert arc['fit_error_mm']<.002


def test_reversible_circle_reduces_c_axis_entry_on_recorded_machine():
    anchors,arc=fitted();probe=WindingProbe()
    original,original_arc,old=best_joint_circle(probe,anchors,arc,np.eye(4),search_seams=False)
    rotated,new_arc,new=best_joint_circle(probe,anchors,arc,np.eye(4))
    assert old is not None and new is not None
    assert new.axis==5 and abs(new.turn)==360.
    assert new_arc['direction']==-arc['direction']
    assert new_arc['reverse_winding_for_entry']
    old_distance=abs(old.start[5]-probe.q[5]);new_distance=abs(new.start[5]-probe.q[5])
    assert old_distance>380.
    assert new_distance<60.
    assert new_distance<old_distance
    np.testing.assert_allclose(rotated[0],rotated[-1],atol=1e-10)
    assert len(rotated)==len(anchors)


def test_reversed_full_winding_is_real_exact_machine_motion():
    anchors,arc=fitted();probe=WindingProbe()
    rotated,new_arc,orbit=best_joint_circle(probe,anchors,arc,np.eye(4))
    q=np.tile(orbit.start,(401,1));q[:,orbit.axis]+=np.linspace(0,orbit.turn,401)
    rendered,_=probe.kinematics.part_poses(q)
    center=np.asarray(arc['center'])
    radii=np.linalg.norm(rendered[:,:2]-center[:2],axis=1)
    assert np.max(abs(radii-arc['radius']))<1e-5
    assert np.max(abs(rendered[:,2]-center[2]))<1e-5
    assert np.all(q>=probe.kinematics.minimum-1e-6)
    assert np.all(q<=probe.kinematics.maximum+1e-6)


def test_no_verified_entry_keeps_circle_and_does_not_disable_fallback():
    anchors,arc=fitted();probe=WindingProbe()
    class Blocked:
        def check_pose(self,*args):
            return SimpleNamespace(clear=False)
    probe.world=Blocked()
    kept,metadata,orbit=best_joint_circle(probe,anchors,arc,np.eye(4))
    assert orbit is None
    np.testing.assert_array_equal(kept,anchors)
    assert metadata is arc


def test_change_does_not_restrict_existing_fallback_controls():
    # This module's implementation is intentionally built on the *pre-v18*
    # planner, not v18 with cosmetic changes to a rotary-only flag.
    planner=Path(__file__).resolve().parents[2]/'sn_slicer'/'planner.py'
    source=planner.read_text()
    assert 'if rotary and self.settings.allow_planar_fallback:' in source
    assert "for c in self._candidates(point,normal,tangent,False,broad=True)" in source
    assert 'rotary = rotary and not self._contour_fallback' in source
    assert 'def _fallback(self, reason):' in source
    assert 'ROTARY_CIRCLE_ROUTE_UNAVAILABLE' not in source
    assert '_certified_rotary_circle' not in source
    assert 'rotary_only' not in source


def test_geometry_compaction_is_not_gated_on_winding_success():
    planner=(Path(__file__).resolve().parents[2]/'sn_slicer'/'planner.py').read_text()
    assert 'if orbit is None and not (self.kinematics.analytic_cartesian or self.kinematics.wrist_sequence):\n                    fitted = None' not in planner
    assert 'compact_path=replace(path,points=anchors,arc=arc)' in planner
    assert 'allow_planar_fallback option remain intact' in planner
