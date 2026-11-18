"""Regressions for near-coincident labels and non-interpolable IK endpoints."""
from types import SimpleNamespace
from pathlib import Path
import ast

import numpy as np

from sn_slicer.json_geometry import merge_scene_labels


def test_labels_merge_at_nearly_same_tool_tip():
    groups = merge_scene_labels([
        ('Target tool tip', [1., 2., 3.]),
        ('Calculated tool tip', [1.+1e-7, 2., 3.]),
        ('Surface normal', [1., 2., 6.]),
    ], tolerance=.02)
    assert len(groups) == 2
    assert groups[0]['names'] == ['Target tool tip', 'Calculated tool tip']
    assert 'Target tool tip' in groups[0]['label']
    assert 'Calculated tool tip' in groups[0]['label']


def test_labels_do_not_merge_separate_tool_tips():
    groups = merge_scene_labels([('Target tool tip',[0,0,0]),
                                 ('Calculated tool tip',[.5,0,0])], tolerance=.02)
    assert len(groups) == 2


def test_direct_joint_interpolation_beats_exact_but_discontinuous_endpoint():
    # Read the actual source method without importing the full planner's
    # optional manifold3d dependency (unavailable on some CI machines).
    tree = ast.parse((Path(__file__).parents[1] / 'sn_slicer' / 'planner.py').read_text())
    klass = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Planner')
    method = next(n for n in klass.body if isinstance(n,ast.FunctionDef)
                  and n.name=='_candidate_direct_interpolation_ok')
    executable = ast.Module(body=[method], type_ignores=[])
    executable = ast.fix_missing_locations(executable)
    namespace = {'np':np,'PATH_POSITION_EPSILON':1e-8,
                 'transform_points': lambda matrix, point: (matrix @ np.r_[point,1])[:3]}
    exec(compile(executable,'planner.py','exec'), namespace)
    candidate_ok = namespace['_candidate_direct_interpolation_ok']
    planner = SimpleNamespace()
    planner.q = np.array([0., 0., 0.])
    planner.current_point = np.array([0., 0., 0.])
    planner._curve = None
    planner.machine = SimpleNamespace(bed='bed')
    planner.settings = SimpleNamespace(chord_tolerance=.04, position_tolerance=.08)
    planner._actual_point = lambda: np.zeros(3)

    class StubKinematics:
        def part_poses(self, joints):
            return np.asarray(joints), np.zeros((len(joints),3))
    planner.kinematics = StubKinematics()
    frame = {'bed':np.eye(4)}
    target = np.array([1.,0,0])
    # The first candidate's endpoint is exact, but its joints execute a
    # broad detour. A pure endpoint-pose comparison would miss the detour.
    bad = SimpleNamespace(pose=SimpleNamespace(q=np.array([0.,1.,0.]),
                                               frames=frame,tip=target))
    good = SimpleNamespace(pose=SimpleNamespace(q=np.array([1.,0.,0.]),
                                                frames=frame,tip=target))
    assert not candidate_ok(planner,bad,target)
    assert candidate_ok(planner,good,target)
