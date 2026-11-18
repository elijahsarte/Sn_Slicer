"""Topology-neutral checks for concurrent preview and multi-record evidence."""
from types import SimpleNamespace

import numpy as np

from sn_slicer.json_geometry import geometry_from_many
from sn_slicer.parallel_preview import ParallelPreview, _points, preview_polylines
from sn_slicer.quality import deposition_mode_rank


class _FakePlotter:
    def __init__(self):
        self.removed = []

    def remove_actor(self, name, render=False):
        self.removed.append(name)


def test_both_parallel_workers_remain_visible_in_status():
    plotter = _FakePlotter()
    preview = ParallelPreview(plotter)
    preview.ingest({'slot': 0, 'chunk': 'chunk-001', 'action': 'start',
                    'outline_points': [[0.,0.,0.], [0.,1.,0.]]})
    preview.ingest({'slot': 1, 'chunk': 'chunk-002', 'action': 'start',
                    'outline_points': [[1.,0.,0.], [1.,1.,0.]]})
    preview.ingest({'slot': 0, 'chunk': 'chunk-001', 'action': 'progress',
                    'paths': 1, 'layer': 0, 'preview_path': [[0.,0.,0.], [0.,1.,0.]]})
    preview.ingest({'slot': 1, 'chunk': 'chunk-002', 'action': 'stage', 'stage': 'rotation_field'})
    assert set(preview.tracks) == {0, 1}
    assert len(preview.tracks[0]['preview_paths']) == 1
    assert preview.tracks[1]['status'] == 'rotation field'
    preview.ingest({'slot': 0, 'chunk': 'chunk-001', 'action': 'done'})
    assert preview.tracks[1]['state'] == 'preparing'
    assert preview.tracks[0]['state'] == 'ready'


def test_preview_paths_never_connect_two_distinct_prepared_contours():
    vertices, lines = preview_polylines([[[0., 0., 0.], [1., 0., 0.]],
                                         [[5., 0., 0.], [6., 0., 0.]]])
    assert vertices.shape == (4, 3)
    assert lines.tolist() == [2, 0, 1, 2, 2, 3]
    assert not len(_points([[1., 2., float('nan')]], 64))


def test_multi_json_keeps_events_independent_and_never_mixes_frames():
    records = [
        {'sequence': 5, 'stage': 'instruction', 'math': {'target': [10, 0, 1], 'q': [1, 2, 3]}},
        {'sequence': 6, 'stage': 'failure', 'data': {'point': [2, 1, 1], 'normal': [0, 0, 1]}},
    ]
    geo = geometry_from_many(records)
    assert len(geo.points['world']) == 1
    assert len(geo.points['part']) == 1
    assert len(geo.vectors['part']) == 1
    assert not geo.vectors['world']
    assert '#5' in geo.points['world'][0]['caption']
    assert '#6' in geo.points['part'][0]['caption']
    assert geo.points['part'][0]['record_id'] != geo.points['world'][0]['record_id']
    assert any(item['key'] == 'q' for item in geo.calculations)


def test_rotary_preferences_apply_only_after_better_geometry_and_feasibility():
    def c(distance, time):
        return SimpleNamespace(score=(0., 0., distance, time, 1),
                               orientation_error=0., orientation_preference=0.)
    slow_rotary = c(0., 3.)
    quick_free = c(0., 1.)
    assert deposition_mode_rank(slow_rotary, 'rotary', True, True) < deposition_mode_rank(quick_free, 'planar_fallback', True, True)
    accurate_free = c(0., 100.)
    less_accurate_rotary = c(.01, 1.)
    assert deposition_mode_rank(accurate_free, 'planar_fallback', True, True) < deposition_mode_rank(less_accurate_rotary, 'rotary', True, True)
    assert deposition_mode_rank(accurate_free, 'planar_fallback', True, True) < deposition_mode_rank(slow_rotary, 'rotary', True, False)
