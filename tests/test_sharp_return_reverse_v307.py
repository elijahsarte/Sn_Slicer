"""Deferred whole-wall proof ordering for obstructed closed walls."""
from types import SimpleNamespace
import numpy as np
from sn_slicer import sharp_return_wall as wall
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath


def closed_case():
    points = np.array([[0., 0., 0.], [.3, 0., 0.], [.4, .2, 0.], [.3, .5, 0.],
                       [.1, .6, 0.], [-.1, .5, 0.], [-.4, .4, 0.], [-.3, .1, 0.],
                       [0., 0., 0.]])
    normals = np.tile([0., 0., 1.], (len(points), 1))
    scales = np.linspace(1., 1.2, len(points))
    thickness = np.linspace(1., .6, len(points))
    source = points + np.array([0., 0., 2.])
    path = PathSegment(points, 4, 'wall', 2., thickness=.3)
    mapped = MappedPath(points.copy(), normals, scales, source, thickness)
    return path, mapped


def test_deferred_proof_prefers_reversed_order_when_it_has_fewer_enclosures(monkeypatch):
    path, mapped = closed_case()
    monkeypatch.setattr(wall, 'nominal_local_enclosure_count',
                        lambda p, m, settings: 3 if p.points[1, 0] > 0 else 1)
    options = wall.deferred_complete_wall(path, mapped, SimpleNamespace(), source=7)
    assert [(row[0], row[1], row[4]) for row in options] == [(7, True, True), (7, False, True)]
    reversed_path, reversed_mapped = options[0][2], options[0][3]
    assert np.array_equal(reversed_path.points, path.points[::-1])
    assert np.array_equal(reversed_mapped.points, mapped.points[::-1])
    assert np.array_equal(reversed_mapped.normals, mapped.normals[::-1])
    assert np.array_equal(reversed_mapped.source_points, mapped.source_points[::-1])
    assert np.array_equal(reversed_mapped.volume_scales, mapped.volume_scales[::-1])
    assert np.array_equal(reversed_mapped.thickness_scales, mapped.thickness_scales[::-1])
    assert options[1][2] is path and options[1][3] is mapped


def test_deferred_proof_keeps_original_order_for_equal_or_larger_reverse_count(monkeypatch):
    path, mapped = closed_case()
    monkeypatch.setattr(wall, 'nominal_local_enclosure_count',
                        lambda p, m, settings: 1)
    options = wall.deferred_complete_wall(path, mapped, SimpleNamespace(), source=0)
    assert [(row[0], row[1], row[4]) for row in options] == [(0, False, True)]
    assert options[0][2] is path and options[0][3] is mapped


def test_reversal_rejects_degenerate_markers():
    path, mapped = closed_case()
    mapped.source_points[3] = mapped.source_points[2]
    assert wall._reversed_profiled(path, mapped) is None
