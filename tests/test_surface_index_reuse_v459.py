"""Shared nearest-surface index reuse across parent witness candidates (.459)."""
import numpy as np
import trimesh
from shapely.geometry import box

from sn_slicer.config import Settings
from sn_slicer.field_substrate import parent_witness
from sn_slicer.proximity import SurfaceIndex


class QuietAudit:
    def checkpoint(self):
        pass


class CountingIndex:
    def __init__(self, index):
        self.index = index
        self.calls = 0

    def closest_point(self, points, *, filter_sphere=False):
        self.calls += 1
        return self.index.closest_point(points, filter_sphere=filter_sphere)


def _fixture():
    original = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [0., 0., 2.]])
    chart = original * [1., 1., .5]
    cells = np.array([[0, 1, 2, 3]])
    jacobians = np.diag([1., 1., 2.])[None]
    normals = np.tile([0., 0., 1.], (4, 1))
    parent = trimesh.creation.box(extents=[4., 4., .2])
    parent.apply_translation([0., 0., -.1])
    settings = Settings(layer_height=.4)
    return original, chart, cells, jacobians, normals, parent, settings


def test_parent_witness_reuses_supplied_surface_index_and_matches_default():
    original, chart, cells, jacobians, normals, parent, settings = _fixture()
    area = box(.1, .1, .3, .3)
    counting = CountingIndex(SurfaceIndex(parent))
    shared = parent_witness(chart, original, cells, jacobians, normals,
                            parent, settings, QuietAudit(), surface_index=counting)
    default = parent_witness(chart, original, cells, jacobians, normals,
                             parent, settings, QuietAudit())
    assert shared(.4, .4, area) == default(.4, .4, area) is True
    assert counting.calls > 0
    parent.apply_translation([0., 0., -1.])
    fresh = SurfaceIndex(parent)
    counting_float = CountingIndex(fresh)
    shared_float = parent_witness(chart, original, cells, jacobians, normals,
                                  parent, settings, QuietAudit(), surface_index=counting_float)
    default_float = parent_witness(chart, original, cells, jacobians, normals,
                                   parent, settings, QuietAudit())
    assert shared_float(.4, .4, area) == default_float(.4, .4, area) is False
