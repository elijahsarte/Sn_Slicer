"""Stress 03 .282 isolated domain replay v333, nested 05/05, frame 5.

A restored parent with no index entries raised IndexError on the first
contact batch. Simulate the bad cache explicitly without loading a pickle.
"""
from pathlib import Path

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, advisory_geometry
from sn_slicer.config import Settings
from sn_slicer.field import RotationField
from sn_slicer.field_charts import RigidChartField


def test_empty_parent_index_rebuilt_privately_before_section_contact(tmp_path):
    pytest.importorskip('pyvista')
    index = pytest.importorskip('rtree.index')
    key = (1, 2, 0)
    with np.load(Path(__file__).parent / 'fixtures/stress03_phase_v282.npz') as z:
        settings = Settings.model_validate_json(str(z['settings']))
        source = trimesh.Trimesh(z['source_v'], z['source_f'], process=False)
        parent = trimesh.Trimesh(z['parent_v'], z['parent_f'], process=False)
        cache = {key: (source, z['points'], z['cells'], z['near'])}
        support, matrix = z['support'], z['matrix']
    broken = index.Index(properties=index.Property(dimension=3))
    parent._cache['triangles_tree'] = broken
    assert len(parent.triangles_tree) == 0 < len(parent.faces)
    field = RotationField.__new__(RotationField)
    field._contact_mode = 'preserve'
    field._defer_large_repairs = True
    field._has_deferred_repairs = False
    audit = Audit(settings, tmp_path)
    try:
        with advisory_geometry():
            field._initialize(source, settings, audit, support, parent, False, None,
                              key, [0.], cache, matrix)
            # .283 v339 run 20261220T061123-dd460002, wall 257, layer 51.
            # The prior scale failed section overlap at this same height.
            with np.load(Path(__file__).parent / 'fixtures/stress03_wall_v283.npz') as wall:
                np.testing.assert_allclose(wall['source'][:, 2], 19.049999986947352, rtol=0, atol=1e-10)
                mapped = RigidChartField(field, matrix).map_path(
                    wall['source'], settings, audit, thickness=float(wall['thickness']))
                assert len(mapped.points) == 382
                for array, name in ((mapped.points, 'points'), (mapped.normals, 'normals'),
                                    (mapped.source_points, 'mapped_source'),
                                    (mapped.volume_scales, 'scales'),
                                    (mapped.thickness_scales, 'thickness_scales')):
                    np.testing.assert_allclose(array, wall[name], rtol=1e-7, atol=1e-8)
                assert np.all(mapped.volume_scales > 0) and np.all(mapped.thickness_scales > 0)
    finally:
        audit.close()
    assert parent.triangles_tree is broken and len(broken) == 0
    assert len(field.cells) == 5115 and np.isfinite(field.warped).all()
    assert np.all(np.einsum('ij,ikj->ik', field.normals, field.vertex_normals[field.cells]) > 1e-6)
