"""Stress 03 chunk 002, retained shell from layout 3, replay 20261220T002742-34912e75."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
from rtree import index

from sn_slicer.attachment_partition import _attachment_faces


def test_parent_with_empty_native_tree_retains_shared_faces():
    with np.load(Path(__file__).parent / 'fixtures/stress03_attachment_index_v265.npz') as data:
        parent = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
        triangles = data['triangles']
    assert len(parent.faces) == 396 and len(triangles) == 141
    piece = trimesh.Trimesh(triangles.reshape(-1, 3), np.arange(triangles.size // 3).reshape(-1, 3),
                            process=False)
    audit = SimpleNamespace(checkpoint=lambda: None)
    expected = _attachment_faces(piece, parent, 1e-6, audit)
    np.testing.assert_array_equal(expected, np.arange(141))
    # Reproduce the empty native cache observed after serialization without
    # depending on any specific libspatialindex pickling implementation.
    parent._cache['triangles_tree'] = index.Index(properties=index.Property(dimension=3))
    assert len(parent.triangles_tree) == 0
    np.testing.assert_array_equal(_attachment_faces(piece, parent, 1e-6, audit), expected)
    assert len(parent.triangles_tree) == 0
