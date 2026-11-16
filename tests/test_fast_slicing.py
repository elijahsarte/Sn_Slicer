from collections import defaultdict

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
import trimesh

from sn_slicer.config import Settings
from sn_slicer.conventional import _section_height, _section_levels, conventional_paths
from sn_slicer.geometry import mesh_from_polygon


class LayerAudit:
    def __init__(self):
        self.reused = []

    def checkpoint(self):
        pass

    def emit(self, stage, message, **details):
        if stage == "layer_reuse":
            self.reused.append(details["data"])


def test_prismatic_hole_reuses_paths_with_matching_skin_and_parity(monkeypatch):
    poly = Polygon([(0, 0), (12, 0), (12, 10), (0, 10)],
                   holes=[[(3, 3), (7, 3), (7, 7), (3, 7)]])
    mesh = mesh_from_polygon(poly, 0, 6.1)
    # Exercise cache hits with identical ordered sections, including the hole.
    monkeypatch.setattr("sn_slicer.conventional.section", lambda mesh, height: poly)
    settings = Settings(layer_height=.5, solid_layers=1, adaptive_gap_fill=False)
    audit = LayerAudit()
    fast = list(conventional_paths(mesh, settings, audit, centered_sections=True))
    slow = list(conventional_paths(mesh, settings.model_copy(update={"fast_slicing": False}),
                                   LayerAudit(), centered_sections=True))
    assert len(audit.reused) >= 6
    assert all((entry["layer"]-entry["source_layer"]) % 2 == 0 for entry in audit.reused)

    def groups(paths):
        result = defaultdict(list)
        for path in paths:
            assert np.all(path.points[:, 2] == path.height)
            result[path.layer, path.role, path.thickness].append(LineString(path.points[:, :2]))
        return result

    fast_groups, slow_groups = groups(fast), groups(slow)
    assert fast_groups.keys() == slow_groups.keys()
    for key, lines in fast_groups.items():
        assert unary_union(lines).hausdorff_distance(unary_union(slow_groups[key])) < 1e-10


def test_shortcut_preserves_exact_sample_order_on_triangulated_prism():
    mesh = trimesh.creation.cylinder(radius=5, height=3, sections=20)
    settings = Settings(layer_height=.5)
    fast = list(conventional_paths(mesh, settings, LayerAudit(), centered_sections=True))
    slow = list(conventional_paths(mesh, settings.model_copy(update={"fast_slicing": False}),
                                   LayerAudit(), centered_sections=True))
    for actual, expected in zip(fast, slow, strict=True):
        np.testing.assert_array_equal(actual.points, expected.points)
        np.testing.assert_array_equal(actual.widths, expected.widths)
        assert (actual.role, actual.layer, actual.thickness) == (expected.role, expected.layer, expected.thickness)


def test_slab_certificate_rejects_small_taper_and_leaves_vertex_planes_alone():
    mesh = trimesh.creation.box((8, 8, 6))
    certificate = _section_levels(mesh)
    assert certificate is not None
    assert _section_height(1., certificate) == 0.
    assert _section_height(3., certificate) == 3.
    vertices = mesh.vertices.copy()
    vertices[vertices[:, 2] > 0, 0] *= 1.00000001
    mesh.vertices = vertices
    assert _section_levels(mesh) is None
    audit = LayerAudit()
    list(conventional_paths(mesh, Settings(layer_height=.5), audit, centered_sections=True))
    assert not audit.reused


def test_step_skin_blocks_reuse_across_different_neighbor_sections():
    lower = trimesh.creation.box((12, 12, 6))
    upper = trimesh.creation.box((6, 6, 6))
    upper.apply_translation((0, 0, 5.5))
    mesh = trimesh.boolean.union([lower, upper], engine="manifold")
    assert _section_levels(mesh) is not None
    audit = LayerAudit()
    paths = list(conventional_paths(
        mesh, Settings(layer_height=.5, solid_layers=1, adaptive_gap_fill=False),
        audit, centered_sections=True,
    ))
    solid_layers = {path.layer for path in paths if path.role == "solid"}
    assert {0, 11, 22} <= solid_layers
    assert 11 not in {event["layer"] for event in audit.reused}
