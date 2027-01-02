"""Regression tests for revision 2027-01-01.434 homogeneous_regions fast path."""
from types import SimpleNamespace
import numpy as np
import trimesh

from sn_slicer.config import Settings
from sn_slicer.homogeneity import homogeneous_regions


def _audit():
    return SimpleNamespace(checkpoint=lambda: None, emit=lambda *a, **k: None)


def test_homogeneous_regions_detects_extruded_box_and_cylinder():
    settings = Settings(layer_height=0.3, line_width=0.45, chord_tolerance=0.035, smoothing=True)
    box = trimesh.creation.box(extents=(10.0, 10.0, 12.0))
    regions = homogeneous_regions(box, settings, _audit())
    assert len(regions) == 1
    assert np.isclose(regions[0].bottom, -6.0)
    assert np.isclose(regions[0].top, 6.0)
    assert regions[0].first_layer <= regions[0].last_layer

    cyl = trimesh.creation.cylinder(radius=5.0, height=12.0, sections=32)
    regions_c = homogeneous_regions(cyl, settings, _audit())
    assert len(regions_c) == 1
    assert np.isclose(regions_c[0].top - regions_c[0].bottom, 12.0)


def test_homogeneous_regions_skips_short_eligible_groups_before_section(monkeypatch):
    import sn_slicer.homogeneity as hom

    called = []
    real_section = hom.section

    def spy(mesh, z):
        called.append(z)
        return real_section(mesh, z)

    monkeypatch.setattr(hom, "section", spy)
    settings = Settings(layer_height=0.3, line_width=0.45, chord_tolerance=0.035, smoothing=True)
    # Height 0.9 < 4 * 0.3 = 1.2: entire eligible run must be skipped without calling section().
    short_box = trimesh.creation.box(extents=(10.0, 10.0, 0.9))
    assert homogeneous_regions(short_box, settings, _audit()) == []
    assert called == []


def test_homogeneous_regions_rejects_tapered_frustum():
    settings = Settings(layer_height=0.3, line_width=0.45, chord_tolerance=0.035, smoothing=True)
    cone = trimesh.creation.cone(radius=5.0, height=10.0, sections=24)
    assert homogeneous_regions(cone, settings, _audit()) == []
