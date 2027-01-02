"""Tests for revision 2027-01-01.442 modern slicer algorithm additions."""
from types import SimpleNamespace
import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon, box

from sn_slicer.config import Settings, default_nine_axis_machine
from sn_slicer.geometry import HorizontalSections, area_region, clipper_boolean, section
from sn_slicer.conventional import (
    PathSegment,
    _ordered_paths,
    bridge_span_direction,
    hide_seam,
)
from sn_slicer.export import gcode


def test_default_nine_axis_machine_has_linear_bed_and_arm_rpy():
    m = default_nine_axis_machine()
    assert len(m.axes) == 9
    by_comp = {}
    for a in m.axes:
        by_comp.setdefault(a.component, []).append(a)
    assert len(by_comp["bed"]) == 3
    assert len(by_comp["arm"]) == 3
    assert {"carriage_x", "carriage_y", "carriage_z"}.issubset(by_comp)
    bed_axes = [a.transforms[0].vector for a in by_comp["bed"]]
    arm_axes = [a.transforms[0].vector for a in by_comp["arm"]]
    assert bed_axes == [("1", "0", "0"), ("0", "1", "0"), ("0", "0", "1")]
    assert arm_axes == [("1", "0", "0"), ("0", "1", "0"), ("0", "0", "1")]


def test_horizontal_sections_sweep_line_matches_naive_section():
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=8.0)
    assert len(mesh.faces) >= 1024
    hs = HorizontalSections(mesh)
    assert len(hs.depths) == 5
    for h in (-6.5, -2.0, 0.0, 3.3, 7.1):
        got = hs(h)
        ref = section(mesh, h)
        assert abs(got.area - ref.area) <= 1e-8
        assert got.symmetric_difference(ref).area <= 1e-8


def test_clipper_boolean_matches_shapely_and_area_region_recovers():
    a = box(0, 0, 10, 10)
    b = box(5, 2, 15, 8)
    for op, expected in (
        ("union", a.union(b)),
        ("intersection", a.intersection(b)),
        ("difference", a.difference(b)),
        ("symmetric_difference", a.symmetric_difference(b)),
    ):
        got = clipper_boolean(a, b, op)
        assert abs(got.area - expected.area) <= 1e-4

    # Self-intersecting bowtie recovered cleanly with positive area.
    bowtie = Polygon([(0, 0), (4, 4), (4, 0), (0, 4), (0, 0)])
    cleaned = area_region(bowtie)
    assert cleaned.is_valid and cleaned.area > 0


def test_hide_seam_selects_concave_interior_corner():
    # L-shaped CCW outer ring: (5, 5) is the unique concave interior corner.
    ring = np.array([
        [0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [5.0, 5.0],
        [5.0, 10.0], [0.0, 10.0], [0.0, 0.0],
    ])
    rotated = hide_seam(ring)
    np.testing.assert_allclose(rotated[0], [5.0, 5.0])
    np.testing.assert_allclose(rotated[-1], rotated[0])
    # Exact same vertex set and winding area preserved.
    a = rotated[:-1]
    area = 0.5 * float(np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1]))
    assert np.isclose(area, 75.0)

    # Same L-shape reversed (CW hole): still picks (5, 5) as concave!
    hole = ring[::-1]
    rot_hole = hide_seam(hole)
    np.testing.assert_allclose(rot_hole[0], [5.0, 5.0])


def test_bridge_span_direction_picks_shortest_axis():
    wide_x_narrow_y = box(0, 0, 20, 4)
    d = bridge_span_direction(wide_x_narrow_y)
    assert d is not None
    assert abs(d[1]) > 0.99  # shortest span is across Y (4 mm < 20 mm)

    wide_y_narrow_x = box(0, 0, 3, 18)
    d2 = bridge_span_direction(wide_y_narrow_x)
    assert d2 is not None
    assert abs(d2[0]) > 0.99  # shortest span is across X (3 mm < 18 mm)


def test_ordered_paths_allow_tsp_reduces_travel_and_preserves_tiers():
    wall = PathSegment(np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 0., 0.]]), 0, "wall", 0.)
    fills = [
        PathSegment(np.array([[0., y, 0.], [10., y, 0.]]), 0, "infill", 0.)
        for y in (0.0, 2.0, 4.0, 6.0)
    ]
    all_paths = [*fills, wall]
    ordered = list(_ordered_paths(all_paths, np.array([0., 0., 0.]), {}, {}, False, 1, allow_tsp=True))
    # Wall tier MUST remain first.
    assert ordered[0].role == "wall"
    # Open infill lines should zig-zag (alternate direction) to cut travel.
    def travel_len(seq):
        return sum(float(np.linalg.norm(b.points[0] - a.points[-1])) for a, b in zip(seq[:-1], seq[1:]))
    naive = list(_ordered_paths(all_paths, np.array([0., 0., 0.]), {}, {}, False, 1, allow_tsp=False))
    assert travel_len(ordered) < travel_len(naive)


def test_export_gcode_volumetric_flow_and_min_layer_time():
    m = default_nine_axis_machine()
    # Filament area = pi * (1.75/2)^2 = 2.40528 mm^2
    # Extrusion 10 mm => 24.0528 mm^3. At max_flow = 12 mm^3/s => >= 2.0044 s => F <= 29.933.
    inst1 = SimpleNamespace(kind="extrude", joints=[0.] * 9, point=[0., 0., 0.], normal=[0., 0., 1.],
                            seconds=0.5, extrusion=10.0, chunk="c1", layer=0, mode="planar", role="wall")
    inst2 = SimpleNamespace(kind="travel", joints=[1., 0., 0., 0., 0., 0., 0., 0., 0.], point=[1., 0., 0.],
                            normal=[0., 0., 1.], seconds=0.5, extrusion=0.0, chunk="c1", layer=0, mode="planar", role="travel")
    s_flow = Settings(max_volumetric_flow_mm3_s=12.0, min_layer_time_s=0.0)
    plan = SimpleNamespace(instructions=[inst1, inst2], settings=s_flow)
    out = gcode(plan, m)
    g1_lines = [ln for ln in out.splitlines() if ln.startswith("G1 ")]
    f1 = float(g1_lines[0].split("F")[-1])
    f2 = float(g1_lines[1].split("F")[-1])
    expected_sec = (10.0 * np.pi * (1.75 * 0.5) ** 2) / 12.0
    assert np.isclose(60.0 / f1, expected_sec, rtol=1e-4)
    assert np.isclose(60.0 / f2, 0.5, rtol=1e-4)

    # With min_layer_time_s = 10.0, total layer duration scales up to 10.0 s.
    s_cool = Settings(max_volumetric_flow_mm3_s=12.0, min_layer_time_s=10.0)
    out2 = gcode(SimpleNamespace(instructions=[inst1, inst2], settings=s_cool), m)
    g1_lines2 = [ln for ln in out2.splitlines() if ln.startswith("G1 ")]
    total = sum(60.0 / float(ln.split("F")[-1]) for ln in g1_lines2)
    assert np.isclose(total, 10.0, rtol=1e-4)
