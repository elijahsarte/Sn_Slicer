"""Hollow shell must be an actual sliced geometry modification, not infill=0."""

import numpy as np
import trimesh
from shapely.geometry import Point, Polygon

from sn_slicer.config import Settings, settings_from_saved
from sn_slicer.hollow import hollow_section
from sn_slicer.conventional import conventional_paths
from sn_slicer.geometry import section


class Audit:
    def checkpoint(self):
        pass
    def emit(self, *args, **kwargs):
        pass


def _paths(mesh, **changes):
    settings=Settings(hollow=True, fast_slicing=False, walls=2, line_width=.45,
                      layer_height=.4, solid_layers=2, segment_length=2,
                      adaptive_gap_fill=False, **changes)
    return list(conventional_paths(mesh, settings, Audit(), centered_sections=True)), settings


def test_checked_by_default_and_backwards_compatibility():
    assert Settings().hollow is True
    assert Settings(hollow=False).hollow is False
    assert settings_from_saved({'infill': .7}).hollow is False
    assert settings_from_saved({'hollow': True}).hollow is True


def test_cross_section_hole_and_closures():
    cylinder = trimesh.creation.cylinder(radius=8, height=8, sections=64)
    cylinder.apply_translation((0, 0, 4))
    lo, hi = cylinder.bounds[:,2]
    section_at=lambda z: section(cylinder, z)
    middle=section_at(4.)
    shell=hollow_section(middle,sample_z=4.,bounds=(lo,hi),section_at=section_at,
                         wall_thickness=1.8,cap_thickness=.8)
    assert middle.covers(Point(0,0))
    assert not shell.covers(Point(0,0)), 'center must be absent from actual printable section'
    assert shell.covers(Point(7.8,0)), 'exterior shell must remain'
    assert 0 < shell.area < middle.area * 0.55
    roof=hollow_section(section_at(7.8),sample_z=7.8,bounds=(lo,hi),section_at=section_at,
                        wall_thickness=1.8,cap_thickness=.8)
    floor=hollow_section(section_at(.2),sample_z=.2,bounds=(lo,hi),section_at=section_at,
                         wall_thickness=1.8,cap_thickness=.8)
    assert roof.covers(Point(0,0)) and floor.covers(Point(0,0))


def test_cylinder_toolpaths_without_infill_and_with_roof_floor():
    mesh=trimesh.creation.cylinder(radius=8, height=8, sections=64)
    mesh.apply_translation((0,0,4))
    paths,_=_paths(mesh)
    assert paths
    middle=[p for p in paths if p.layer==10]
    assert middle and all(p.role=='wall' for p in middle)
    assert min(np.linalg.norm(p.points[:,:2],axis=1).min() for p in middle) > 5.0
    roof=[p for p in paths if p.layer==19]
    bottom=[p for p in paths if p.layer==0]
    assert any(p.role=='solid' for p in roof)
    assert any(p.role=='solid' for p in bottom)
    assert all(p.role!='infill' for p in paths)


def test_complex_2d_holes_remain_unfilled_and_cut_seams_have_no_caps():
    outer=Polygon([(-8,-8),(8,-8),(8,8),(-8,8)],
                  holes=[[(-2,-2),(-2,2),(2,2),(2,-2)]])
    section_at=lambda z: outer
    shell=hollow_section(outer,sample_z=5,bounds=(0,10),section_at=section_at,
                         wall_thickness=1.5,cap_thickness=1.2)
    assert not shell.covers(Point(0,0))
    assert shell.covers(Point(7.5,0))
    assert shell.covers(Point(2.5,0)), 'inner rim from source hole must be retained'
    # Interior chunk upper cut is not an exposed top surface.
    cut=hollow_section(outer,sample_z=9.7,bounds=(0,10),section_at=section_at,
                       wall_thickness=1.5,cap_thickness=1.2,internal_top=True)
    assert not cut.covers(Point(5,0))


def test_terrace_keeps_the_full_footprint_of_the_wall_above_it():
    from shapely.geometry import box
    base, stem = box(-13,-13,13,13), box(-6,-6,6,6)
    def at(z):
        return base if z < 4. else stem
    def shell(z):
        return hollow_section(at(z), sample_z=z, bounds=(0.,12.), section_at=at,
                              wall_thickness=1.8, cap_thickness=1.2)
    assert shell(3.8).covers(shell(4.2))
    assert shell(3.8).covers(Point(4.6,0.)) and not shell(3.8).covers(Point(0.,0.))


def test_cavity_interior_drops_hairline_mitre_needles():
    from sn_slicer.hollow import cavity_interior
    from sn_slicer.geometry import polygons
    # A regular 18 x 18 mm cavity core with a 0.1 mm long hairline needle
    # (2 nanometres wide at its base) of the kind GEOS mitre erosion leaves
    # where a strip exactly two wall thicknesses wide meets a cap core.
    spiked = Polygon([(11, 11), (29, 11), (29, 29), (20.000001, 29),
                      (20.0, 29.1), (19.999999, 29), (11, 29)])
    cleaned = cavity_interior(spiked)
    parts = polygons(cleaned)
    assert len(parts) == 1
    minx, miny, maxx, maxy = parts[0].bounds
    np.testing.assert_allclose([minx, miny, maxx, maxy], [11, 11, 29, 29], atol=1e-6)
    assert abs(parts[0].area - 324.0) < 1e-6
    # Lower-dimensional pieces are not cavity area and are discarded too.
    from shapely.geometry import LineString
    assert cavity_interior(LineString([(0, 0), (1, 1)])).is_empty


def test_hollow_disabled_keeps_original_fill_behaviour():
    mesh=trimesh.creation.cylinder(radius=8,height=4,sections=48)
    mesh.apply_translation((0,0,2))
    settings=Settings(hollow=False,fast_slicing=False,layer_height=.4,line_width=.45,
                      walls=2,solid_layers=0,infill=.8,adaptive_gap_fill=False)
    paths=list(conventional_paths(mesh,settings,Audit(),centered_sections=True))
    assert any(p.role=='infill' for p in paths)


def test_no_solid_layers_still_closes_top_and_bottom():
    mesh=trimesh.creation.cylinder(radius=6,height=4,sections=48)
    mesh.apply_translation((0,0,2))
    settings=Settings(hollow=True,fast_slicing=True,layer_height=.4,line_width=.45,
                      walls=1,solid_layers=0,infill=1.0,adaptive_gap_fill=False)
    paths=list(conventional_paths(mesh,settings,Audit(),centered_sections=True))
    assert any(p.role=='solid' for p in paths if p.layer==0)
    assert any(p.role=='solid' for p in paths if p.layer==9)
    assert all(p.role=='wall' for p in paths if p.layer==5)


def test_hollow_shell_is_independent_of_infill_setting():
    mesh=trimesh.creation.cylinder(radius=6,height=4,sections=48)
    mesh.apply_translation((0,0,2))
    common=dict(hollow=True,fast_slicing=True,layer_height=.4,line_width=.45,
                walls=1,solid_layers=2,adaptive_gap_fill=False)
    first=list(conventional_paths(mesh,Settings(**common,infill=0.0),Audit(),centered_sections=True))
    last=list(conventional_paths(mesh,Settings(**common,infill=1.0),Audit(),centered_sections=True))
    assert len(first)==len(last)
    assert [x.role for x in first] == [x.role for x in last]
    assert all(np.array_equal(a.points,b.points) for a,b in zip(first,last))


def test_explicit_thickness_changes_wall_depth_and_number_of_cap_layers():
    mesh = trimesh.creation.box([12., 12., 8.])
    mesh.apply_translation([0.,0.,4.])
    paths, settings = _paths(mesh, hollow_thickness=2.4)
    assert settings.hollow_wall_thickness == settings.hollow_cap_thickness == 2.4
    assert settings_from_saved(settings.model_dump()).hollow_thickness == 2.4
    centre = Point(0.,0.)
    from shapely.geometry import LineString
    covered = set()
    for path in paths:
        if LineString(path.points[:, :2]).distance(centre) <= settings.line_width/2:
            covered.add(path.layer)
    assert covered == set(range(6)) | set(range(14,20))
    for path in paths:
        if path.layer == 9:
            assert LineString(path.points[:, :2]).distance(centre) >= 3.6-1e-8


def test_thicker_line_width_can_limit_the_configured_hollow_thickness():
    import pytest
    from pydantic import ValidationError
    assert Settings(hollow_thickness=.9).perimeter_count == 1
    with pytest.raises(ValidationError, match="at least 1.2 mm"):
        Settings(hollow_thickness=.9, line_width=.6)


def test_fractional_shell_width_is_divided_into_full_beads():
    mesh = trimesh.creation.box([12.,12.,8.])
    mesh.apply_translation([0.,0.,4.])
    paths, settings = _paths(mesh, hollow_thickness=1.)
    assert settings.deposition_line_width == 1/3
    middle = [path for path in paths if path.layer == 9]
    assert any(path.role == "solid" for path in middle)
    assert all(np.all(path.widths == 1/3) for path in middle)
