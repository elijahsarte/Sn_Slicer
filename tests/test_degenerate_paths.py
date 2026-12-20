import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings, default_machine
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.geometry import Document
from sn_slicer.math3d import unit
from sn_slicer.planner import Planner


@pytest.fixture
def build(tmp_path):
    mesh = trimesh.creation.box([4, 4, 1]); mesh.apply_translation([0, 0, .5])
    settings = Settings(record_state=False, record_replay=False, visual_enabled=False)
    audit = Audit(settings, tmp_path)
    try:
        planner = Planner(Document(mesh, "test", "test", np.zeros(3)), default_machine(), settings, audit)
        yield planner, Chunk("chunk-001", mesh, np.eye(4)), np.pi*(planner.machine.filament_diameter/2)**2
    finally:
        audit.close()


def mapped_path(source, mapped=None):
    points = np.asarray(source if mapped is None else mapped, dtype=float)
    return MappedPath(points, np.tile([0., 0., 1.], (len(points), 1)), np.ones(len(points)), np.asarray(source, dtype=float))


@pytest.mark.parametrize('flow', ['widths', 'extrusion'])
def test_closed_wall_seam_keeps_material_on_each_directed_edge(flow):
    from sn_slicer.deposition_routes import closed_wall_starts

    points = np.array([[0., 0., .4], [1., 0., .4], [1., 1., .4], [0., 1., .4], [0., 0., .4]])
    options = {'widths': np.array([.1, .2, .3, .4]), 'extrusion': np.array([0., .3, .1, .4, .2])}
    path = PathSegment(points, 0, 'wall', .4, **{flow: options[flow]})
    samples = np.insert(points, 1, [.5, 0., .4], axis=0)
    mapped = mapped_path(samples)
    mapped.thickness_scales = np.array([1., 1.1, 1.2, 1.3, 1.4, 1.])

    first, rotated, mapped_rotated = next(closed_wall_starts(path, mapped))
    assert first == 2
    np.testing.assert_array_equal(rotated.points, points[[2, 3, 0, 1, 2]])
    indices = [3, 4, 0, 1, 2, 3]
    np.testing.assert_array_equal(mapped_rotated.source_points, samples[indices])
    np.testing.assert_array_equal(mapped_rotated.thickness_scales, mapped.thickness_scales[indices])
    order = [2, 3, 0, 1] if flow == 'widths' else [0, 3, 4, 1, 2]
    np.testing.assert_array_equal(getattr(rotated, flow), options[flow][order])


def test_closed_wall_only_retries_a_failed_arrival_before_any_instructions(build, monkeypatch):
    planner, chunk, area = build
    points = np.array([[0., 0., .4], [1., 0., .4], [1., 1., .4], [0., 1., .4], [0., 0., .4]])
    path = PathSegment(points, 0, 'wall', .4)
    starts = []
    committed = False

    def plan_path_impl(chunk, path, mapped, material_area, path_index, *, arrival_limit=None):
        starts.append((tuple(path.points[0]), arrival_limit))
        if arrival_limit is None:
            if committed:
                planner.plan.instructions.append(object())
            raise PlanningError('NO_ARRIVAL_ROUTE', 'Closed wall start is blocked')
        return True

    monkeypatch.setattr(planner, '_plan_path_impl', plan_path_impl)
    assert planner._plan_path(chunk, path, mapped_path(points), area, 0)
    assert starts == [(tuple(points[0]), None), (tuple(points[2]), min(12., planner.settings.arrival_time_limit/3))]
    starts.clear()
    committed = True
    with pytest.raises(PlanningError, match='blocked'):
        planner._plan_path(chunk, path, mapped_path(points), area, 0)
    assert starts == [(tuple(points[0]), None)]


def test_logged_benchy_fragment_emits_no_travel_or_extrusion(build):
    planner, chunk, area = build
    # Saved run 20261103T175648-8edf7404, events 88381-88386.
    source = np.array([[-.4254806379042453, -5.7070166611428785, 11.200000000000001],
                       [-.4254806379042453, -5.707016661142878, 11.200000000000001]])
    mapped = mapped_path(source, [[-.41349418837781626, -5.708875695040382, 11.166310541865373],
                                  [-.41349418837781626, -5.708875695040382, 11.166310541865371]])
    assert not planner._plan_path(chunk, PathSegment(source, 27, "infill", 11.2), mapped, area, 573)
    assert not planner.plan.instructions
    assert not planner.world.centers


def test_duplicate_samples_keep_real_extrusion_and_arrival_direction(build):
    planner, chunk, area = build
    points = np.array([[0, 0, .4], [0, 0, .4], [1, 0, .4], [1, 0, .4], [2, 0, .4], [2, 0, .4]])
    assert planner._plan_path(chunk, PathSegment(points, 0, "infill", .4), mapped_path(points), area, 0)
    extrusion = [i for i in planner.plan.instructions if i.kind == "extrude"]
    assert len(extrusion) == 2
    np.testing.assert_allclose([i.point for i in extrusion], [[1, 0, .4], [2, 0, .4]])
    assert sum(i.extrusion for i in extrusion) == pytest.approx(2*.4*.45/area)


def test_collapsed_real_path_fails_before_any_motion(build):
    planner, chunk, area = build
    points = np.array([[0, 0, .4], [1, 0, .4]])
    with pytest.raises(PlanningError) as error:
        planner._plan_path(chunk, PathSegment(points, 0, "wall", .4), mapped_path(points, [points[0]]*2), area, 0)
    assert error.value.code == "MAPPED_PATH_COLLAPSE"
    assert error.value.details["source_length_mm"] == 1.
    assert not planner.plan.instructions


def test_scale_safe_normalization_and_invalid_vectors():
    directions = unit([[1e-300, 1e-300, 0], [1e300, 1e300, 0]])
    np.testing.assert_allclose(directions, np.tile([2**-.5, 2**-.5, 0.], (2, 1)))
    for invalid in ([0., 0., 0.], [np.inf, 1., 0.], [np.nan, 1., 0.]):
        with pytest.raises(ValueError, match="Cannot normalize"):
            unit(invalid)


@pytest.mark.parametrize('version,resolution,expected_moves', [(8,1e-9,3), (8,.005,3), (9,.005,1)])
def test_isolated_tiny_intervals_preserve_all_filament_in_real_checked_moves(build,version,resolution,expected_moves):
    planner,chunk,area=build
    # Version 9 may certify the whole affine row before path compaction.
    planner.settings.instruction_shortcut_version=version
    # Below the input spacing the roundoff handler owns all tiny edges.
    # The default resolution still retains the three long edges in version 8.
    planner.settings.minimum_deposition_segment_mm=resolution
    x=np.array([0.,4e-9,.5,.5+4e-9,1.,1.+4e-9,1.5,1.5+4e-9])
    points=np.column_stack((x,np.zeros(len(x)),np.full(len(x),.4)))
    assert planner._plan_path(chunk,PathSegment(points,0,'infill',.4),mapped_path(points),area,0)
    extrusions=[i for i in planner.plan.instructions if i.kind=='extrude']
    assert len(extrusions)==expected_moves
    assert sum(i.extrusion for i in extrusions)==pytest.approx(x[-1]*.4*.45/area,abs=1e-15)
    np.testing.assert_allclose(extrusions[-1].point,points[-1],atol=1e-8,rtol=0)


@pytest.mark.parametrize('kind',['connected_arc','source_collapse','excess_flow'])
def test_roundoff_cannot_hide_meaningful_collapsed_geometry_or_flow(build,kind):
    from sn_slicer.path_roundoff import conserve_roundoff
    planner,_,_=build
    lengths=np.r_[np.full(4,4e-9),1.]
    source=lengths.copy();amounts=source*.1
    if kind=='source_collapse':lengths=np.array([0.,1.]);source=np.array([1.,1.]);amounts=source*.1
    if kind=='excess_flow':lengths=np.array([4e-9,1.]);source=lengths.copy();amounts=np.array([1e-5,.1])
    with pytest.raises(PlanningError,match='collapsed'):
        conserve_roundoff(lengths,source,amounts,.1,planner.settings,'wall',planner.audit)


def test_roundoff_accepts_nonunit_field_cross_section_but_conserves_its_flow(build):
    from sn_slicer.path_roundoff import conserve_roundoff
    planner,_,_=build
    lengths=np.array([1.,6.606132552699291e-9,1.])
    source=np.array([1.,5.777893368620033e-10,1.])
    amounts=np.array([.13,8.478243252500642e-10,.13])
    usable,result,transfers=conserve_roundoff(lengths,source,amounts,.0748,planner.settings,'wall',planner.audit)
    np.testing.assert_array_equal(usable,[True,False,True])
    assert result.sum()==pytest.approx(amounts.sum(),abs=1e-16)
    assert result[1]==0 and result[2]>amounts[2]
    assert transfers[2][0]['boundary_filament_per_mm']==.13


def test_field_roundoff_bounds_source_distance_using_both_retained_edges(build):
    from sn_slicer.path_roundoff import conserve_roundoff
    planner,_,_=build
    # Stress 01 contour 863 includes a zero-length physical height marker
    # inside this contracting interval.
    source = np.array([6.716e-8, 7.4e-11, 0., 1.348e-8, 2.691e-8])
    lengths = source*np.array([.68749, .68749, 1., .68749, .64668])
    amounts = source*.026
    usable, result, transfers = conserve_roundoff(
        lengths, source, amounts, .0748, planner.settings, 'wall', planner.audit, mapped_field=True)
    np.testing.assert_array_equal(usable, [True, False, False, False, True])
    assert result.sum() == pytest.approx(amounts.sum(), abs=1e-16)
    assert transfers[4][0]['source_chart_error_bound_mm'] > 1e-8
    lengths[3] = 0.
    with pytest.raises(PlanningError, match='collapsed'):
        conserve_roundoff(lengths, source, amounts, .0748, planner.settings,
                          'wall', planner.audit, mapped_field=True)


def test_field_roundoff_conserves_flow_on_each_side_of_a_height_marker(build):
    from sn_slicer.path_roundoff import conserve_roundoff
    planner, _, _ = build
    lengths = np.array([3e-8, 5e-9, 0., 8e-9, 4e-9, 3e-8])
    source = lengths/7.5
    amounts = lengths*.13
    heights = np.array([.1, .1, .1, 1.3, 1.3, 1.3, 1.3])

    def coordinates(distances):
        x = np.r_[0., np.cumsum(distances)]
        return np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))

    def transfer(field_heights):
        return conserve_roundoff(lengths, source, amounts, .0748, planner.settings,
                                 'wall', planner.audit, mapped_field=True, field_profile=(
                                     coordinates(lengths), coordinates(source), field_heights))

    usable, result, transfers = transfer(heights)
    np.testing.assert_array_equal(usable, [True, False, False, False, False, True])
    assert result[0] == pytest.approx(amounts[0]+amounts[1], abs=1e-20)
    assert result[-1] == pytest.approx(amounts[-1]+amounts[3]+amounts[4], abs=1e-20)
    assert result.sum() == pytest.approx(amounts.sum(), abs=1e-20)
    assert transfers[0][0]['one_sided_height_marker'] == transfers[5][0]['one_sided_height_marker'] == 2
    with pytest.raises(PlanningError, match='collapsed'):
        transfer(np.full(len(heights), .1))
    with pytest.raises(PlanningError, match='collapsed'):
        transfer(np.r_[.1, .2, heights[2:]])
    lengths[3] = 0.
    with pytest.raises(PlanningError, match='collapsed'):
        transfer(heights)


def test_field_roundoff_checks_actual_lateral_and_underside_errors_on_a_tiny_bend(build):
    from sn_slicer.path_roundoff import conserve_roundoff

    planner, _, _ = build
    points = 1e-9*np.array([[-50., 0., 0.], [-18., 0., 0.], [-9., 1.5, 0.],
                            [0., 0., 0.], [0., 0., 0.], [4., 0., 0.], [30., 0., 0.]])
    source = points.copy()
    source[:, 1] = 0.
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    source_lengths = np.linalg.norm(np.diff(source, axis=0), axis=1)
    heights = np.array([.15, .15, .15, .15, .41, .41, .41])
    amounts = source_lengths*.1
    normals = np.broadcast_to([0., 0., 1.], points.shape).copy()

    def checked(directions):
        return conserve_roundoff(lengths, source_lengths, amounts, .1, planner.settings,
                                 'wall', planner.audit, mapped_field=True,
                                 field_profile=(points, source, heights), field_normals=directions)

    usable, result, transfers = checked(normals)
    np.testing.assert_array_equal(usable, [True, False, False, False, False, True])
    assert result.sum() == pytest.approx(amounts.sum(), abs=1e-20)
    assert transfers[0][0]['physical_chord_deviation_mm'] == pytest.approx(1.5e-9)
    assert transfers[0][0]['one_sided_height_marker'] == 3
    normals[2] = [1., 0., 0.]
    with pytest.raises(PlanningError, match='collapsed'):
        checked(normals)


def test_resolvable_height_side_retains_a_move_and_the_exact_marker(build):
    from sn_slicer.path_roundoff import resolvable_height_sides

    planner, _, _ = build
    points = 1e-9*np.array([[-40., 0., 0.], [-7., 0., 0.], [0., 0., 0.],
                            [0., 0., 0.], [5., 1.5, 0.], [10.7, 0., 0.], [50., 0., 0.]])
    source = points.copy()
    source[:, 1] = 0.
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    source_lengths = np.linalg.norm(np.diff(source, axis=0), axis=1)
    normals = np.broadcast_to([0., 0., 1.], points.shape)
    heights = np.array([.15, .15, .15, .41, .41, .41, .41])
    keep, result = resolvable_height_sides(lengths, source_lengths, points, source, heights,
                                           normals, planner.settings)
    np.testing.assert_array_equal(keep, [0, 1, 2, 3, 5, 6])
    assert result[0]['height_marker'] == 2
    assert result[0]['mapped_chord_mm'] == pytest.approx(1.07e-8)
    assert result[0]['mapped_deviation_mm'] == pytest.approx(1.5e-9)
    heights[4] += .1
    assert not resolvable_height_sides(lengths, source_lengths, points, source, heights,
                                       normals, planner.settings)[1]
