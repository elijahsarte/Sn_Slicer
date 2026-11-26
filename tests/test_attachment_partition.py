import numpy as np
import pytest
import trimesh

from sn_slicer.attachment_partition import attachment_charts
from sn_slicer.audit import Audit, PlanningError
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.math3d import transform_points
from sn_slicer import preparation
from sn_slicer.solid_boolean import boolean


def test_charts_cover_source_and_retain_the_real_parent(tmp_path):
    child = trimesh.creation.box([2., 2., 2.])
    side = trimesh.creation.box([1., 2., 3.])
    side.apply_translation([-1.5, 0., -.5])
    bottom = trimesh.creation.box([3., 2., 1.])
    bottom.apply_translation([-.5, 0., -1.5])
    parent = boolean([side, bottom], "union")
    chunk = Chunk("branch", child, np.eye(4), parent="root", substrate=parent)
    audit = Audit(Settings(record_state=False), tmp_path)
    try:
        charts = attachment_charts(chunk, audit.settings, audit)
    finally:
        audit.close()
    assert len(charts) == 2
    assert sum(piece.mesh.volume for piece, _ in charts) == pytest.approx(child.volume, abs=1e-7)
    for piece, matrix in charts:
        assert piece.parent == "root"
        np.testing.assert_allclose(transform_points(matrix, piece.substrate.vertices), parent.vertices, atol=1e-10)
        contact = transform_points(matrix, piece.support_points)
        _, distance, _ = trimesh.proximity.closest_point(parent, contact)
        assert np.max(distance) < 1e-7


def test_partition_keeps_a_closed_inner_surface_with_its_enclosing_piece(tmp_path):
    from sn_slicer.attachment_partition import _material_components

    first = trimesh.creation.box([10., 10., 10.])
    second = trimesh.creation.box()
    second.apply_translation([20., 0., 0.])
    cavity = trimesh.creation.box([4., 4., 4.])
    cavity.invert()
    source = trimesh.util.concatenate([first, second, cavity])
    audit = Audit(Settings(record_state=False), tmp_path)
    try:
        pieces = _material_components(source, audit)
        assert sorted(piece.volume for piece in pieces) == pytest.approx([1., 936.])
        assert all(piece.is_volume for piece in pieces)
        assert sum(piece.volume for piece in pieces) == pytest.approx(source.volume)
    finally:
        audit.close()


def test_partition_paths_wait_for_all_pieces_and_map_back(tmp_path, monkeypatch):
    child = trimesh.creation.box()
    chunk = Chunk("branch", child, np.eye(4), parent="root", substrate=child)
    audit = Audit(Settings(record_state=False), tmp_path)
    first = Chunk("first", child, np.eye(4))
    later = Chunk("later", child, np.eye(4))
    shift = np.eye(4)
    shift[:3, 3] = [1., 2., 3.]
    monkeypatch.setattr("sn_slicer.attachment_partition.attachment_layouts",
                        lambda *args: [[(first, np.eye(4)), (later, shift)]])
    points = np.array([[0., 0., 0.], [1., 0., 0.]])
    normal = np.tile([0., 0., 1.], (2, 1))

    def paths(piece, *args, allow_partition):
        assert not allow_partition
        yield PathSegment(points, 0, "wall", 0.), MappedPath(points, normal, np.ones(2), points, None)

    try:
        monkeypatch.setattr(preparation, "_chunk_paths", paths)
        original = PlanningError("FIELD_CHART_SEARCH", "Original failure")
        ready = list(preparation._partitioned_chunk_paths(chunk, audit.settings, audit, original))
        assert [path.layer for path, _ in ready] == [0, 1]
        np.testing.assert_allclose(ready[1][1].points, points+shift[:3, 3])

        def fail_last(piece, *args, allow_partition):
            if piece is later:
                raise PlanningError("FIELD_REQUIRES_SUPPORT", "Later piece failed")
            yield from paths(piece, *args, allow_partition=allow_partition)

        monkeypatch.setattr(preparation, "_chunk_paths", fail_last)
        with pytest.raises(PlanningError) as failure:
            next(preparation._partitioned_chunk_paths(chunk, audit.settings, audit, original))
        assert failure.value is original
        assert failure.value.details["partition_failure"]["piece"] == "later"
    finally:
        audit.close()


def test_hollow_attachment_with_unresolved_cavity_keeps_original_failure(tmp_path, monkeypatch):
    solid = trimesh.creation.box([10., 10., 10.])
    chunk = Chunk("branch", solid, np.eye(4), parent="root", substrate=solid,
                  classification={"field": True})
    audit = Audit(Settings(hollow=True, record_state=False), tmp_path)
    original = PlanningError("FIELD_CHART_SEARCH", "Whole shape")

    def reject(*args):
        raise original

    def unavailable(*args):
        raise PlanningError('FIELD_SHELL_TIME_LIMIT', 'Native bound')

    monkeypatch.setattr("sn_slicer.field_charts.prepare_field_chart", reject)
    monkeypatch.setattr('sn_slicer.hollow_solid.prepare_hollow_solid', unavailable)
    monkeypatch.setattr(preparation, "_partitioned_chunk_paths",
                        lambda *args: pytest.fail("Hollowing needs the original source boundary"))
    try:
        with pytest.raises(PlanningError) as failure:
            next(preparation._chunk_paths(chunk, audit.settings, audit, preparation._LayerControl()))
        assert failure.value is original
        assert original.details['partition_shell']['code'] == 'FIELD_SHELL_TIME_LIMIT'
    finally:
        audit.close()


def test_thin_hollow_attachment_passes_its_preformed_whole_shell_to_partition(tmp_path, monkeypatch):
    solid = trimesh.creation.box([1., 8., 8.])
    chunk = Chunk('branch', solid, np.eye(4), parent='root', substrate=solid,
                  classification={'field': True})
    audit = Audit(Settings(hollow=True, record_state=False), tmp_path)
    original = PlanningError('FIELD_CHART_SEARCH', 'Whole shape')

    def reject(*args):
        raise original

    def prepare(source, settings, run, error, *, preformed_shell):
        assert source is chunk and run is audit and error is original
        assert preformed_shell and settings is audit.settings and settings.hollow
        yield 'prepared'

    monkeypatch.setattr('sn_slicer.field_charts.prepare_field_chart', reject)
    monkeypatch.setattr(preparation, '_partitioned_chunk_paths', prepare)
    try:
        assert list(preparation._chunk_paths(chunk, audit.settings, audit, preparation._LayerControl())) == ['prepared']
    finally:
        audit.close()


def test_whole_hollow_solid_preserves_outer_boundary_and_caps(tmp_path, monkeypatch):
    solid = trimesh.creation.box([10., 10., 10.])
    chunk = Chunk('branch', solid, np.eye(4), parent='root', substrate=solid,
                  classification={'field': True})
    audit = Audit(Settings(hollow=True, hollow_thickness=2., record_state=False), tmp_path)
    original = PlanningError('FIELD_MESHER_TIME_LIMIT', 'Whole chart used its allowance')

    def reject(*args):
        raise original

    def prepare(source, settings, run, error, *, preformed_shell):
        assert source is not chunk and preformed_shell and settings.hollow
        assert error is original and run is audit
        assert source.mesh.is_volume
        np.testing.assert_array_equal(source.mesh.bounds, solid.bounds)
        assert source.mesh.volume < solid.volume
        points = [[0., 0., 0.], [4.9, 0., 0.], [0., 0., 4.9]]
        assert source.mesh.contains(points).tolist() == [False, True, True]
        yield 'hollow-shell'

    monkeypatch.setattr('sn_slicer.field_charts.prepare_field_chart', reject)
    monkeypatch.setattr(preparation, '_partitioned_chunk_paths', prepare)
    try:
        assert list(preparation._chunk_paths(chunk, audit.settings, audit, preparation._LayerControl())) == ['hollow-shell']
    finally:
        audit.close()


def test_recovery_keeps_completed_piece_when_later_piece_failed(tmp_path, monkeypatch):
    mesh = trimesh.creation.box()
    chunk = Chunk("branch", mesh, np.eye(4), parent="root", substrate=mesh)
    first = Chunk("first", mesh, np.eye(4), classification={"field": False})
    later = Chunk("later", mesh, np.eye(4), classification={"field": False})
    monkeypatch.setattr("sn_slicer.attachment_partition.attachment_layouts",
                        lambda *args: [[(first, np.eye(4)), (later, np.eye(4))]])
    points = np.array([[0., 0., 0.], [1., 0., 0.]])
    normals = np.tile([0., 0., 1.], (2, 1))
    settings = Settings(record_state=False)
    fail_last = True
    prepared = []

    def paths(piece, *args, allow_partition):
        assert not allow_partition
        prepared.append(piece.id)
        if fail_last and piece is later:
            raise PlanningError("FIELD_REQUIRES_SUPPORT", "Interrupted partition")
        yield PathSegment(points, 0, "wall", 0.), MappedPath(points, normals, np.ones(2), points, None)

    monkeypatch.setattr(preparation, "_chunk_paths", paths)
    prior = Audit(settings, tmp_path)
    try:
        with pytest.raises(PlanningError):
            next(preparation._partitioned_chunk_paths(
                chunk, settings, prior, PlanningError("FIELD_CHART_SEARCH", "Primary search")))
        assert prepared == ["first", "later"]
        assert len(list((prior.directory/"prepared").glob("*.snpaths"))) == 1
    finally:
        prior.close()

    fail_last = False
    prepared.clear()
    recovered = Audit(settings, tmp_path)
    recovered.prepared_resume_source = prior.state_path
    try:
        paths = list(preparation._partitioned_chunk_paths(
            chunk, settings, recovered, PlanningError("FIELD_CHART_SEARCH", "Primary search")))
        assert prepared == ["later"]
        assert [path.layer for path, _ in paths] == [0, 1]
    finally:
        recovered.close()


def test_failed_layout_does_not_leak_its_paths_into_another_layout(tmp_path, monkeypatch):
    full = trimesh.creation.box()
    branch = Chunk('branch', full, np.eye(4), parent='root', substrate=full)
    initial = Chunk('chart-1', full, np.eye(4), classification={'field': False})
    blocked = Chunk('chart-2', full, np.eye(4), classification={'field': False})
    later = Chunk('chart-1', full, np.eye(4), classification={'field': False})
    later_frame = np.eye(4)
    later_frame[:3, 3] = [4., 5., 6.]
    layouts = [[(initial, np.eye(4)), (blocked, np.eye(4))], [(later, later_frame)]]
    points = np.array([[0., 0., 0.], [1., 0., 0.]])
    normals = np.array([[0., 0., 1.], [0., 0., 1.]])
    calls = []

    def paths(piece, *args, allow_partition):
        assert not allow_partition
        calls.append(piece)
        if piece is blocked:
            raise PlanningError('FIELD_CHART_SEARCH', 'This layout stopped at its second piece')
        yield PathSegment(points, 0, 'wall', 0.), MappedPath(points, normals, np.ones(2), points)

    monkeypatch.setattr('sn_slicer.attachment_partition.attachment_layouts', lambda *args: iter(layouts))
    monkeypatch.setattr(preparation, '_chunk_paths', paths)
    audit = Audit(Settings(record_state=False), tmp_path)
    try:
        error = PlanningError('FIELD_CELL_LIMIT', 'Original domain was too large')
        output = list(preparation._partitioned_chunk_paths(branch, audit.settings, audit, error))
        assert [id(x) for x in calls] == [id(initial), id(blocked), id(later)]
        assert len(output) == 1
        np.testing.assert_array_equal(output[0][1].points, points+later_frame[:3, 3])
        assert len(list((audit.directory/'prepared').glob('*.snpaths'))) == 2
        assert error.details['partition_trials'][0]['piece'] == 'chart-2'
    finally:
        audit.close()
