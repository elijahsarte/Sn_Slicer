"""Attachment pieces keep the configured minimum volume and bounded nesting."""
import numpy as np
import pytest
import trimesh

from sn_slicer import preparation
from sn_slicer.attachment_partition import attachment_charts
from sn_slicer.audit import Audit
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.solid_boolean import boolean


def _branch():
    child = trimesh.creation.box([2., 2., 2.])
    side = trimesh.creation.box([1., 2., 3.])
    side.apply_translation([-1.5, 0., -.5])
    bottom = trimesh.creation.box([3., 2., 1.])
    bottom.apply_translation([-.5, 0., -1.5])
    parent = boolean([side, bottom], "union")
    return Chunk("branch", child, np.eye(4), parent="root", substrate=parent)


def _points():
    points = np.array([[0., 0., 0.], [1., 0., 0.]])
    normals = np.tile([0., 0., 1.], (2, 1))
    return points, normals


def test_attachment_partition_rejects_pieces_below_minimum_chunk_volume(tmp_path):
    audit = Audit(Settings(minimum_chunk_volume=2.5, record_state=False), tmp_path)
    try:
        charts = attachment_charts(_branch(), audit.settings, audit)
        assert len(charts) == 2
        assert all(piece.mesh.volume >= 2.5 for piece, _ in charts)
    finally:
        audit.close()

    strict = tmp_path / "strict"
    audit = Audit(Settings(minimum_chunk_volume=4.5, record_state=False), strict)
    try:
        assert attachment_charts(_branch(), audit.settings, audit) == []
    finally:
        audit.close()


def test_nested_attachment_piece_partition_levels_are_bounded(tmp_path, monkeypatch):
    assert preparation.MAX_NESTED_ATTACHMENT_LAYOUTS == 2
    assert preparation.MAX_PREFORMED_SHELL_PIECE_LAYOUT_LEVELS == 1
    mesh = trimesh.creation.box()
    branch = Chunk("branch", mesh, np.eye(4), parent="root", substrate=mesh)
    child = Chunk("piece-01", mesh, np.eye(4), parent="root", substrate=mesh)
    piece_frame = np.eye(4)
    piece_frame[:3, 3] = [3., 4., 5.]
    audit = Audit(Settings(record_state=False), tmp_path)
    points, normals = _points()
    calls = []

    def paths(piece, settings, run, control, *, allow_partition=True, partition_level=0, **options):
        calls.append((allow_partition, partition_level))
        yield (PathSegment(points, 0, "wall", 1., thickness=0.3),
               MappedPath(points, normals, np.ones(2), points, np.ones(2)))

    monkeypatch.setattr(preparation, "_chunk_paths", paths)
    try:
        archives = preparation._prepare_chart_pieces(
            branch, audit.settings, audit, [(child, piece_frame)], 1, True, partition_level=0)
        assert archives and calls == [(True, 1)]
        calls.clear()
        archives = preparation._prepare_chart_pieces(
            branch, audit.settings, audit, [(child, piece_frame)], 1, True,
            partition_level=preparation.MAX_PREFORMED_SHELL_PIECE_LAYOUT_LEVELS)
        assert archives and calls == [(False, 0)]
        calls.clear()
        archives = preparation._prepare_chart_pieces(
            branch, audit.settings, audit, [(child, piece_frame)], 1, False,
            partition_level=preparation.MAX_PREFORMED_SHELL_PIECE_LAYOUT_LEVELS)
        assert archives and calls == [(True, 2)]
    finally:
        audit.close()
