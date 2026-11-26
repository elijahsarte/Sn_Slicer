"""Exact source geometry at the two cancelled attachment preparations."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.attachment_partition import (attached_core_layout, attachment_charts, attachment_layouts,
                                            rejoining_attachment_layout)
from sn_slicer.audit import Audit, PlanningError
from sn_slicer.chunks import Chunk, decompose
from sn_slicer.config import Settings
from sn_slicer.geometry import load_document


HERE = Path(__file__).parent
FIXTURES = HERE / 'fixtures'
AUDIT = SimpleNamespace(checkpoint=lambda: None, emit=lambda *args, **kwargs: None)


def recorded_branch():
    case = json.loads((FIXTURES / 'stress03_rejoin_v111.json').read_text(encoding='utf-8'))
    with np.load(FIXTURES / 'stress03_rejoin_v111.npz') as arrays:
        part_frame = arrays['branch_frame']
        parent = trimesh.Trimesh(arrays['parent_vertices'], arrays['parent_faces'], process=False)
        parent.apply_transform(np.linalg.inv(part_frame) @ arrays['parent_frame'])
        branch = Chunk(case['stopped_chunk'], trimesh.Trimesh(arrays['branch_vertices'], arrays['branch_faces'],
                                                            process=False), part_frame, case['expected_parent'],
                       arrays['branch_support'], depth=1, substrate=parent)
    return branch, parent, Settings.model_validate(case['settings'])


def test_stress03_recorded_branch_keeps_four_roots_below_the_join():
    branch, parent, settings = recorded_branch()
    charts = attachment_charts(branch, settings, AUDIT)
    assert len(charts) == 5
    assert all(chart.mesh.is_volume and len(chart.support_points) >= 3 for chart, _ in charts)
    assert sum(chart.mesh.volume for chart, _ in charts) == pytest.approx(branch.mesh.volume, abs=1e-6)
    roots, upper = charts[:-1], charts[-1]
    for lower, transform in roots:
        np.testing.assert_allclose(trimesh.transform_points(lower.substrate.vertices, transform), parent.vertices,
                                   atol=1e-8, rtol=0)
        assert np.max(trimesh.transform_points(lower.mesh.vertices, transform)[:, 2]) == pytest.approx(upper[1][2, 3])
    continuation, transform = upper
    assert continuation.substrate.volume == pytest.approx(sum(lower.mesh.volume for lower, _ in roots), abs=1e-6)
    assert np.ptp(trimesh.transform_points(continuation.support_points, transform)[:, 2]) < 1e-8


def test_stress03_declined_shared_crown_has_a_further_exact_partition():
    failure = json.loads((FIXTURES / 'stress03_shared_crown_v116.json').read_text(encoding='utf-8'))
    branch, _, settings = recorded_branch()
    charts = rejoining_attachment_layout(branch, settings, 1e-6, AUDIT)
    continuation = charts[-1][0]
    assert continuation.id == failure['piece']
    assert continuation.after == tuple(chart.id for chart, _ in charts[:-1])
    upper = rejoining_attachment_layout(continuation, settings, 1e-6, AUDIT)
    assert len(upper) == 5
    assert all(chart.mesh.is_volume for chart, _ in upper)
    assert sum(chart.mesh.volume for chart, _ in upper) == pytest.approx(continuation.mesh.volume, abs=1e-6)
    assert upper[-1][0].after == tuple(chart.id for chart, _ in upper[:-1])


def test_stress03_higher_cut_retains_all_four_attachments_with_a_smaller_crown():
    branch, _, settings = recorded_branch()
    early = rejoining_attachment_layout(branch, settings, 1e-6, AUDIT)
    late = rejoining_attachment_layout(branch, settings, 1e-6, AUDIT, refine_height=True)
    crown, frame = late[-1]
    assert len(early) == len(late) == 5
    assert frame[2, 3] == pytest.approx(39.54723199153234, abs=1e-7)
    assert crown.mesh.volume < .72*early[-1][0].mesh.volume
    assert set(crown.after) == {piece.id for piece, _ in late[:-1]}
    assert sum(piece.mesh.volume for piece, _ in late) == pytest.approx(branch.mesh.volume, abs=1e-6)
    assert all(piece.mesh.is_volume for piece, _ in late)


def test_stress03_declined_crown_can_try_a_complementary_layout(monkeypatch, tmp_path):
    from sn_slicer import preparation
    from sn_slicer.attachment_partition import _attachment_faces

    branch, _, settings = recorded_branch()
    crown = rejoining_attachment_layout(branch, settings, 1e-6, AUDIT, refine_height=True)[-1][0]
    pieces = next(attachment_layouts(crown, settings, AUDIT, include_rejoining=False))
    assert len(pieces) >= 2
    assert sum(piece.mesh.volume for piece, _ in pieces) == pytest.approx(crown.mesh.volume, abs=1e-6)
    for piece, _ in pieces:
        assert len(_attachment_faces(piece.mesh, piece.substrate, 1e-6, AUDIT)) > 0

    attempted = []

    def prepare(chunk, options, audit, candidates, layout, preformed_shell, **kwargs):
        attempted.append(layout)
        assert chunk.id == crown.id and not preformed_shell
        assert kwargs['allow_nested_rejoining'] is False
        if layout != 2:
            raise PlanningError('FIELD_MESHER_TIME_LIMIT', 'Recorded preparation limit')
        return [(piece.id, transform) for piece, transform in candidates]

    monkeypatch.setattr(preparation, '_prepare_chart_pieces', prepare)
    audit = Audit(settings.model_copy(update={'record_state': False}), tmp_path)
    try:
        accepted, decline = preparation._prepare_primary_attachment_layout(
            crown, settings, audit, False, shared_continuation=True)
    finally:
        audit.close()
    assert accepted[1] == 2 and attempted[-1] == 2 and decline is None
    assert [piece for piece, _ in accepted[0]] == [piece.id for piece, _ in pieces]


def test_stress03_connected_core_is_retained_before_its_lateral_protrusions():
    from sn_slicer.attachment_partition import _attachment_faces
    from sn_slicer.geometry import polygons, section

    branch, _, settings = recorded_branch()
    crown = rejoining_attachment_layout(branch, settings, 1e-6, AUDIT, refine_height=True)[-1][0]
    previous = section(crown.mesh, 2.)
    separate = polygons(section(crown.mesh, 2.4))
    growth = settings.layer_height*np.tan(np.deg2rad(settings.max_overhang))+1e-5
    assert any(poly.area > 200. and poly.disjoint(previous.buffer(growth)) for poly in separate)
    layout = attached_core_layout(crown, settings, AUDIT)
    assert len(layout) == 5
    core = layout[0][0]
    assert core.mesh.volume == pytest.approx(1091.979464198368, abs=1e-5)
    assert sum(piece.mesh.volume for piece, _ in layout) == pytest.approx(crown.mesh.volume, abs=1e-6)
    for piece, _ in layout[1:]:
        assert piece.after == (core.id,)
        assert len(_attachment_faces(piece.mesh, piece.substrate, 1e-6, AUDIT)) > 0


def test_stress03_field_with_constant_source_sections_still_runs_in_worker(monkeypatch, tmp_path):
    from sn_slicer import preparation
    from sn_slicer.homogeneity import homogeneous_regions

    branch, _, settings = recorded_branch()
    settings = settings.model_copy(update={'record_state': False})
    branch.homogeneity = homogeneous_regions(branch.mesh, settings, AUDIT)
    branch.classification = preparation.classify_chunk(branch, settings)
    assert branch.homogeneity and branch.classification['field']
    report = {'chunks': [{'id': branch.id, 'eligible': True, 'preparation_eligible': True}]}
    audit = Audit(settings, tmp_path)
    queued = []

    def producer(chunks, *_args, **_kwargs):
        queued.extend(chunk.id for chunk in chunks)
        return object()

    monkeypatch.setattr(preparation, 'ParallelPreparation', producer)
    try:
        assert preparation.prepare_parallel([branch], settings, audit, report, stream=True) is not None
        assert queued == [branch.id]
        branch.classification = {'field': False}
        assert preparation.prepare_parallel([branch], settings, audit, report, stream=True) is None
    finally:
        audit.close()


@pytest.fixture(scope='module')
def terminal_partition():
    case = json.loads((FIXTURES / 'stress04_partition_v110.json').read_text(encoding='utf-8'))
    source = load_document(HERE.parents[1] / 'examples' / 'stress_15' / '04.stl')
    assert source.digest == case['source_sha256']
    settings = Settings.model_validate(case['settings'])
    return source, settings, decompose(source.mesh, settings, AUDIT)


def test_stress04_original_source_isolates_all_tilted_faceted_tips(terminal_partition):
    source, _, chunks = terminal_partition
    by_id = {chunk.id: chunk for chunk in chunks}
    tips = [chunk for chunk in chunks if chunk.internal_bottom and chunk.parent and
            chunk.source_id == by_id[chunk.parent].source_id and
            chunk.to_part[:3, 2] @ by_id[chunk.parent].to_part[:3, 2] < .99999]
    assert len(tips) == 4
    assert len({tip.source_id for tip in tips}) == 4
    for tip in tips:
        assert tip.mesh.is_volume and tip.mesh.volume == pytest.approx(109.2, abs=1e-6)
        assert np.ptp(tip.support_points[:, 2]) < 1e-8
    assert sum(chunk.mesh.volume for chunk in chunks) == pytest.approx(source.mesh.volume, abs=1e-5)


def test_stress04_transverse_residual_tries_real_parent_layout_before_whole_chart(terminal_partition, monkeypatch,
                                                                              tmp_path):
    from sn_slicer import preparation

    _, settings, chunks = terminal_partition
    branch = chunks[2]
    settings = settings.model_copy(update={'record_state': False})
    audit = Audit(settings, tmp_path)
    calls = []

    def prepare(owner, options, log, pieces, layout, preformed_shell, **kwargs):
        assert owner.id == branch.id and layout == 1 and not preformed_shell
        assert len(pieces) == 2
        assert sum(piece.mesh.volume for piece, _ in pieces) == pytest.approx(branch.mesh.volume, abs=1e-6)
        assert all(piece.parent == branch.parent and len(piece.support_points) >= 3 for piece, _ in pieces)
        calls.append('complementary')
        raise PlanningError('FIELD_REQUIRES_SUPPORT', 'Witness a bounded early decline')

    def whole(*_args):
        calls.append('whole')
        raise PlanningError('FIELD_MESHER_PROCESS', 'Stop at the whole-chart entry')

    monkeypatch.setattr(preparation, '_prepare_chart_pieces', prepare)
    monkeypatch.setattr('sn_slicer.field_charts.prepare_field_chart', whole)
    try:
        with pytest.raises(PlanningError, match='Stop at the whole-chart entry'):
            next(preparation.chunk_paths(branch, settings, audit))
    finally:
        audit.close()
    assert calls == ['complementary', 'whole']
