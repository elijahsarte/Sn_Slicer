"""Bounded chart search should rank every direction on the same scale."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import field_charts as charts
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings


@pytest.mark.parametrize("planar", [False, True])
def test_rank_attachment_against_ordinary_frames_without_renumbering(monkeypatch, planar):
    mesh = trimesh.creation.box()
    chunk = SimpleNamespace(mesh=mesh, substrate=mesh, support_points=mesh.vertices[:4], id='branch')
    settings = Settings(allow_planar_fallback=planar, field_search_time_limit=0)
    frames, planar_calls = [], []

    def emit(stage, message, data):
        if stage == 'field_chart_proposal':
            frames.append(data['proposal'])

    def reject(*args, **kwargs):
        raise PlanningError('FIELD_FOLD', 'Synthetic rejection')

    def preflight(chunk, settings, audit, proposals, start_number=0):
        planar_calls.append((start_number, len(proposals)))

    def candidates(*extent):
        return [(np.eye(4), h) for h in extent]

    monkeypatch.setattr(charts, 'chart_frames', lambda chunk: candidates(0., .5, 3.))
    monkeypatch.setattr(charts, 'attachment_frames', lambda *args: candidates(0., .5, 5.))
    monkeypatch.setattr(charts, 'RotationField', reject)
    monkeypatch.setattr(charts, 'planar_chart', preflight)
    audit = SimpleNamespace(emit=emit, checkpoint=lambda: None)
    with pytest.raises(PlanningError) as exc:
        charts.prepare_field_chart(chunk, settings, audit)
    assert frames == [0, 3, 1, 4, 2, 5]
    assert [r['frame'] for r in exc.value.details['rigid_chart_attempts']] == ['original', *frames]
    assert planar_calls == ([(0, 3), (3, 1), (4, 1), (5, 1)] if planar else [])
