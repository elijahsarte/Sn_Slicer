"""Stress 03 chunk 002, layout 3. Check ordering independently of field solving."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import field_charts as charts
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings


def test_zero_depth_attachment_is_reached_before_fourth_rigid_trial(monkeypatch):
    # .253 run 20261219T232655-3e93bc7c expired in ordinary frame 3.
    # .256 frame replay in artifacts/v265/0.log measured these depths
    # from the saved source piece with its actual substrate and support.
    ordinary = [0., 0., .5215673368285452, 3.1052148442512335, 7.545199958533265,
                10.155795973830166, 16.281829405209496, 21.193114826957654,
                21.193114915528263, 23.602840547428105, 30.223347749586935,
                43.67579662122795, 46.2821795136304]
    attached = [0., 10.88635336780959]
    mesh = trimesh.creation.box()
    chunk = SimpleNamespace(mesh=mesh, substrate=mesh, support_points=mesh.vertices[:4], id='chunk-002')
    settings = Settings(allow_planar_fallback=False, field_search_time_limit=0)
    attempts = []

    def emit(stage, message, data):
        if stage == 'field_chart_proposal':
            attempts.append((data['proposal'], data['source_extent_below_attachment_mm']))

    def stop(*args, **kwargs):
        if len(attempts) == 4:
            raise PlanningError('FIELD_SEARCH_TIME_LIMIT', 'Four-trial replay boundary')
        raise PlanningError('FIELD_FOLD', 'Continue to next frame')

    monkeypatch.setattr(charts, 'chart_frames', lambda chunk: [(np.eye(4), h) for h in ordinary])
    monkeypatch.setattr(charts, 'attachment_frames', lambda *args: [(np.eye(4), h) for h in attached])
    monkeypatch.setattr(charts, 'RotationField', stop)
    audit = SimpleNamespace(emit=emit, checkpoint=lambda: None)
    with pytest.raises(PlanningError) as exc:
        charts.prepare_field_chart(chunk, settings, audit)
    assert exc.value.code == 'FIELD_SEARCH_TIME_LIMIT'
    assert attempts == [(0, 0.), (1, 0.), (13, 0.), (2, ordinary[2])]
