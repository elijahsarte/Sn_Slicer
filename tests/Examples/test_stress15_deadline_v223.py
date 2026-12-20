"""Stress 15 .221 retry, path 1000. Trigger deadline after a real rejected candidate.

Use .219 joints at the identical depth-two start, twice the half-stroke
amount, and the verified identical pre-path bead arrays. No collision trace
or timing equivalence is inferred from this support-only replay.
"""
from pathlib import Path
import json

import numpy as np
import pytest

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Settings, Machine
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner
import trimesh

FIX = Path(__file__).parent / 'fixtures'


def test_segment_deadline_retains_observed_candidate_support(tmp_path, monkeypatch):
    case = json.loads((FIX/'stress15_deadline_v223.json').read_text())
    seg = case['segment']
    with np.load(FIX/'stress15_anchor_v222.npz') as store:
        data = json.loads(str(store['metadata']))
        beads = list(zip(store['centers'], store['axes'], store['halves']))
    settings = Settings.model_validate(data['settings']).model_copy(update={
        'record_state': False, 'record_replay': False, 'visual_enabled': False})
    audit = Audit(settings, tmp_path)
    try:
        # Only document metadata is consumed before the segment search.
        doc = Document(trimesh.Trimesh(), 'segment', data['model_sha256'], np.zeros(3))
        p = Planner(doc, Machine.model_validate(data['machine']), settings, audit)
        p.support.beads.extend(beads)
        p.support.finish_bulk_load()
        p._path_support = p.support.frozen()
        p._context.update(chunk='chunk-001', layer=7, role='solid')
        p._path_index = 999
        p._in_edge_recovery = True
        p.q = np.array(case['q'])
        p.current_point = np.array(seg['start'])
        now = [0.]
        monkeypatch.setattr(audit, '_planning_clock', lambda: now[0])
        emit = audit.emit
        def expire(stage, *args, **kwargs):
            emit(stage, *args, **kwargs)
            if stage == 'motion_support_rejected':
                now[0] = settings.segment_time_limit + 1
                audit.checkpoint()
        monkeypatch.setattr(audit, 'emit', expire)
        with pytest.raises(PlanningError) as caught:
            p.print_segment(np.array(seg['end']), np.array(seg['normal']), np.array(seg['tangent']),
                            False, case['extrusion'], depth=seg['depth'])
        assert caught.value.code == case['code'] == 'SEGMENT_TIME_LIMIT'
        evidence = caught.value.details['last_support_rejection']
        assert evidence['depth'] == 2
        assert evidence['reason']['code'] == 'UNSUPPORTED_DEPOSITION'
        details = evidence['reason']['details']
        assert details['rejected_spans'][0]['reason'] == 'missing_end_anchor'
        assert details['support_material_scope'] == 'before_source_path'
        assert not p.plan.instructions
    finally:
        audit.close()


def test_observed_offset_candidate_and_nominal_raster_family():
    """Replay .223 end probe and .221 row independently of machine travel."""
    from sn_slicer.deposition_routes import BeadRouteSpace, _raster_endpoints_possible
    from sn_slicer.support import MaterialSupport

    case = json.loads((FIX/'stress15_deadline_v223.json').read_text())
    with np.load(FIX/'stress15_anchor_v222.npz') as store:
        data = json.loads(str(store['metadata']))
        settings = Settings.model_validate(data['settings'])
        support = MaterialSupport(settings, None)
        support.beads.extend(zip(store['centers'], store['axes'], store['halves']))
    support.finish_bulk_load()
    frozen = support.frozen()
    retry = case['retry']
    assert retry['code'] == 'SEGMENT_TIME_LIMIT'
    rejected = retry['rejection']
    assert rejected['depth'] == 1
    details = rejected['reason']['details']
    probe = details['missing_bridge_anchors']['end']
    axis = np.array(probe['build_direction'])
    top = np.array(details['points'][-1])
    h = details['layer_thickness_mm']
    np.testing.assert_allclose(top-axis*h/2, probe['point_mm'], rtol=0, atol=1e-12)
    assert np.linalg.norm(top-rejected['end']) > .02
    assert not frozen.contacts([top], [axis], h, anchors=True)[0]
    assert not frozen.contacts([top], [axis], h)[0]

    # Full nominal top line intercepted on the .221 retry before any
    # partial extrusion. Evaluate both signs even if travel would fail.
    up = np.array([0.,0.,1.])
    space = BeadRouteSpace(np.asarray(case['row']) - up*h/2, up,
                           np.array([-1.,0.,0.]), h, settings.line_width)
    tilts = [0., *space.tilts(settings.orientation_tolerance)]
    assert len(tilts) == 65
    for angle in tilts:
        normal, height, width = space.section(angle)
        assert width * height == pytest.approx(h * settings.line_width)
        line = space.point([0.,1.], angle)
        assert not _raster_endpoints_possible(frozen, line, normal, height, "solid")
        with pytest.raises(PlanningError) as caught:
            frozen.check_path(line, [normal,normal], height, 'solid', None)
        assert caught.value.code == 'UNSUPPORTED_DEPOSITION'
        assert caught.value.details['rejected_spans'][0]['reason'] == 'missing_end_anchor'
