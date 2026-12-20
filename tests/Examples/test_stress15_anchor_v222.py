"""Replay .219 run 20261219T065634-59eb6f96, chunk 001, layer 7, contour 999.

The journal supplies all 3890 frozen bead solids and the final accepted
joints. Recompute the held-posture endpoint and samples from the failed
depth-three segment. The bed is outside the tested height interval.
"""
from pathlib import Path
import json
import numpy as np
import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.config import Machine, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.support import MaterialSupport


def test_missing_end_anchor_after_real_raster_prefix():
    with np.load(Path(__file__).parent / 'fixtures/stress15_anchor_v222.npz') as archive:
        data = json.loads(str(archive['metadata']))
        settings = Settings.model_validate(data['settings'])
        support = MaterialSupport(settings, None)
        support.beads.extend(zip(archive['centers'], archive['axes'], archive['halves']))
    assert len(support.beads) == 3890
    support.finish_bulk_load()
    frozen = support.frozen()
    k = Kinematics(Machine.model_validate(data['machine']))
    seg, recorded = data['segment'], data['failure']
    q = np.array(data['start_q'])
    end = k.generic_ik.affine_continuation(*[np.array(seg[key]) for key in ('end','normal','tangent')],
                                           q, settings)
    points, normals = k.part_poses(np.linspace(q, end.pose.q, 13))
    np.testing.assert_allclose(points[[0,-1]], [seg['start'], seg['end']], atol=1e-10, rtol=0)
    with pytest.raises(PlanningError) as caught:
        frozen.check_path(points, normals, .4, 'solid', None)
    assert caught.value.code == 'UNSUPPORTED_DEPOSITION'
    d = caught.value.details
    for key in ('samples','direct_contact_samples','unsupported_samples','first_unsupported_sample'):
        assert d[key] == recorded[key]
    np.testing.assert_allclose(d['points'], recorded['points'], atol=1e-10, rtol=0)
    assert d['rejected_spans'][0]['reason'] == 'missing_end_anchor'
    assert d['rejected_spans'][0]['span_mm'] == pytest.approx(recorded['rejected_spans'][0]['span_mm'])
    probe = d['missing_bridge_anchors']['end']
    np.testing.assert_allclose(probe['point_mm'], points[-1] - .2*normals[-1], atol=1e-12)
    assert probe['lateral_limit_mm'] == pytest.approx(.245)
    assert probe['axial_limit_mm'] == pytest.approx(.02)
