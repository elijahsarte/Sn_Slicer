from sn_slicer.field import _candidate_rejections


def test_first_failed_gate_only_and_unrelated_candidates_ignored():
    good = dict(finite=True, minimum_volume_ratio=.051, above_substrate=True,
                normal_coherent=True, supported_order=True)
    rows = [good, 2, {}, dict(finite=True),
            dict(good, finite=False, minimum_volume_ratio=0.),
            dict(good, minimum_volume_ratio=.05, above_substrate=False),
            dict(good, above_substrate=False, normal_coherent=False),
            dict(good, normal_coherent=False, supported_order=None),
            dict(good, section_error={"code": "OPEN_CONTOUR"}, supported_order=None),
            dict(good, supported_order=False)]
    assert _candidate_rejections(rows) == dict(nonfinite=1, volume=1, substrate=1,
                                               forward_normal=1, open_contour=1, layer_overlap=1)


def test_first_terminal_overlap_still_reaches_chart_history(monkeypatch):
    from types import SimpleNamespace

    import pytest

    from sn_slicer.audit import PlanningError
    from sn_slicer.config import Settings
    from sn_slicer.field import RotationField
    from sn_slicer.field_charts import _chart_rejection

    def reject(*args, **kwargs):
        row = dict(finite=True, minimum_volume_ratio=.1, above_substrate=True, supported_order=False)
        raise PlanningError('FIELD_REQUIRES_SUPPORT', 'failed overlap', candidates=[row])

    monkeypatch.setattr(RotationField, '_initialize', reject)
    with pytest.raises(PlanningError) as failure:
        RotationField(None, Settings(), SimpleNamespace())
    record = _chart_rejection('original', failure.value)
    assert len(record['mesh_variants']) == 1
    assert record['mesh_variants'][0]['candidate_rejections'] == {'layer_overlap': 1}
