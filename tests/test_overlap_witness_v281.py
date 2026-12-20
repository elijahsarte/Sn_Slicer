from sn_slicer.field import _minimum_excess_witness


def test_missing_sections_and_unevaluated_order_have_no_witness():
    assert _minimum_excess_witness([None, {}, dict(supported_order=False),
        dict(supported_order=None, unsupported_section=dict(excess_area_mm2=1.))]) is None


def test_first_equal_finite_excess_retained_without_solver_arrays():
    rows = [dict(supported_order=False, unsupported_section=dict(excess_area_mm2=value),
                 solver=dict(repair=[1], distance_smoothing=.1))
            for value in (float('nan'), -1., 2., 1., 1.)]
    result = _minimum_excess_witness(rows)
    assert result['candidate_index'] == 3
    assert result['distance_smoothing'] == .1
    assert 'repair' not in result and 'solver' not in result
