from types import SimpleNamespace
import pytest
from sn_slicer.deposition_recovery import direct_profile_probe_seconds

@pytest.mark.parametrize('segment,count,expected',[(30,1,3),(30,2,6),(30,6,18),(30,10,30),(30,100,30),(5,1,1),(5,3,3),(5,8,5),(0.5,6,.5)])
def test_direct_probe_budget_scales_with_actual_profile_intervals(segment,count,expected):
    assert direct_profile_probe_seconds(SimpleNamespace(segment_time_limit=segment),count)==pytest.approx(expected)
