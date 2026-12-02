"""Recorded v144 production decline, not a native complementary-sector replay."""
from pathlib import Path
import json
D=json.loads((Path(__file__).parent/'fixtures/recorded_annular_v145.json').read_text())

def test_recorded_production_error_is_after_radial_gap_repair_and_local_meshing():
    by={e['sequence']:e for e in D['events']}
    assert by[1]['data']['algorithm_revision']=='2026-11-30.144'
    assert by[30594]['stage']=='annular_vector_gap_repaired'
    assert by[33821]['data']['vertices_before']==56
    assert by[44967]['data']['minimum_volume_ratio']<0
    assert 'Unable to determine overlay result geometry dimension' in by[45541]['data']['reason']
    assert by[427006]['stage']=='field_chart_selected'
    assert D['main']['code']=='SEGMENT_TIME_LIMIT' and D['main']['context']['contour']==1054
    assert D['worker']['code']=='MOTION_REUSE_DECLINED' and D['worker']['context']['contour']==471
