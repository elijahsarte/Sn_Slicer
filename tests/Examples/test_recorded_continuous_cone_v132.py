"""Recorded horn witnesses: old cone overestimates and old contact hides body clearance."""
from tools.Examples.benchmark_continuous_cone_v132 import run


def test_recorded_cone_and_actual_bead_clearance_witnesses():
    data=run(benchmark=False)['poses']
    assert len(data)==2
    for row in data:
        assert row['old_hits']>row['exact_hits']>0
        assert row['old_nonexempt']==row['exact_nonexempt']==0
        assert row['modeled_beads_with_sampled_penetration']>0
        assert row['modeled_beads_with_sampled_body_clearance_violation']>0
        assert 0<row['minimum_sampled_body_signed_distance_mm']<.15
        assert row['tip_cut_mm']==.6
