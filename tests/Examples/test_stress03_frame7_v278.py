"""Stress 03 chunk 002 frame 7, .278 replay 20261220T032517-ad11cce7."""
import json
from pathlib import Path

from sn_slicer.field import _candidate_rejections


def test_recovered_domain_still_has_no_accepted_candidate_in_this_frame():
    rows = json.loads((Path(__file__).parent / 'fixtures/stress03_frame7_v278.json').read_text())
    records = []
    for method, strength, ratio, low, substrate, above, order in rows:
        assert above == (low >= substrate - .04)
        assert ratio <= .05 or not above
        assert order is None
        records.append(dict(method=method, strength=strength, finite=True,
                            minimum_volume_ratio=ratio, above_substrate=above,
                            supported_order=order))
    assert _candidate_rejections(records) == {'volume': 33, 'substrate': 6}
