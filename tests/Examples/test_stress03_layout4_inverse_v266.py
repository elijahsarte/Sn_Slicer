"""Layout 4 of Stress 03 chunk 002, first piece.

Run 20261220T002839-3100bf85 events 23 and 28 reported cells 45536 and
45612. Native replay 20261220T003928-2a33a80b captured the same ordered
vertices in all cyclic domains, including cell 45606 of the final one.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.field import _check_source_inverse


def test_repeated_sliver_reports_replayable_error_after_json_roundtrip():
    points = np.load(Path(__file__).parent / 'fixtures/stress03_layout4_inverse_v266.npy')
    edges = points[1:] - points[0]
    singular = np.linalg.svd(edges, compute_uv=False)
    assert singular[-1] > 3 * np.finfo(float).eps * singular[0]
    with pytest.raises(PlanningError) as failure:
        _check_source_inverse(np.stack([np.eye(3), edges, np.eye(3)]))
    assert failure.value.code == 'FIELD_DOMAIN_CONDITIONING'
    details = json.loads(json.dumps(failure.value.details, allow_nan=False))
    assert details['cells'] == [1] and details['bad_cells'] == 1
    witness = details['inverse_witness']
    assert witness['cell'] == 1
    np.testing.assert_array_equal(witness['edges'], edges)
    assert witness['maximum_error'] > 1e-7
    with pytest.raises(PlanningError) as replay:
        _check_source_inverse(np.array([witness['edges']]))
    assert replay.value.details['inverse_witness']['maximum_error'] == witness['maximum_error']
