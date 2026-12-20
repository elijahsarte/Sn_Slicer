"""Scalar reference for the field target and smoothing weight decisions."""
import numpy as np
import pytest

from sn_slicer.field_operators import assign_support_rotations
from sn_slicer.math3d import build_alignment_vectors, unit


@pytest.mark.parametrize('reentrant, angle', [(True, 60.), (False, 180.), (True, 0.)])
def test_selected_support_targets_match_scalar(reentrant, angle):
    rng = np.random.default_rng(221)
    source = rng.normal(size=(4108, 3))
    source[:8] = [[0, 0, -1], [0, 0, 1], [0, 1, 0], [1e-16, 0, -1],
                  [1e-8, 0, 1], [np.nextafter(1e-8, 0), 0, 1],
                  [np.nextafter(1e-8, 1), 0, 1], [1e200, -1e200, 0]]
    rows = np.arange(len(source)-1)
    rng.shuffle(rows)
    actual = source.copy()
    weights = np.full(len(source), .05)
    expected = source.copy()
    reference = weights.copy()
    for i in rows:
        expected[i] = build_alignment_vectors(unit(source[i]), angle)
        if np.linalg.norm(expected[i]) > 1e-8:
            reference[i] = 10 if reentrant else 1
    for first in range(0, len(rows), 4096):
        assign_support_rotations(actual, weights, rows[first:first+4096], angle, reentrant)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)
    np.testing.assert_array_equal(weights, reference)
