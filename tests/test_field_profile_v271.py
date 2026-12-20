"""Sparse field work must be visible beyond aggregate chart initialization."""
import json

import numpy as np
from scipy.sparse import eye

from sn_slicer.field import lsqr, spsolve
from sn_slicer.field_operators import DirectLeastSquares
from sn_slicer.performance import Performance, _active, timed


def test_sparse_field_calls_are_separate_from_initialize(tmp_path):
    matrix = eye(1024, format='csc')
    rhs = np.ones((1024, 3))

    @timed('field.initialize')
    def solve():
        direct = DirectLeastSquares(matrix)
        np.testing.assert_array_equal(direct.solve(rhs), rhs)
        np.testing.assert_array_equal(spsolve(matrix, rhs), rhs)
        np.testing.assert_allclose(lsqr(matrix, rhs[:, 0])[0], rhs[:, 0])

    profile = Performance(tmp_path)
    token = _active.set(profile)
    try:
        solve()
    finally:
        _active.reset(token)
    profile.write()
    operations = json.loads((tmp_path / 'performance.json').read_text())['operations']
    parent = operations['field.initialize']
    children = [operations['field.' + key] for key in
                ('direct_factor', 'direct_solve', 'rotation_solve', 'compatibility_lsqr')]
    assert all(row['calls'] == 1 for row in children)
    assert abs(parent['inclusive_s'] - parent['exclusive_s']
               - sum(row['inclusive_s'] for row in children)) < 1e-7
