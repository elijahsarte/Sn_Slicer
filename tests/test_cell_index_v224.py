"""Array and stream bulk loading must preserve ordered native R-tree hits."""
import numpy as np
import pytest
from rtree import index

from sn_slicer.field_spacing import cell_bounds_index


@pytest.mark.parametrize('count', [1, 17, 500])
def test_native_cells_match_stream_and_missing_array_api(monkeypatch, count):
    rng = np.random.default_rng(224)
    lower = rng.integers(-4, 5, (count, 6))[:, ::2][::-1]
    upper = np.asfortranarray(lower + rng.integers(0, 3, (count, 3)), dtype=np.float32)
    if count > 1:
        lower[-1], upper[-1] = lower[0], upper[0]
    native = cell_bounds_index(lower, upper)
    monkeypatch.delattr(index, 'IndexArrayHandle', raising=False)
    stream = cell_bounds_index(lower, upper)
    try:
        assert len(native) == len(stream) == count
        for point in np.vstack((lower, upper, np.zeros(3))):
            query = tuple(point) * 2
            actual = list(native.intersection(query))
            assert actual == list(stream.intersection(query))
            expected = np.flatnonzero(((lower <= point) & (point <= upper)).all(axis=1))
            np.testing.assert_array_equal(sorted(actual), expected)
    finally:
        native.close()
        stream.close()
