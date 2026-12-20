import numpy as np
import pytest

from sn_slicer.resume_index import decode_pages


def page(start, count):
    return dict(sphere_start=0, bead_start=start, centers=[], radii=[],
                bead_centers=np.zeros((count, 3)), bead_halves=np.ones((count, 3)),
                bead_axes=np.tile(np.eye(3), (count, 1, 1)))


def test_empty_pages_and_axis_signs_are_preserved():
    last = page(0, 2)
    last['bead_axes'][0, :, 1] *= -1
    last['bead_axes'][1, 0, 1] = 1e-9
    result = decode_pages([page(0, 0), last])
    np.testing.assert_array_equal(result[3], last['bead_axes'])


def test_large_finite_value_across_page_and_batch_boundary_is_rejected():
    last = page(4095, 3)
    last['bead_axes'][1, 2, 0] = np.finfo(float).max
    with np.errstate(all='raise'), pytest.raises(ValueError, match='bead frame at index 4096'):
        decode_pages([page(0, 4095), last])
