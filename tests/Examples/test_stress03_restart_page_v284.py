"""Stress 03 .283 motion 20261220T070713-781f646f, chunk 002, restart 20617.

Page 14388 starts at sphere 132154 and bead 21894. Rebase both offsets
to zero to decode it alone. Damage is injected only in the negative test.
"""
from pathlib import Path

import numpy as np
import pytest

from sn_slicer.resume_index import decode_pages


def page():
    path = Path(__file__).parent / 'fixtures/stress03_restart_page_v284.npz'
    with np.load(path) as data:
        return dict(data, sphere_start=0, bead_start=0, complete_geometry=True)


def test_real_page_round_trips_without_reorienting_deposits():
    saved = page()
    arrays = decode_pages([saved])
    assert [len(a) for a in arrays] == [87, 87, 48, 48, 48]
    for result, key in zip(arrays, ('centers', 'radii', 'bead_centers', 'bead_axes', 'bead_halves')):
        np.testing.assert_array_equal(result, saved[key])


@pytest.mark.parametrize('damage', ['zero', 'duplicate', 'scaled', 'shear'])
def test_malformed_bead_frame_cannot_enter_material_index(damage):
    saved = page()
    axes = saved['bead_axes'][21922 - 21894]
    if damage == 'zero':
        axes[:] = 0.
    elif damage == 'duplicate':
        axes[:, 1] = axes[:, 0]
    elif damage == 'scaled':
        axes[:, 2] *= .5
    else:
        axes[:, 1] += .1 * axes[:, 0]
    with pytest.raises(ValueError, match='bead frame'):
        decode_pages([saved])
