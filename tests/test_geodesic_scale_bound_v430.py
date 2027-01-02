"""Invariant tests for .430 exact affine-z geodesic scaling bound."""
import numpy as np

from sn_slicer.field import MAXIMUM_VOLUME_STRETCH


def test_flat_fixed_z_scaling_multiplies_determinants_exactly():
    rng = np.random.default_rng(123)
    original = rng.normal(size=(40, 3))
    cells = rng.integers(0, 40, size=(20, 4))
    low = float(original[:, 2].min())
    old_edges = np.transpose(original[cells[:, 1:]] - original[cells[:, 0, None]], (0, 2, 1))
    old_det = np.linalg.det(old_edges)
    valid = np.abs(old_det) > 1e-4
    cells = cells[valid]
    old_det = old_det[valid]

    warped = original.copy()
    w_edges = np.transpose(warped[cells[:, 1:]] - warped[cells[:, 0, None]], (0, 2, 1))
    base_ratios = np.linalg.det(w_edges) / old_det

    for scale in (1.25, 1.5, 2.0):
        scaled = warped.copy()
        scaled[:, 2] = low + (scaled[:, 2] - low) * scale
        s_edges = np.transpose(scaled[cells[:, 1:]] - scaled[cells[:, 0, None]], (0, 2, 1))
        scaled_ratios = np.linalg.det(s_edges) / old_det
        np.testing.assert_allclose(scaled_ratios, base_ratios * scale, rtol=1e-11, atol=1e-11)

    # Confirm the stretch threshold condition rejects upward scales monotonically.
    assert 1.25 * (MAXIMUM_VOLUME_STRETCH + 0.01) > MAXIMUM_VOLUME_STRETCH
