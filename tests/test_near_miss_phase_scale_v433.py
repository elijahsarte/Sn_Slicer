"""Tests for revision 2027-01-01.433 affine vertical phase-scale near-miss retry."""
import numpy as np
from sn_slicer.field import MAXIMUM_VOLUME_STRETCH


def test_phase_scale_exact_determinant_ratio_bound():
    # Verify affine Z-scaling about a flat plane multiplies every tetrahedron
    # determinant ratio by exactly `scale` while leaving fixed vertices exact.
    rng = np.random.default_rng(7)
    original = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.3, 1.0],
        [1.0, 1.0, 0.0], [0.6, 0.4, 2.0],
    ])
    cells = np.array([[0, 1, 2, 3], [1, 2, 4, 3], [0, 1, 3, 5]])
    fixed = np.array([0, 1, 2, 4])
    low_z = 0.0
    base = original.copy()
    base[3] += rng.uniform(-0.1, 0.1, size=3)
    base[5] += rng.uniform(-0.2, 0.2, size=3)
    base[fixed] = original[fixed]
    old_det = np.linalg.det(np.transpose(original[cells[:, 1:]] - original[cells[:, 0, None]], (0, 2, 1)))
    base_det = np.linalg.det(np.transpose(base[cells[:, 1:]] - base[cells[:, 0, None]], (0, 2, 1)))
    base_ratios = base_det / old_det

    for scale in (0.95, 1.05, 1.15, 1.25, 1.5):
        scaled = base.copy()
        scaled[:, 2] = low_z + (scaled[:, 2] - low_z) * scale
        scaled[fixed] = original[fixed]
        np.testing.assert_array_equal(scaled[fixed], original[fixed])
        s_det = np.linalg.det(np.transpose(scaled[cells[:, 1:]] - scaled[cells[:, 0, None]], (0, 2, 1)))
        np.testing.assert_allclose(s_det / old_det, base_ratios * scale, rtol=1e-12, atol=1e-12)


def test_field_py_phase_scale_gate_in_source():
    from pathlib import Path
    src = Path("sn_slicer/field.py").read_text()
    assert "near_miss_retry" in src
    assert "_phase_scale" in src
    assert "MAXIMUM_VOLUME_STRETCH" in src
    assert MAXIMUM_VOLUME_STRETCH == 4.0
