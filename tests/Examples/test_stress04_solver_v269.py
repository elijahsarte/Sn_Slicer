"""Stress 04 layout 2, chart 01, vertex 953. Native scheduler replay v290."""
from pathlib import Path
import subprocess
import sys


def test_height_repair_with_existing_highs_scheduler():
    # HiGHS owns a process-wide scheduler. Isolate initialization from pytest.
    subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True, timeout=90)


if __name__ == "__main__":
    import warnings

    import numpy as np
    from scipy.optimize import OptimizeWarning, linprog

    sys.path.insert(0, str(Path.cwd()))
    from sn_slicer.field_normals import propose_forward_heights

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        assert linprog([1.], options={"threads": 2}).success
    with np.load(Path(__file__).parent / "fixtures/stress04_heights_v251.npz") as data:
        x, c, w, f, det = (data[k] for k in ("original", "cells", "warped", "fixed", "old_det"))
    for anchor in (False, True):
        low = 0. if anchor else -.04
        proposal = propose_forward_heights(x, c, w, f, [dict(vertex=953)], low, .04, anchor=anchor)
        assert proposal is not None, anchor
        p, info = proposal
        np.testing.assert_array_equal(p[f], w[f])
        np.testing.assert_array_equal(p[:, :2], w[:, :2])
        assert p[:, 2].min() >= low
        assert 0 < info["maximum_height_change_mm"] <= .04
        assert (np.linalg.det(p[c[:, 1:]] - p[c[:, 0, None]]) / det > .05).all()
