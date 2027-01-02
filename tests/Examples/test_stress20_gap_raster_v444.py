"""Model 20's recorded layer-14 adaptive-gap raster limit.

The fixture captures the exact target polygon and four existing paths from
run 20270102T075307-4acc742b (algorithm .442). A current .443 geometry-only
replay reproduced GAP_PIXEL_LIMIT at 1159x1159 pixels and 0.0175 mm pitch.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely import from_wkb
from shapely.geometry import LineString

from sn_slicer.audit import Audit
from sn_slicer.config import Settings
from sn_slicer.gap_fill import gap_paths


FIXTURES = Path(__file__).parent / "fixtures" / "stress20_gap_raster_v444"
RECORD = json.loads((FIXTURES / "manifest.json").read_text())


def test_recorded_large_gap_raster_generates_checked_paths(tmp_path):
    assert RECORD["recorded_run"] == "20270102T075307-4acc742b"
    assert RECORD["recorded_revision"] == "2027-01-01.442"
    assert RECORD["reproduced_error"]["code"] == "GAP_PIXEL_LIMIT"
    assert RECORD["reproduced_error"]["details"]["dimensions"] == [1159.0, 1159.0]
    assert RECORD["reproduced_error"]["details"]["pitch_mm"] == 0.0175

    geometry = RECORD["captured_call"]
    target = from_wkb((FIXTURES / "target.wkb").read_bytes())
    with np.load(FIXTURES / "existing_paths.npz", allow_pickle=False) as fixture:
        points = fixture["points"]
        offsets = fixture["offsets"]
    assert len(offsets) - 1 == geometry["existing_path_count"] == 4
    assert len(points) == geometry["existing_point_count"] == 887
    assert target.geom_type == geometry["geometry_type"]
    assert abs(target.area - geometry["area_mm2"]) < 1e-10
    assert np.allclose(target.bounds, geometry["bounds_mm"], rtol=0, atol=1e-12)

    existing = [
        SimpleNamespace(points=points[offsets[i] : offsets[i + 1]])
        for i in range(len(offsets) - 1)
    ]
    gap = geometry["gap_settings"]
    settings = Settings(
        line_width=gap["line_width_mm"],
        chord_tolerance=gap["chord_tolerance_mm"],
        gap_min_width_ratio=gap["gap_min_width_ratio"],
        adaptive_gap_fill=gap["adaptive_gap_fill"],
        record_state=False,
        record_replay=False,
        visual_enabled=False,
    )
    audit = Audit(settings, tmp_path)
    try:
        paths = gap_paths(target, existing, settings, audit)
    finally:
        audit.close()

    assert paths
    for path_points, widths in paths:
        assert len(widths) == len(path_points) - 1
        assert np.isfinite(path_points).all()
        assert np.all(widths >= settings.line_width * settings.gap_min_width_ratio * (1 - 1e-8))
        for start, end, width in zip(path_points[:-1], path_points[1:], widths):
            footprint = LineString([start, end]).buffer(width / 2, quad_segs=32)
            assert target.covers(footprint)
