"""Geometry integrity for the new stress set; this is not a printability gate."""
import hashlib
import json
from pathlib import Path

import numpy as np

from sn_slicer.geometry import load_document


ROOT = Path(__file__).resolve().parents[2]
STRESS = ROOT / "examples" / "stress_25"


def test_stress_models_16_through_25_round_trip_as_closed_geometry():
    manifest = json.loads((STRESS / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_count"] == 10
    assert manifest["scope"].startswith("Geometry validation only")
    assert [model["id"] for model in manifest["models"]] == [
        f"{number:02d}" for number in range(16, 26)
    ]

    for record in manifest["models"]:
        path = STRESS / record["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        mesh = load_document(path).mesh
        assert mesh.is_volume
        assert len(mesh.split()) == 1
        assert np.allclose(mesh.extents, record["dimensions_mm"], atol=1e-3, rtol=0)
        assert abs(mesh.volume - record["volume_mm3"]) / mesh.volume <= 2e-5
        assert record["targets"]
