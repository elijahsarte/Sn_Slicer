import numpy as np

from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.field import RotationField


class _Audit:
    def checkpoint(self):
        pass

    def emit(self, *args, **kwargs):
        pass


def test_hopeless_substrate_order_skips_redundant_permutations(monkeypatch):
    seen = []

    def fake_init(self, mesh, settings, audit, support_points, substrate, radial, fixed_region,
                  permutation, remaining, domain_cache=None, chart_to_source=None):
        seen.append(permutation)
        raise PlanningError(
            "FIELD_SUBSTRATE_ORDER",
            "Below substrate",
            candidates=[
                {
                    "finite": True,
                    "minimum_volume_ratio": 0.8,
                    "minimum_z": -5.0,
                    "support_minimum_z": 0.0,
                }
            ],
        )

    monkeypatch.setattr(RotationField, "_initialize", fake_init)
    settings = Settings(record_state=False)
    try:
        RotationField(None, settings, _Audit(), _contact_mode="preserve")
    except PlanningError as exc:
        assert exc.code == "FIELD_SUBSTRATE_ORDER"
    else:
        raise AssertionError("Expected FIELD_SUBSTRATE_ORDER")
    assert seen == [(0, 1, 2)]


def test_borderline_substrate_order_still_retries_permutations(monkeypatch):
    seen = []

    def fake_init(self, mesh, settings, audit, support_points, substrate, radial, fixed_region,
                  permutation, remaining, domain_cache=None, chart_to_source=None):
        seen.append(permutation)
        raise PlanningError(
            "FIELD_SUBSTRATE_ORDER",
            "Slightly below substrate",
            candidates=[
                {
                    "finite": True,
                    "minimum_volume_ratio": 0.8,
                    "minimum_z": -0.05,
                    "support_minimum_z": 0.0,
                }
            ],
        )

    monkeypatch.setattr(RotationField, "_initialize", fake_init)
    settings = Settings(record_state=False)
    try:
        RotationField(None, settings, _Audit(), _contact_mode="preserve")
    except PlanningError as exc:
        assert exc.code == "FIELD_SUBSTRATE_ORDER"
    else:
        raise AssertionError("Expected FIELD_SUBSTRATE_ORDER")
    assert seen == [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
