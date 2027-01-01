"""Dimensionless movement tolerance and conservative trace gates."""
from types import SimpleNamespace
import numpy as np
import pytest
from sn_slicer.config import Settings
from sn_slicer.position_budget import scaled_position_tolerance, global_position_tolerance, position_budget, trace_limit, length_ok


@pytest.mark.parametrize('length', [1e-6,.01464,.08782,1.,10.,100.])
def test_position_tolerance_scales_and_remains_capped(length):
    settings=Settings(position_tolerance=.08,segment_position_tolerance_factor=.025)
    assert scaled_position_tolerance(settings,length)==min(.08,max(settings.minimum_deposition_tolerance_mm,.025*length))


def test_nested_budgets_are_private_and_restore_after_exception():
    original=Settings(position_tolerance=.08,segment_position_tolerance_factor=.025)
    p=SimpleNamespace(settings=original); other=SimpleNamespace(settings=original)
    with position_budget(p,1.) as outer:
        assert outer==.025 and p.settings.position_tolerance==.025
        assert global_position_tolerance(p)==.08
        assert other.settings is original and original.position_tolerance==.08
        try:
            with position_budget(p,.01) as inner:
                assert inner==.00025 and p.settings.position_tolerance==.00025
                raise RuntimeError('deliberate speculative failure')
        except RuntimeError:pass
        assert p.settings.position_tolerance==.025
        assert global_position_tolerance(p)==.08
    assert p.settings is original
    assert not hasattr(p,'_global_position_tolerance')
    assert global_position_tolerance(p)==.08


def test_legacy_mode_does_not_copy_or_tighten():
    s=Settings(segment_position_tolerance_factor=0.,position_tolerance=.08)
    p=SimpleNamespace(settings=s)
    with position_budget(p,.01464):
        assert p.settings is s
        assert trace_limit(s,.25)==.25
        assert length_ok(s,.70)


def test_trace_budget_does_not_add_absolute_chord_allowance():
    p=SimpleNamespace(settings=Settings(segment_position_tolerance_factor=.025))
    with position_budget(p,.01464) as cap:
        assert cap==pytest.approx(.025*.01464)
        assert trace_limit(p.settings,.33)==cap
        assert length_ok(p.settings,.95) and length_ok(p.settings,1.05)
        assert not length_ok(p.settings,.949999)
        assert not length_ok(p.settings,1.050001)


@pytest.mark.parametrize('factor',[.001,.025,.05,.10,.20])
def test_two_endpoint_offsets_and_length_gate(factor):
    p=SimpleNamespace(settings=Settings(position_tolerance=.08,segment_position_tolerance_factor=factor))
    length=.01464
    with position_budget(p,length) as tolerance:
        start=tolerance;end=length-tolerance
        ratio=(end-start)/length
        assert ratio==pytest.approx(1.-2*max(factor,p.settings.minimum_deposition_tolerance_mm/length))
        assert length_ok(p.settings,ratio)==(.95<=ratio<=1.05)


def test_saved_jobs_preserve_legacy_factor_but_new_settings_default_to_calibrated():
    from sn_slicer.config import settings_from_saved
    assert Settings().segment_position_tolerance_factor == .005
    assert settings_from_saved({'position_tolerance':.08}).segment_position_tolerance_factor == 0.
    assert settings_from_saved({'position_tolerance':.08,'segment_position_tolerance_factor':.025}).segment_position_tolerance_factor == .025
