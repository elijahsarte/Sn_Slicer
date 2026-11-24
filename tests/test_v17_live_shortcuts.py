"""Pure-unit regressions for safe live edits and secondary discovery (v17)."""
from types import SimpleNamespace

import pytest

from sn_slicer.config import Settings
from sn_slicer.runtime_options import LIVE_SLICING_OPTIONS, validate_live_change
from sn_slicer.shortcut_discovery import _partition, ShortcutDiscovery
from sn_slicer.audit import Audit


def test_runtime_options_include_shortcut_and_motion_speeds_only():
    assert LIVE_SLICING_OPTIONS == {'fast_slicing', 'print_speed', 'travel_speed'}
    settings = Settings()
    assert validate_live_change(settings, 'fast_slicing', False).fast_slicing is False
    assert validate_live_change(settings, 'print_speed', 53.5).print_speed == 53.5
    for key, value in [('layer_height', 0.2), ('parallel_slicing', True), ('hollow', False),
                       ('machine', None), ('line_width', 0.5)]:
        with pytest.raises(ValueError):
            validate_live_change(settings, key, value)
    with pytest.raises(ValueError):
        validate_live_change(settings, 'print_speed', 0)


def test_live_changes_are_queued_and_applied_only_at_checkpoint(tmp_path):
    settings = Settings(record_state=False, run_directory=str(tmp_path))
    audit = Audit(settings, directory=tmp_path)
    try:
        initial = settings.fast_slicing
        audit.request_runtime_option('fast_slicing', not initial)
        audit.request_runtime_option('travel_speed', 86.0)
        assert settings.fast_slicing == initial
        assert settings.travel_speed != 86.0
        audit.checkpoint()
        assert settings.fast_slicing == (not initial)
        assert settings.travel_speed == 86.0
    finally:
        audit.close()


def test_secondary_worker_partitions_variable_and_homogeneous_slabs():
    intervals = [SimpleNamespace(bottom=4., top=8., first_layer=10, last_layer=18,
                                 section=SimpleNamespace(geoms=[1])),
                 SimpleNamespace(bottom=12., top=15., first_layer=25, last_layer=34,
                                 section=SimpleNamespace(geoms=[1, 2]))]
    slabs = _partition((0., 20.), intervals, .4)
    assert [slab['type'] for slab in slabs] == [
        'variable','homogeneous','variable','homogeneous','variable']
    assert slabs[0]['bottom_mm'] == 0 and slabs[-1]['top_mm'] == 20.
    assert slabs[3]['islands'] == 2


def test_secondary_worker_does_not_launch_when_shortcuts_disabled():
    fake_chunk = SimpleNamespace(id='x', mesh=SimpleNamespace(vertices=[], faces=[]))
    fake_audit = SimpleNamespace(emit=lambda *args, **kwargs: None)
    discovery = ShortcutDiscovery([fake_chunk], Settings(fast_slicing=False), fake_audit)
    try:
        assert discovery.enabled is False
        assert discovery.executor is None
        assert discovery.take('x') is None
    finally:
        discovery.close()


def test_parallel_motion_speeds_lock_but_shortcut_toggle_remains_live():
    settings = Settings(parallel_slicing=True)
    assert validate_live_change(settings, 'fast_slicing', False).fast_slicing is False
    for key in ('print_speed', 'travel_speed'):
        with pytest.raises(ValueError, match='parallel'):
            validate_live_change(settings, key, 45.)
