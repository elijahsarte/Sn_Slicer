"""Stress 03 .273 run 20261220T011055-62dd2d35 event 10693.
Chunk 002, nested layout 3, child 05/05, frame 5. Rebuilt on the
original .281 domain construction path, before the candidate retry.
"""
from pathlib import Path

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, advisory_geometry
from sn_slicer.config import Settings
from sn_slicer.field import RotationField


def test_close_overlap_rechecks_all_sections_with_real_parent(tmp_path, monkeypatch):
    pytest.importorskip('pyvista')
    pytest.importorskip('rtree')
    key = (1, 2, 0)
    with np.load(Path(__file__).parent / 'fixtures/stress03_phase_v282.npz') as z:
        settings = Settings.model_validate_json(str(z['settings']))
        source = trimesh.Trimesh(z['source_v'], z['source_f'], process=False)
        parent = trimesh.Trimesh(z['parent_v'], z['parent_f'], process=False)
        cache = {key: (source, z['points'], z['cells'], z['near'])}
        support, matrix = z['support'], z['matrix']
    field = RotationField.__new__(RotationField)
    field._contact_mode = 'preserve'
    field._defer_large_repairs = True
    field._has_deferred_repairs = False
    audit = Audit(settings, tmp_path)
    attempts = []
    original = audit.set_state

    def capture(name, value):
        if name == 'field_attempts':
            attempts.extend(value)
        return original(name, value)

    monkeypatch.setattr(audit, 'set_state', capture)
    try:
        with advisory_geometry():
            field._initialize(source, settings, audit, support, parent, False, None,
                              key, [0.], cache, matrix)
    finally:
        audit.close()
    failed = next(r for r in attempts if isinstance(r['solver'], dict)
                  and r['solver'].get('distance_smoothing') == .01
                  and r['solver'].get('build_coordinate_scale') == 2.)
    section = failed['unsupported_section']
    assert section['excess_area_mm2'] == pytest.approx(.20521698901717755, abs=1e-7)
    assert section['parent_contact_tested'] and not failed['accepted']
    assert not any(r['accepted'] for r in attempts[:-1])
    last = attempts[-1]
    assert last['solver']['build_coordinate_scale'] == 1.95
    assert last['supported_order'] and last['accepted'] and last['above_substrate']
    assert last['minimum_volume_ratio'] > .05
    assert np.all(np.einsum('ij,ikj->ik', field.normals, field.vertex_normals[field.cells]) > 1e-6)
