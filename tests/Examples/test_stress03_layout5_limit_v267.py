"""Stress 03 chunk 002, layout 5, .266 run 20261220T004126-3e31621c."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import trimesh

from sn_slicer import meshing
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.field import RotationField


def test_all_six_oversized_replies_preserve_geometry_resource_failure(tmp_path, monkeypatch):
    # The worker returns counts only on overflow. Substitute the six actual
    # replies on a small boundary and exercise the production retry policy.
    counts = [110709, 52238, 52181, 110750, 52200, 110843]
    modes = []

    class Worker:
        def __init__(self, command, **kwargs):
            folder = Path(kwargs['cwd'])
            response = dict(status='cell_limit', count=counts[len(modes)], limit=50000)
            modes.append(command[-1] if len(command) > 6 else 'quality')
            (folder / 'response.json').write_text(json.dumps(response))
            self.returncode = 0

        def poll(self):
            return self.returncode

    def initialize(self, mesh, settings, audit, support, substrate, radial, fixed,
                   permutation, remaining, cache, matrix):
        meshing.tetrahedralize_variant(mesh, settings, audit, permutation, remaining)

    monkeypatch.setattr(meshing.subprocess, 'Popen', Worker)
    monkeypatch.setattr(RotationField, '_initialize', initialize)
    audit = SimpleNamespace(directory=tmp_path, checkpoint=lambda: None, emit=lambda *a, **kw: None)
    mesh = trimesh.creation.box()
    with pytest.raises(PlanningError) as failure:
        RotationField(mesh, Settings(), audit, substrate=mesh.copy(), _domain_cache={})
    assert failure.value.code == 'FIELD_CELL_LIMIT'
    details = failure.value.details
    assert modes == ['quality', 'unrefined', 'unrefined', 'quality', 'unrefined', 'quality']
    attempts = [a for v in details['mesh_variants'] for a in v['meshing_attempts']]
    assert [a['count'] for a in attempts] == counts
    assert all(a['limit'] == 50000 and a['code'] == 'FIELD_CELL_LIMIT' for a in attempts)
    assert details['phase'] == 'geometry_preparation'
    assert details['machine_printability'] == 'undetermined'
    assert details['kinematics_evaluated'] is False
