"""Replay the actual .214 native replies for chunk-002 geometry preflight.

Run 20261219T062055-5aedc478, events 23218–23226, repository stress_15/03.stl.
Only the child process is substituted. Parent validation uses the original
conditioned boundary, all nodes and cells, and the recorded overflow counts.
"""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Settings
from sn_slicer.meshing import MeshingAllowance, tetrahedralize_variant


@pytest.mark.parametrize('index,permutation,overflows', [
    (0, (0, 1, 2), {'quality': 63049, 'normalized-quality': 64075}),
    (1, (1, 2, 0), {'normalized-quality': 64791, 'quality': 63076}),
])
def test_mesh_variant_preserves_rank_failure(tmp_path, monkeypatch, index, permutation, overflows):
    fixture = Path(__file__).parent / 'fixtures' / 'stress03_mesh_v215.npz'
    with np.load(fixture) as data:
        mesh = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
        points, cells = data[f'points{index}'], data[f'cells{index}']
        bad = data[f'bad_cells{index}']
    modes = []

    class Reply:
        returncode = 0

        def poll(self):
            return 0

    native = subprocess.Popen

    def replay(command, **kwargs):
        if len(command) < 6 or Path(command[2]).name != 'meshing_worker.py':
            return native(command, **kwargs)
        folder = Path(command[3])
        mode = command[6] if len(command) == 7 else 'quality'
        modes.append(mode)
        with np.load(folder / 'input.npz') as sent:
            np.testing.assert_array_equal(sent['vertices'], mesh.vertices[:, permutation])
            np.testing.assert_array_equal(sent['faces'], mesh.faces)
        if mode == 'unrefined':
            np.savez(folder / 'output.npz', points=points, cells=cells)
            result = {'status': 'ok'}
        else:
            result = {'status': 'cell_limit', 'count': overflows[mode], 'limit': 50000}
        (folder / 'response.json').write_text(json.dumps(result))
        return Reply()

    monkeypatch.setattr(subprocess, 'Popen', replay)
    settings = Settings(record_state=False, record_replay=False)
    audit = Audit(settings, tmp_path)
    allowance = MeshingAllowance(settings.field_meshing_time_limit)
    allowance.quality_overflowed = bool(index)
    try:
        with pytest.raises(PlanningError) as exc:
            tetrahedralize_variant(mesh, settings, audit, permutation, allowance)
        assert exc.value.code == 'FIELD_CELL_LIMIT'
        assert modes == (['quality', 'unrefined', 'normalized-quality'] if not index else
                         ['unrefined', 'normalized-quality', 'quality'])
        attempts = exc.value.details['meshing_attempts']
        assert [row['mode'] for row in attempts] == modes
        for row in attempts:
            if row['mode'] == 'unrefined':
                assert row['code'] == 'FIELD_DOMAIN_CONDITIONING'
                with np.load(row['diagnostic']) as saved:
                    np.testing.assert_array_equal(saved['bad_cells'], bad)
            else:
                assert row['code'] == 'FIELD_CELL_LIMIT'
                assert row['count'] == overflows[row['mode']]
                assert row['limit'] == 50000
    finally:
        audit.close()
