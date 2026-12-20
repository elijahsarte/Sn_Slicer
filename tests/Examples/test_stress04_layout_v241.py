"""Stress 04 .238 chunk-003 layout 2, run 20261219T075628-e1878428.

Input recaptured on the isolated .239 replay. Direct native trials
reproduced SIGABRT then an internal recoversubfaces rejection. The test
substitutes both child outcomes so it never requires a native crash.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings


def test_aborted_quality_retries_same_boundary_and_keeps_rejection(tmp_path,monkeypatch):
    with np.load(Path(__file__).parent/'fixtures/stress04_layout_v241.npz') as data:
        mesh = trimesh.Trimesh(data['vertices'],data['faces'],process=False)
        holes = data['holes']
    assert mesh.is_volume and len(mesh.faces) == 7752 and holes.shape == (1,3)
    audit = SimpleNamespace(directory=tmp_path,checkpoint=lambda:None,emit=lambda *a,**k:None)
    calls = []
    def worker(command, **kw):
        folder = Path(kw['cwd'])
        with np.load(folder/'input.npz') as sent:
            np.testing.assert_array_equal(sent['vertices'],mesh.vertices)
            np.testing.assert_array_equal(sent['faces'],mesh.faces)
            np.testing.assert_array_equal(sent['holes'],holes)
        calls.append(command[-1])
        if len(calls) == 1:
            return SimpleNamespace(poll=lambda:-6,returncode=-6)
        (folder/'response.json').write_text(json.dumps(dict(
            status='error',message='Internal TetGen error within `recoversubfaces`.')))
        return SimpleNamespace(poll=lambda:0,returncode=0)
    monkeypatch.setattr(meshing.subprocess,'Popen',worker)
    remaining = [120.]
    with pytest.raises(PlanningError) as failure:
        meshing.tetrahedralize_variant(mesh,Settings(),audit,(0,1,2),remaining)
    assert calls == ['10000','unrefined']
    assert failure.value.code == 'FIELD_DOMAIN_RECOVERY'
    attempts = failure.value.details['meshing_attempts']
    assert attempts[0]['exit_code'] == -6 and Path(attempts[0]['input_mesh']).exists()
    assert attempts[1]['code'] == 'FIELD_DOMAIN_RECOVERY'
    assert 0. < remaining[0] < 120.
