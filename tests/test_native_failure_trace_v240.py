"""A failed worker must remain reproducible through nested partition errors."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing, preparation
from sn_slicer.__main__ import _failure_summary
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings


def test_aborted_worker_retains_exact_material_input_and_nested_cause(tmp_path, monkeypatch):
    events = []
    audit = SimpleNamespace(directory=tmp_path, checkpoint=lambda: None,
                            emit=lambda *a, **k: events.append(k['data']))
    outer = trimesh.creation.box([10.,10.,10.])
    cavity = trimesh.creation.box([2.,2.,2.])
    cavity.invert()
    mesh = trimesh.util.concatenate([outer,cavity])
    def abort(cmd, **kwargs):
        folder = Path(kwargs['cwd'])
        (tmp_path/'sent.npz').write_bytes((folder/'input.npz').read_bytes())
        kwargs['stdout'].write(b'worker abort')
        return SimpleNamespace(returncode=-6,poll=lambda: -6)
    monkeypatch.setattr(meshing.subprocess,'Popen',abort)
    with pytest.raises(PlanningError) as failure:
        meshing.tetrahedralize_variant(mesh,Settings(),audit,(1,2,0),[120.])
    exc = failure.value
    assert exc.code == 'FIELD_MESHER_PROCESS'
    exc.details['attachment_piece'] = 'branch-01'
    report = preparation._layout_decline(exc,2,audit)
    assert events[-1] == report
    assert report['exit_code'] == -6
    assert Path(report['native_diagnostic']).read_bytes() == b'worker abort'
    assert Path(report['input_mesh']).read_bytes() == (tmp_path/'sent.npz').read_bytes()
    with np.load(report['input_mesh']) as data:
        assert data['holes'].shape == (1,3)
        np.testing.assert_array_equal(data['vertices'],mesh.vertices[:,[1,2,0]])
    assert report['meshing_attempts'][0]['mode'] == 'quality'
    outer = PlanningError('FIELD_SEARCH_TIME_LIMIT','Initial chart expired',partition_failure=report)
    summary = _failure_summary(outer)
    assert 'Initial chart expired' in summary and 'branch-01' in summary and str(exc) in summary
