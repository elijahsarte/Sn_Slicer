"""Stress 01 .232 chunk-002 mesher abort traced to a zero-skin cut."""
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from sn_slicer.audit import Audit
from sn_slicer.chunks import decompose
from sn_slicer.config import Settings
from sn_slicer.geometry import load_document
from sn_slicer.meshing import _check_boundary_incidence


def test_all_branches_retain_closed_geometry_and_parent_attachment(tmp_path):
    with ZipFile(Path(__file__).resolve().parents[2]/'examples/stress_15.zip') as bundle:
        raw = bundle.read('stress_15/01.stl')
    assert hashlib.sha256(raw).hexdigest() == 'f1cae1ec6186391c590e4b2d603ef8e527a0bc0122f867aa16e5548f468f1c45'
    path = tmp_path/'01.stl'
    path.write_bytes(raw)
    source = load_document(path).mesh
    settings = Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit = Audit(settings,tmp_path/'trial')
    try:
        chunks = decompose(source,settings,audit)
    finally:
        audit.close()
    for chunk in chunks:
        _check_boundary_incidence(chunk.mesh)
        assert chunk.mesh.is_volume
        if chunk.parent:
            assert len(chunk.support_points) >= 3
            assert np.isfinite(chunk.support_points).all()
    assert sum(c.mesh.volume for c in chunks) == pytest.approx(source.volume,abs=1e-4)
    assert len(chunks) >= 13
