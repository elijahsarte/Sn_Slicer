"""Native end-to-end geometry preparation gate for the real Stress03 failure.
Not a synthetic layout test. The full native chart has not yet been verified.
This test is intentionally allowed to fail when the real chart remains unprintable.
"""
import json
from pathlib import Path
import numpy as np
import pytest
import trimesh
FIX=Path(__file__).parent/'fixtures'

def test_recorded_chunk002_generates_prepared_paths(tmp_path):
    for dependency in ('manifold3d','rtree','tetgen','pyvista','meshio'):
        pytest.importorskip(dependency)
    from sn_slicer.audit import Audit
    from sn_slicer.config import Settings
    from sn_slicer.chunks import decompose
    from sn_slicer.preparation import chunk_paths
    manifest=json.loads((FIX/'stress03_native_settings_v107.json').read_text())
    settings=Settings.model_validate(manifest['settings']).model_copy(update={'record_state':False,'record_replay':False,'performance_profiling':False})
    with np.load(FIX/'stress03_model_v106.npz') as a:mesh=trimesh.Trimesh(a['vertices'],a['faces'],process=False)
    with np.load(FIX/'stress03_attachment_v106.npz') as a:frame=a['chunk_frame']
    audit=Audit(settings,tmp_path)
    try:
        chunks=decompose(mesh,settings,audit)
        chunk=next(c for c in chunks if c.id=='chunk-002')
        np.testing.assert_allclose(chunk.to_part,frame,atol=1e-5,rtol=0)
        assert chunk.mesh.volume==pytest.approx(10416.366131864694,rel=1e-5)
        paths=0
        for path,mapped in chunk_paths(chunk,settings,audit):
            assert np.isfinite(mapped.points).all() and np.isfinite(mapped.normals).all()
            paths+=1
        assert paths>0
    finally:audit.close()
