"""Stress 04 .251 run 20261219T225927-ba30fd22 event 56.
Replay layout 2, chart 01, using the complete .250 untangled candidate.
"""
from pathlib import Path

import numpy as np
import pytest

from sn_slicer.chunks import _support_transition
from sn_slicer.config import Settings
from sn_slicer.field import _TetrahedralBoundary
from sn_slicer.field_normals import propose_forward_heights, coherent_vertex_normals


def test_flat_contact_retry_preserves_support_rejection_until_all_layers_pass():
    pv = pytest.importorskip('pyvista')
    with np.load(Path(__file__).parent/'fixtures/stress04_heights_v251.npz') as data:
        x,c,w,f,d = (data[k] for k in ('original','cells','warped','fixed','old_det'))
    settings = Settings(layer_height=.4,line_width=.45,chord_tolerance=.04,max_overhang=45.)
    grid = pv.UnstructuredGrid(np.c_[np.full(len(c),4),c].ravel(),
                               np.full(len(c),int(pv.CellType.TETRA),dtype=np.uint8),x)
    boundary = _TetrahedralBoundary(grid)
    args = (x,c,w,f,[dict(vertex=953)])
    previous,_ = propose_forward_heights(*args,-.04,.04)
    report = {}
    assert _support_transition(boundary.mesh(previous),settings,diagnostics=report) is not None
    assert report['excess_area_mm2']==pytest.approx(37.193914,abs=1e-4)
    assert propose_forward_heights(*args,0.,.02,anchor=True) is None
    assert propose_forward_heights(*args,.01,.04,anchor=True) is None
    rooted,_ = propose_forward_heights(*args,0.,.04,anchor=True)
    assert rooted[:,2].min()==0. and np.max(abs(rooted-w))<=.04
    for scale in (1.,2.,4.,8.):
        p = rooted.copy()
        p[:,2] *= scale
        np.testing.assert_array_equal(p[f],w[f])
        edges = p[c[:,1:]]-p[c[:,0,None]]
        assert (np.linalg.det(edges)/d>.05).all()
        g = np.linalg.solve(x[c[:,1:]]-x[c[:,0,None]],edges[:,:,2,None])[...,0]
        normals = g/np.linalg.norm(g,axis=1)[:,None]
        _,stats = coherent_vertex_normals(x,c,normals,abs(d))
        assert not stats['unresolved_vertices']
        result = _support_transition(boundary.mesh(p),settings)
        assert (result is None)==(scale==8.)
