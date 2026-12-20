"""Stress 04 .250 chunk-003-chart-01, layout 2, first gradient repair.
Captured with artifacts/v252/capture.py at strength 0.25. Geometry only.
"""
from pathlib import Path
import numpy as np
from sn_slicer.field_normals import coherent_vertex_normals, propose_forward_heights


def test_forward_height_repair_preserves_contact_and_all_cell_ratios():
    with np.load(Path(__file__).parent/'fixtures/stress04_heights_v251.npz') as data:
        x,c,w,f,det = (data[k] for k in ('original','cells','warped','fixed','old_det'))
        low = float(data['minimum_z'])
        _,stats = coherent_vertex_normals(x,c,data['normals'],abs(det))
    assert stats['unresolved_vertices']==[953]
    conflicts = stats['forward_conflicts']
    assert propose_forward_heights(x,c,w,np.arange(len(x)),conflicts,low,.05) is None
    assert propose_forward_heights(x,c,w,f,conflicts,low,1e-8) is None
    p,info = propose_forward_heights(x,c,w,f,conflicts,low,.05)
    np.testing.assert_array_equal(p[f],w[f])
    np.testing.assert_array_equal(p[:,:2],w[:,:2])
    assert info['affected_cells']==179 and p[:,2].min()>=low
    assert 0<np.max(np.abs(p-w))<.00021
    edges = p[c[:,1:]]-p[c[:,0,None]]
    assert np.all(np.linalg.det(edges)/det>.05)
    gradients = np.linalg.solve(x[c[:,1:]]-x[c[:,0,None]],edges[:,:,2,None])[...,0]
    normals = gradients/np.linalg.norm(gradients,axis=1)[:,None]
    _,stats = coherent_vertex_normals(x,c,normals,abs(det))
    assert not stats['unresolved_vertices']
    assert stats['minimum_forward_normal_cosine']>1e-6
