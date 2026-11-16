import numpy as np

from sn_slicer.field_normals import coherent_vertex_normals


def test_shared_forward_cone_corrects_a_volume_dominated_average():
    cells=np.array([[0,1,2,3],[0,1,2,4]])
    normals=np.array([[1.,0,0],[-.2,1,0]])
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    averaged,stats=coherent_vertex_normals(np.zeros((5,3)),cells,normals,np.array([100.,1.]))
    assert stats['constrained_vertices']==3
    assert not stats['unresolved_vertices']
    assert np.all(np.einsum('ij,ikj->ik',normals,averaged[cells])>0)
    np.testing.assert_allclose(np.linalg.norm(averaged,axis=1),1)


def test_opposed_incident_directions_fail_instead_of_flipping_a_normal():
    cells=np.array([[0,1,2,3],[0,1,2,4]])
    _,stats=coherent_vertex_normals(np.zeros((5,3)),cells,np.array([[1.,0,0],[-1.,0,0]]),np.array([100.,1.]))
    assert stats['unresolved_vertices']==[0,1,2]
