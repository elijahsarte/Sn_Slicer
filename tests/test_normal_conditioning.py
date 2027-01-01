import numpy as np
import pytest
from sn_slicer.field_normals import cell_shape_quality, coherent_vertex_normals


def domain():
    return np.zeros((7,3)),np.array([[0,1,2,3],[0,4,5,6]])


@pytest.mark.parametrize('weight',[1.,1e3,1e9])
def test_volume_bias_cannot_make_shared_normal_almost_perpendicular_to_a_cell(weight):
    p,cells=domain();normals=np.array([[0.,0.,1.],[1.,0.,.01]])
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    averaged,stats=coherent_vertex_normals(p,cells,normals,np.array([weight,1.]))
    expected=normals.sum(axis=0);expected/=np.linalg.norm(expected)
    np.testing.assert_allclose(averaged[0],expected,atol=1e-7)
    assert np.min(normals@averaged[0])>.70
    assert not stats['unresolved_vertices']


def test_conditioning_preserves_well_conditioned_values_and_is_cell_order_invariant():
    p,cells=domain();normals=np.array([[0.,0.,1.],[1.,0.,.01]])
    normals/=np.linalg.norm(normals,axis=1)[:,None];weights=np.array([1e6,1.])
    a,_=coherent_vertex_normals(p,cells,normals,weights)
    b,_=coherent_vertex_normals(p,cells[::-1],normals[::-1],weights[::-1])
    np.testing.assert_allclose(a,b,atol=1e-9)
    simple=np.tile([0.,0.,1.],(2,1));values,stats=coherent_vertex_normals(p,cells,simple,weights)
    np.testing.assert_array_equal(values,np.tile([0.,0.,1.],(len(p),1)))
    assert stats['conditioning_improvements']==0


@pytest.mark.parametrize('weights',[[2.,1.],[1.,1.]])
def test_opposing_cell_normals_still_have_no_shared_forward_cone(weights):
    p,cells=domain();normals=np.array([[0.,0.,1.],[0.,0.,-1.]])
    _,stats=coherent_vertex_normals(p,cells,normals,np.array(weights))
    assert 0 in stats['unresolved_vertices']
    assert stats['minimum_forward_normal_cosine']<=0


def test_cell_shape_quality_separates_regular_and_sliver_tetrahedra():
    vertices=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                       [1.,1e-4,0.]])
    quality=cell_shape_quality(vertices,np.array([[0,1,2,3],[0,1,4,3]]))
    assert quality[0]>.2
    assert quality[1]<.005


def test_quality_conditioning_stays_near_reliable_cells_without_inverting_sliver():
    p,cells=domain();normals=np.array([[0.,0.,1.],[1.,0.,.01]])
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    weights=np.array([1e9,1.]);quality=np.array([1.,.001])
    averaged,stats=coherent_vertex_normals(p,cells,normals,weights,quality=quality)
    np.testing.assert_allclose(averaged[0],[0.,0.,1.],atol=1e-6)
    assert np.min(normals@averaged[0])>0
    assert not stats['unresolved_vertices']
