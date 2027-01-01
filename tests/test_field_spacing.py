import numpy as np
import pytest
from scipy.spatial import Delaunay

from sn_slicer.field_spacing import LayerDomain, LayerSpacing


def test_normal_spacing_crosses_affine_cells_instead_of_extrapolating_local_gradient():
    original = np.array([[x,y,z] for z in (0.,1.,2.) for x in (-1.,1.) for y in (-1.,1.)])
    cells = Delaunay(original).simplices
    warped = original.copy()
    warped[:,2] = np.where(original[:,2]<=1, original[:,2], 1+2*(original[:,2]-1))
    old = (original[cells[:,1:]]-original[cells[:,0,None]]).transpose(0,2,1)
    new = (warped[cells[:,1:]]-warped[cells[:,0,None]]).transpose(0,2,1)
    field = LayerSpacing(original,warped,cells,old@np.linalg.inv(new))
    normal = np.array([.2,0.,1.]); normal /= np.linalg.norm(normal)
    # At source z=2, old z=1.5. The preceding source plane z=.5 lies
    # in another affine slab at old z=.5: physical separation is 1/n_z.
    height = field.height(np.array([0.,0.,1.5]),normal,np.array([0.,0.,2.]),1.5)
    assert height == pytest.approx(1/normal[2])
    assert field.height(np.array([0.,0.,1.5]),normal,np.array([0.,0.,2.]),1.5) == height


def test_spacing_ray_does_not_reenter_a_disconnected_solid_across_a_void():
    blocks = [np.array([[x,y,z] for z in levels for x in (-1.,1.) for y in (-1.,1.)])
              for levels in ((0.,.5),(2.,3.))]
    original = np.concatenate(blocks)
    cells = np.concatenate([Delaunay(blocks[0]).simplices,Delaunay(blocks[1]).simplices+8])
    warped = original.copy()
    warped[:8,2] -= .5
    warped[8:,2] = 1+2*(original[8:,2]-2)
    old = (original[cells[:,1:]]-original[cells[:,0,None]]).transpose(0,2,1)
    new = (warped[cells[:,1:]]-warped[cells[:,0,None]]).transpose(0,2,1)
    field = LayerSpacing(original,warped,cells,old@np.linalg.inv(new))
    # The target z=0 intersects the disconnected lower block at old z=.5.
    # Reject that 2mm ray across air; retain only the local 1mm proposal,
    # which the planner must subsequently validate against actual material.
    assert field.height(np.array([0.,0.,2.5]),np.array([0.,0.,1.]),np.array([0.,0.,2.]),2.) == pytest.approx(1.)


def test_shared_source_domain_keeps_each_deformations_spacing_and_cache():
    original = np.array([[x, y, z] for z in (0., 1.) for x in (-1., 1.) for y in (-1., 1.)])
    cells = Delaunay(original).simplices
    old = (original[cells[:, 1:]]-original[cells[:, 0, None]]).transpose(0, 2, 1)
    domain = LayerDomain(original, cells)
    point = np.array([0., 0., .7])
    normal = np.array([0., 0., 1.])
    heights = []
    caches = []
    for scale in (1., 2.):
        warped = original*np.array([1., 1., scale])
        edges = (warped[cells[:, 1:]]-warped[cells[:, 0, None]]).transpose(0, 2, 1)
        jacobians = old@np.linalg.inv(edges)
        fresh = LayerSpacing(original, warped, cells, jacobians)
        shared = LayerSpacing(original, warped, cells, jacobians, domain=domain, build_gradient=fresh.gradient)
        assert shared.index is domain.index
        query = point, normal, point*[1., 1., scale], .4
        height = shared.height(*query)
        assert height == fresh.height(*query)
        heights.append(height)
        caches.append(shared.cache)
    assert heights == pytest.approx([.4, .2])
    assert caches[0] is not caches[1]


def test_first_layer_bed_proposal_is_bounded_and_does_not_apply_to_other_layers():
    blocks=[np.array([[x,y,z] for z in levels for x in xs for y in (-1.,1.)])
            for levels,xs in [((.1,1.),(-1.,1.)),((0.,.05),(10.,12.))]]
    original=np.concatenate(blocks)
    cells=np.concatenate([Delaunay(blocks[0]).simplices,Delaunay(blocks[1]).simplices+8])
    warped=original.copy();warped[:8,2]=1.1*warped[:8,2]-.04
    old=(original[cells[:,1:]]-original[cells[:,0,None]]).transpose(0,2,1)
    new=(warped[cells[:,1:]]-warped[cells[:,0,None]]).transpose(0,2,1)
    args=(original,warped,cells,old@np.linalg.inv(new))
    point=np.array([0.,0.,.4]);normal=np.array([0.,0.,1.]);source=np.array([0.,0.,.4])
    assert LayerSpacing(*args).height(point,normal,source,.4)==pytest.approx(.4/1.1)
    assert LayerSpacing(*args,support_plane=0.,support_adjustment=.04).height(point,normal,source,.4)==pytest.approx(.4)
    assert LayerSpacing(*args,support_plane=0.,support_adjustment=.001).height(point,normal,source,.4)==pytest.approx(.4/1.1)
    assert LayerSpacing(*args,support_plane=0.,support_adjustment=.04).height(point,normal,source,.1)==pytest.approx(.1/1.1)


def test_only_small_bounded_overhang_gap_can_retain_exact_previous_plane_hit():
    blocks=[np.array([[x,y,z] for z in levels for x in (-1.,1.) for y in (-1.,1.)])
            for levels in ((0.,.5),(.53,1.5))]
    original=np.concatenate(blocks)
    cells=np.concatenate([Delaunay(blocks[0]).simplices,Delaunay(blocks[1]).simplices+8])
    warped=original.copy();warped[8:,2]=2*original[8:,2]-.53
    old=(original[cells[:,1:]]-original[cells[:,0,None]]).transpose(0,2,1)
    new=(warped[cells[:,1:]]-warped[cells[:,0,None]]).transpose(0,2,1)
    args=(original,warped,cells,old@np.linalg.inv(new))
    query=(np.array([0.,0.,1.]),np.array([0.,0.,1.]),np.array([0.,0.,1.47]),1.)
    assert LayerSpacing(*args).height(*query)==pytest.approx(.5)
    assert LayerSpacing(*args,gap_allowance=.02).height(*query)==pytest.approx(.5)
    assert LayerSpacing(*args,gap_allowance=.04).height(*query)==pytest.approx(.53)


def test_configured_overhang_gap_accepts_exact_previous_plane_hit_beyond_chord_tolerance():
    # Lower block is unchanged; the upper block is compressed 3x in z, so its
    # local affine proposal is 0.1 mm while the previous layer plane lies in
    # the lower block across a 0.03 mm air gap at distance 0.156667 mm.
    lower=np.array([[x,y,z] for z in (0.,.5) for x in (-1.,1.) for y in (-1.,1.)])
    upper=np.array([[x,y,z] for z in (.8,.5433333333333333) for x in (-1.,1.) for y in (-1.,1.)])
    original=np.concatenate((lower,upper))
    cells=np.concatenate([Delaunay(lower).simplices,Delaunay(upper).simplices+8])
    warped=original.copy();warped[8:,2]=3*original[8:,2]-1.1
    old=(original[cells[:,1:]]-original[cells[:,0,None]]).transpose(0,2,1)
    new=(warped[cells[:,1:]]-warped[cells[:,0,None]]).transpose(0,2,1)
    args=(original,warped,cells,old@np.linalg.inv(new))
    query=(np.array([0.,0.,.6]),np.array([0.,0.,1.]),np.array([0.,0.,.7]),.3)
    assert LayerSpacing(*args).height(*query)==pytest.approx(.1)
    assert LayerSpacing(*args,gap_allowance=.035).height(*query)==pytest.approx(.1)
    assert LayerSpacing(*args,gap_allowance=.035,overhang_gap=.3).height(*query)==pytest.approx(.2)
    assert LayerSpacing(*args,gap_allowance=.035,overhang_gap=.02).height(*query)==pytest.approx(.1)
