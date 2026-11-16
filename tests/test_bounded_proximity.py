import numpy as np
import pytest
import trimesh

from sn_slicer.proximity import surface_contacts


@pytest.mark.parametrize('kind',['box','sphere'])
def test_bounded_contact_matches_library_nearest_surface(kind):
    mesh=trimesh.creation.box([4,6,8]) if kind=='box' else trimesh.creation.icosphere(subdivisions=2,radius=3)
    rng=np.random.default_rng(146)
    points=rng.uniform(-5,5,(1200,3))
    points=np.vstack((points,mesh.vertices+rng.normal(0,.005,mesh.vertices.shape)))
    expected=np.concatenate([trimesh.proximity.closest_point(mesh,p)[1] for p in np.array_split(points,30)])<.01
    np.testing.assert_array_equal(surface_contacts(mesh,points,.01),expected)


def test_contact_boundary_and_empty_input_are_explicit():
    mesh=trimesh.creation.box([2,2,2])
    points=np.array([[0.,0.,1.125],[0.,0.,1.124],[0.,0.,1.126]])
    assert surface_contacts(mesh,points,.125).tolist()==[False,True,False]
    assert surface_contacts(mesh,points,.125,inclusive=True).tolist()==[True,True,False]
    assert surface_contacts(mesh,np.empty((0,3)),.125).shape==(0,)
    with pytest.raises(ValueError):surface_contacts(mesh,[[float('nan'),0,0]],.1)


def test_large_distant_batch_does_not_request_global_nearest_points(monkeypatch):
    mesh=trimesh.creation.icosphere(subdivisions=3,radius=1)
    points=np.tile([40.,30.,20.],(40000,1))
    monkeypatch.setattr(trimesh.proximity,'closest_point',lambda *a,**k:pytest.fail('No global pair expansion'))
    assert not surface_contacts(mesh,points,.0025).any()
