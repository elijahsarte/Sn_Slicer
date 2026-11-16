import numpy as np
import trimesh
from sn_slicer.boundary_weld import weld_boundary


def test_numerical_edge_collapse_has_a_bidirectional_surface_image():
    box=trimesh.creation.box([2.,2.,2.]);faces=[]
    a,b=box.faces[0][:2];new=len(box.vertices)
    point=box.vertices[a]*.9999999+box.vertices[b]*.0000001
    for face in box.faces:
        for i in range(3):
            u,v,w=face[i],face[(i+1)%3],face[(i+2)%3]
            if {int(u),int(v)}=={int(a),int(b)}:
                faces.extend([[u,new,w],[new,v,w]]);break
        else:faces.append(face)
    source=trimesh.Trimesh(np.vstack((box.vertices,point)),faces,process=False)
    assert source.is_volume
    before=source.vertices.copy();conditioned,certificate=weld_boundary(source,1e-6)
    assert certificate['accepted'] and len(conditioned.vertices)==len(box.vertices)
    assert certificate['maximum_surface_change_mm']<=1e-6
    assert conditioned.is_volume and conditioned.euler_number==source.euler_number
    np.testing.assert_array_equal(source.vertices,before)
    assert abs(conditioned.volume-source.volume)<1e-12


def test_genuine_thin_feature_cannot_disappear_in_a_numerical_weld():
    source=trimesh.creation.box([8e-7,8e-7,2.])
    assert source.is_volume
    conditioned,certificate=weld_boundary(source,1e-6)
    assert not certificate['accepted'] and conditioned is source
    assert len(source.vertices)==8


def test_no_close_vertices_leaves_the_domain_unchanged():
    source=trimesh.creation.box()
    conditioned,certificate=weld_boundary(source,1e-6)
    assert conditioned is source and certificate is None
