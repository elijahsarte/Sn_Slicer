"""The saturated height envelope includes more than the two axial planes."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.field_substrate import _tilted_parent_support


@pytest.mark.parametrize('sign',[-1.,1.])
@pytest.mark.parametrize('offset,expected',[(0.,True),(.1,True),(.45,False)])
def test_saturated_contact_requires_a_real_face_point(sign,offset,expected):
    # All corners lie outside the radius. The projected origin lies in
    # the interior, so checking only triangle edges would miss this hit.
    triangle=np.array([[3.,0.,sign*offset],[-3.,4.,sign*offset],[-3.,-4.,sign*offset]])
    mesh=trimesh.Trimesh(triangle,[[0,1,2]],process=False)
    audit=SimpleNamespace(checkpoint=lambda:None)
    assert _tilted_parent_support(np.zeros(3),np.array([0.,0.,1.]),.4,.02,mesh,audit) is expected


@pytest.mark.parametrize('x',[.3,1.25])
def test_grazing_parent_does_not_accept_arbitrary_nearby_geometry(x):
    triangle=np.array([[x,0.,.1],[x+.03,0.,.1],[x,.03,.1]])
    mesh=trimesh.Trimesh(triangle,[[0,1,2]],process=False)
    assert not _tilted_parent_support(np.zeros(3),np.array([0.,0.,1.]),.4,.02,mesh,
                                      SimpleNamespace(checkpoint=lambda:None))


def test_oblique_grazing_point_belongs_to_the_real_face():
    from scipy.spatial.transform import Rotation
    from sn_slicer.field_substrate import _grazing_contact
    from sn_slicer.quality import deposition_height

    rotation = Rotation.from_rotvec([.3,-.7,1.2]).as_matrix()
    top = np.array([21.,-12.,89.])
    normal = rotation[:,2]
    triangle = top+np.array([[.2,-.1,-.6],[2.,-.1,.6],[1.,.2,.1]])@rotation.T
    point = _grazing_contact(triangle,top,normal,.4,.02)
    assert point is not None
    bary = trimesh.triangles.points_to_barycentric(triangle[None],point[None])[0]
    assert np.all(bary>=-1e-12)
    np.testing.assert_allclose(bary@triangle,point,rtol=0.,atol=1e-12)
    v = top-point
    length = np.linalg.norm(v)
    angle = np.rad2deg(np.arccos(v@normal/length))
    assert abs(v@normal)<.4
    assert length==pytest.approx(deposition_height(.4,angle),abs=1e-10)
