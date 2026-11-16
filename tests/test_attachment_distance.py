import itertools
import numpy as np
from sn_slicer.deformation import attachment_distance


def test_curved_contact_distance_keeps_nonplanar_boundary_values():
    vertices=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,2]])
    links=np.array(list(itertools.combinations(range(5),2)))
    lengths=np.linalg.norm(vertices[links[:,1]]-vertices[links[:,0]],axis=1)
    fixed=np.arange(4)
    distance=attachment_distance(vertices,links,lengths,fixed,vertices[fixed])
    np.testing.assert_allclose(distance[fixed],vertices[fixed,2],atol=1e-12)
    assert distance[4]>=2
    # The formerly all-zero first four values now have nonzero Z gradient.
    assert np.linalg.solve((vertices[1:4]-vertices[0]),distance[1:4]-distance[0])[2]==1
