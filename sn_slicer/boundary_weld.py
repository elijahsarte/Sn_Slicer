"""Bounded numerical edge welding with an explicit surface correspondence.

Original conditioning mathematics, not extracted from main.ipynb. Source
geometry is never modified. Decline any loss of a mapped face/edge or topology.
"""
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def weld_boundary(mesh,tolerance):
    vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.faces)
    tree=cKDTree(vertices);alias=np.full(len(vertices),-1,dtype=np.int64)
    for i,point in enumerate(vertices):
        if alias[i]>=0:continue
        neighbors=np.asarray(tree.query_ball_point(point,tolerance),dtype=np.int64)
        free=neighbors[alias[neighbors]<0]
        alias[free]=i
    removed=int(np.count_nonzero(alias!=np.arange(len(vertices))))
    if not removed:return mesh,None
    displacement=float(np.linalg.norm(vertices-vertices[alias],axis=1).max())
    stats={'accepted':False,'merged_vertices':removed,'maximum_surface_change_mm':displacement,
           'tolerance_mm':tolerance,'surface_correspondence':'barycentric images of every old face remain on the new surface'}
    mapped=alias[faces]
    nondegenerate=(mapped[:,0]!=mapped[:,1])&(mapped[:,1]!=mapped[:,2])&(mapped[:,2]!=mapped[:,0])
    kept=mapped[nondegenerate]
    if not len(kept):return mesh,{**stats,'reason':'no_surviving_surface'}
    _,indices=np.unique(np.sort(kept,axis=1),axis=0,return_index=True)
    kept=kept[np.sort(indices)]
    used=np.zeros(len(vertices),dtype=bool);used[kept.ravel()]=True
    edges=np.sort(np.vstack((kept[:,[0,1]],kept[:,[1,2]],kept[:,[2,0]])),axis=1)
    edge_codes=np.unique(edges[:,0]*len(vertices)+edges[:,1])
    for face in mapped[~nondegenerate]:
        points=np.unique(face)
        if len(points)==1:
            if not used[points[0]]:return mesh,{**stats,'reason':'collapsed_surface_point_disappears'}
        else:
            code=points[0]*len(vertices)+points[1];index=np.searchsorted(edge_codes,code)
            if index==len(edge_codes) or edge_codes[index]!=code:
                return mesh,{**stats,'reason':'collapsed_surface_edge_disappears'}
    candidate=trimesh.Trimesh(vertices.copy(),kept,process=False);candidate.remove_unreferenced_vertices()
    triangles=candidate.triangles-candidate.vertices[0]
    signed_volume=float(np.einsum('ij,ij->i',triangles[:,0],np.cross(triangles[:,1],triangles[:,2])).sum()/6)
    if not np.isfinite(signed_volume) or signed_volume<=0:
        return mesh,{**stats,'reason':'no_positive_conditioned_volume'}
    if (not candidate.is_volume or np.any(candidate.area_faces<=0)
            or candidate.euler_number!=mesh.euler_number or len(candidate.split())!=len(mesh.split())):
        return mesh,{**stats,'reason':'topology_or_positive_volume_changed'}
    change=float(candidate.volume-mesh.volume)
    if abs(change)>max(1e-7,2*mesh.area*tolerance):
        return mesh,{**stats,'reason':'volume_change_exceeds_surface_displacement_bound','volume_change_mm3':change}
    from manifold3d import Manifold,Mesh64,Error
    solid=Manifold(Mesh64(vert_properties=np.array(candidate.vertices,dtype=np.float64,order='C',copy=True),
                           tri_verts=np.array(candidate.faces,dtype=np.uint64,order='C',copy=True)))
    if solid.status()!=Error.NoError:return mesh,{**stats,'reason':'invalid_conditioned_manifold'}
    # Every old face maps to a retained triangle, an existing edge, or an
    # existing vertex; its barycentric displacement is <= max vertex move.
    # Conversely every new triangle is an image of an old face. Therefore
    # both directed surface distances are bounded by the same displacement.
    return candidate,{**stats,'accepted':True,'volume_change_mm3':change,
                      'faces_before':len(mesh.faces),'faces_after':len(candidate.faces)}
