"""Conservative separating-plane certificates for deposited capsule prisms."""
import numpy as np
from itertools import islice
from .math3d import transform_points


def _cone_envelope_projection(local,projected,radius,height):
    """Exact support interval of the existing 24-cylinder enclosing union.

    Each slice's lower/upper projection is affine in its slice index. Its
    extrema therefore occur at the first or last slice, for every direction.
    This changes arithmetic allocation only; the enclosed hardware is identical.
    """
    radial=np.linalg.norm(local[...,:2],axis=-1)
    axial=abs(local[...,2])*height/48
    first=projected+local[...,2]*(-height+height/48)
    last=projected-local[...,2]*height/48
    ext0=radial*radius/24+axial;ext1=radial*radius+axial
    return np.minimum(first-ext0,last-ext1),np.maximum(first+ext0,last+ext1)


def bead_separated(world,component,pose,material):
    """Prove disjointness with EVERY nearby actual capsule prism.

    An unresolved projection retains the collision rejection. Candidate axes
    need not be complete: any positive separating plane suffices; failure to
    find one never establishes intersection or clearance. Rtree AABBs and
    fixed-size batches keep the certificate conservative and memory bounded.
    """
    matrix=np.linalg.inv(pose.frames[world.machine.bed])@pose.frames[component.name]
    bounds=world.bounds[component.name];rotation=matrix[:3,:3]
    middle=transform_points(matrix,bounds.mean(axis=0));extent=abs(rotation)@((bounds[1]-bounds[0])*.5)
    margin=world.machine.clearance+1e-8
    candidates=iter(material.index.intersection(tuple(middle-extent-margin)+tuple(middle+extent+margin)))
    while ids:=list(islice(candidates,256)):
        world.audit.checkpoint()
        if not _batch_separated(component,matrix,bounds,middle,margin,material,ids):return False
    return True


def _batch_separated(component,matrix,bounds,middle,margin,material,ids):
    rotation=matrix[:3,:3]
    centers,axes,half=material.geometry_arrays(ids)
    # The component's Z axis is already one of the ordinary separating
    # directions below. Test it first, retaining exactly the same primitive
    # support and clearance. Most material below a nozzle needs no other axis.
    direction=rotation[:,2]
    lo,hi=_component_projection(component,matrix,bounds,middle,direction)
    projected=centers@direction;local=np.einsum('bij,i->bj',axes,direction)
    extent=half[:,0]*abs(local[:,0])+half[:,1]*np.linalg.norm(local[:,:2],axis=1)+half[:,2]*abs(local[:,2])
    remaining=np.maximum(lo-(projected+extent),(projected-extent)-hi)<=margin
    if not remaining.any():return True
    centers,axes,half=centers[remaining],axes[remaining],half[remaining]
    delta=centers-middle;delta/=np.maximum(np.linalg.norm(delta,axis=1)[:,None],1e-20)
    directions=np.concatenate((axes.transpose(0,2,1),np.broadcast_to(rotation.T,axes.shape),delta[:,None,:]),axis=1)
    lo,hi=_component_projection(component,matrix,bounds,middle,directions)
    local_bead=np.einsum('bki,bij->bkj',directions,axes)
    ext=half[:,0,None]*abs(local_bead[:,:,0])+half[:,1,None]*np.linalg.norm(local_bead[:,:,:2],axis=2)+half[:,2,None]*abs(local_bead[:,:,2])
    centers=np.einsum('bki,bi->bk',directions,centers)
    gaps=np.maximum(lo-(centers+ext),(centers-ext)-hi)
    return bool(np.all(np.any(gaps>margin,axis=1)))


def _component_projection(component,matrix,bounds,middle,directions):
    rotation=matrix[:3,:3];local=np.einsum('...i,ij->...j',directions,rotation);g=component.geometry
    offset=transform_points(matrix,g.offset);projected=directions@offset
    if g.kind=='cone':
        lo,hi=_cone_envelope_projection(local,projected,g.radius,g.height)
    elif g.kind=='cylinder':
        ext=g.radius*np.linalg.norm(local[...,:2],axis=-1)+g.height*.5*abs(local[...,2]);lo=projected-ext;hi=projected+ext
    elif g.kind=='sphere':lo=projected-g.radius;hi=projected+g.radius
    else:
        projected=directions@middle;ext=abs(local)@((bounds[1]-bounds[0])*.5);lo=projected-ext;hi=projected+ext
    return lo,hi
