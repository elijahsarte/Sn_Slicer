"""Conservative separating-plane certificates for deposited capsule prisms."""

from .performance import timed
import numpy as np
from itertools import islice
from .math3d import transform_points


def _radial_norm(local):
    if local.dtype==np.float64:
        return np.sqrt(local[...,0]*local[...,0]+local[...,1]*local[...,1])
    return np.linalg.norm(local[...,:2],axis=-1)


def _cone_envelope_projection(local,projected,radius,height):
    """Historical v131 benchmark/test comparator; not used in collision checks.

    Each slice's lower/upper projection is affine in its slice index. Its
    extrema therefore occur at the first or last slice, for every direction.
    The active implementation is _continuous_cone_projection below.
    """
    radial=_radial_norm(local)
    axial=abs(local[...,2])*height/48
    first=projected+local[...,2]*(-height+height/48)
    last=projected-local[...,2]*height/48
    ext0=radial*radius/24+axial;ext1=radial*radius+axial
    return np.minimum(first-ext0,last-ext1),np.maximum(first+ext0,last+ext1)


def _continuous_cone_projection(local,projected,radius,height,tip_cut=0.):
    """Exact support of a cone/frustum: extrema lie on either end disk."""
    radial=_radial_norm(local)
    lower=projected+local[...,2]*(tip_cut-height)
    small=radial*(radius*tip_cut/height)
    large=radial*radius
    return np.minimum(lower-small,projected-large),np.maximum(lower+small,projected+large)


@timed('collision.material_bead')
def bead_separated(world,component,pose,material, *, matrix=None, tip_cut=0., allow_touch=False):
    """Prove disjointness with EVERY nearby actual capsule prism.

    An unresolved projection retains the collision rejection. Candidate axes
    need not be complete: any positive separating plane suffices; failure to
    find one never establishes intersection or clearance. Rtree AABBs and
    fixed-size batches keep the certificate conservative and memory bounded.
    """
    if matrix is None:
        frames=pose.frames
        matrix=np.linalg.inv(frames[world.machine.bed])@frames[component.name]
    bounds=world.bounds[component.name];rotation=matrix[:3,:3]
    middle=transform_points(matrix,bounds.mean(axis=0));extent=abs(rotation)@((bounds[1]-bounds[0])*.5)
    margin=0. if allow_touch else world.machine.clearance+1e-8
    candidates=iter(material.index.intersection(tuple(middle-extent-margin)+tuple(middle+extent+margin)))
    # Most rejected poses need only one unresolved separating-plane witness.
    # Probe a small prefix first; only clear prefixes pay for a larger batch.
    # Candidate order and the complete certificate for accepted poses remain
    # unchanged. No early success is possible until every candidate is checked.
    batch=16
    while ids:=list(islice(candidates,batch)):
        world.audit.checkpoint()
        if not _batch_separated(component,matrix,bounds,middle,margin,material,ids,**({'tip_cut':tip_cut} if tip_cut else {}),**({'allow_touch':True} if allow_touch else {})):return False
        batch=256
    return True


def _batch_separated(component,matrix,bounds,middle,margin,material,ids,*,tip_cut=0.,allow_touch=False):
    rotation=matrix[:3,:3]
    centers,axes,half=material.geometry_arrays(ids)
    # The component's Z axis is already one of the ordinary separating
    # directions below. Test it first, retaining exactly the same primitive
    # support and clearance. Most material below a nozzle needs no other axis.
    direction=rotation[:,2]
    offset=transform_points(matrix,component.geometry.offset)
    lo,hi=_component_projection(component,matrix,bounds,middle,direction,offset=offset,tip_cut=tip_cut)
    projected=centers@direction;local=np.einsum('bij,i->bj',axes,direction)
    extent=half[:,0]*abs(local[:,0])+half[:,1]*_radial_norm(local)+half[:,2]*abs(local[:,2])
    gaps=np.maximum(lo-(projected+extent),(projected-extent)-hi)
    remaining=gaps<margin if allow_touch else gaps<=margin
    if not remaining.any():return True
    if not remaining.all():
        centers,axes,half=centers[remaining],axes[remaining],half[remaining]
    delta=centers-middle;delta/=np.maximum(np.linalg.norm(delta,axis=1)[:,None],1e-20)
    directions=np.empty((len(centers),7,3))
    directions[:,:3]=axes.transpose(0,2,1)
    directions[:,3:6]=rotation.T
    directions[:,6]=delta
    lo,hi=_component_projection(component,matrix,bounds,middle,directions,offset=offset,tip_cut=tip_cut)
    local_bead=np.einsum('bki,bij->bkj',directions,axes)
    ext=half[:,0,None]*abs(local_bead[:,:,0])+half[:,1,None]*_radial_norm(local_bead)+half[:,2,None]*abs(local_bead[:,:,2])
    projected=np.einsum('bki,bi->bk',directions,centers)
    gaps=np.maximum(lo-(projected+ext),(projected-ext)-hi)
    if allow_touch:
        # A zero center-to-center direction is not a separating plane.
        valid=np.linalg.norm(directions,axis=-1)>.5
        clear = np.any((gaps >= margin) & valid, axis=1)
    else:
        clear = np.any(gaps > margin, axis=1)
    if clear.all():
        return True
    if component.geometry.kind != 'cone':
        return False
    # Side normals can separate a bead even when neither solid's axes nor
    # the center direction suffice. Every candidate tests both full solids.
    for i in np.flatnonzero(~clear):
        if not _cone_side_separated(component, matrix, bounds, middle, offset,
                                    centers[i], axes[i], half[i], margin, tip_cut, allow_touch):
            return False
    return True


def _cone_side_separated(component, matrix, bounds, middle, offset, center, axes, half,
                         margin, tip_cut, allow_touch):
    """Bounded azimuth search. Only an actual support gap proves clearance."""
    geometry = component.geometry
    slope = geometry.radius / geometry.height
    step = 2 * np.pi / 64
    angles = step * np.arange(64)
    for _ in range(3):
        local = np.column_stack((np.cos(angles), np.sin(angles), np.full(len(angles), -slope)))
        directions = local @ matrix[:3, :3].T
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        _, high = _component_projection(component, matrix, bounds, middle, directions,
                                        offset=offset, tip_cut=tip_cut)
        bead = directions @ axes
        extent = (half[0] * abs(bead[:, 0]) + half[1] * _radial_norm(bead)
                  + half[2] * abs(bead[:, 2]))
        gaps = directions @ center - extent - high
        best = np.argmax(gaps)
        if gaps[best] > margin or (allow_touch and gaps[best] == margin):
            return True
        step /= 8
        angles = angles[best] + step * np.arange(-8, 9)
    return False


def _component_projection(component,matrix,bounds,middle,directions,*,offset=None,tip_cut=0.):
    rotation=matrix[:3,:3];local=np.einsum('...i,ij->...j',directions,rotation);g=component.geometry
    if offset is None:offset=transform_points(matrix,g.offset)
    projected=directions@offset
    if g.kind=='cone':
        lo,hi=_continuous_cone_projection(local,projected,g.radius,g.height,tip_cut)
    elif g.kind=='cylinder':
        ext=g.radius*_radial_norm(local)+g.height*.5*abs(local[...,2]);lo=projected-ext;hi=projected+ext
    elif g.kind=='sphere':lo=projected-g.radius;hi=projected+g.radius
    else:
        projected=directions@middle;ext=abs(local)@((bounds[1]-bounds[0])*.5);lo=projected-ext;hi=projected+ext
    return lo,hi
