"""Conservative separating-plane certificates for deposited capsule prisms."""

from .performance import timed
import numpy as np
from itertools import islice
from .math3d import rigid_inverse, transform_points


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
def bead_separated(world,component,pose,material, *, matrix=None, tip_cut=0.,
                   allow_touch=False, contact_exemption=None):
    """Prove disjointness with EVERY nearby actual capsule prism.

    An unresolved projection retains the collision rejection. Candidate axes
    need not be complete: any positive separating plane suffices; failure to
    find one never establishes intersection or clearance. Rtree AABBs and
    fixed-size batches keep the certificate conservative and memory bounded.
    """
    if matrix is None:
        frames=pose.frames
        matrix=rigid_inverse(frames[world.machine.bed])@frames[component.name]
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
        if not _batch_separated(component,matrix,bounds,middle,margin,material,ids,
                                **({'tip_cut':tip_cut} if tip_cut else {}),
                                **({'allow_touch':True} if allow_touch else {}),
                                **({'contact_exemption':contact_exemption}
                                   if contact_exemption is not None else {})):return False
        batch=256
    return True


def _batch_separated(component,matrix,bounds,middle,margin,material,ids,*,tip_cut=0.,
                     allow_touch=False,contact_exemption=None):
    rotation=matrix[:3,:3]
    centers,axes,half=material.geometry_arrays(ids)
    if allow_touch and contact_exemption is not None:
        contact,radius,apex,axis=contact_exemption
        contact=np.asarray(contact);apex=np.asarray(apex);axis=np.asarray(axis)
        # Every proxy sphere center lies on the bead's path centerline between
        # these two top-plane endpoints. If the centerline segment enters the
        # contact allowance ball at a point in the finite axial tip region,
        # the proximal proxy sphere of any tip penetration lies within the
        # existing contact exemption (sphere spacing is at most
        # min(line_width, layer_height), half that is inside every proxy
        # radius). A long contact bead can extend beyond the axial tip limit
        # away from the contact; the separate body-above-tip proof already
        # requires positive clearance there. Exclude only such beads from the
        # zero-gap proof; that body proof still covers every bead.
        tangent=axes[:,:,0];up=axes[:,:,2]
        extent=tangent*half[:,0,None];lift=up*half[:,2,None]
        first=centers-extent+lift;last=centers+extent+lift
        segment=last-first;length2=np.sum(segment*segment,axis=1)
        fraction=np.divide(np.sum((contact-first)*segment,axis=1),
                           length2,out=np.zeros(len(centers)),where=length2>0.)
        fraction=np.clip(fraction,0.,1.)
        closest=first+fraction[:,None]*segment
        exempt=((np.linalg.norm(closest-contact,axis=1)<radius)
                &((closest-apex)@axis<radius))
        if exempt.any():
            if exempt.all():return True
            keep=~exempt
            centers,axes,half=centers[keep],axes[keep],half[keep]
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
    # the center direction suffice. Evaluate every unresolved bead in one
    # vectorized support search; each bead keeps its own best azimuth.
    remaining = np.flatnonzero(~clear)
    for first in range(0, len(remaining), 32):
        ids = remaining[first:first+32]
        if not _cone_side_separated_many(component, matrix, bounds, middle, offset,
                                         centers[ids], axes[ids], half[ids],
                                         margin, tip_cut, allow_touch).all():
            return False
    return True


def _cone_side_directions(angles, matrix, slope):
    local = np.stack((np.cos(angles), np.sin(angles), np.full_like(angles, -slope)), axis=-1)
    directions = local @ matrix[:3, :3].T
    return directions / np.linalg.norm(directions, axis=-1, keepdims=True)


def _cone_side_separated_many(component, matrix, bounds, middle, offset, centers, axes,
                              halves, margin, tip_cut, allow_touch):
    """Batched bounded azimuth search with the same support-gap certificate."""
    count = len(centers)
    if count == 0:
        return np.empty(0, dtype=bool)
    geometry = component.geometry
    slope = geometry.radius / geometry.height
    base_step = 2 * np.pi / 64
    base_angles = base_step * np.arange(64)
    separated = np.zeros(count, dtype=bool)
    active = np.arange(count)
    step = base_step
    # Initial 64-direction ring: component support is shared by every bead.
    directions = _cone_side_directions(base_angles, matrix, slope)
    _, high = _component_projection(component, matrix, bounds, middle, directions,
                                    offset=offset, tip_cut=tip_cut)
    bead = np.einsum('ki,bij->bkj', directions, axes)
    extent = (halves[:, 0, None] * abs(bead[..., 0])
              + halves[:, 1, None] * _radial_norm(bead)
              + halves[:, 2, None] * abs(bead[..., 2]))
    gaps = np.einsum('ki,bi->bk', directions, centers) - extent - high
    best = np.argmax(gaps, axis=1)
    best_gap = gaps[np.arange(count), best]
    clear = (best_gap > margin) if not allow_touch else (best_gap >= margin)
    separated |= clear
    active = np.flatnonzero(~separated)
    if len(active) == 0:
        return separated
    best_angle = base_angles[best[active]]
    for _ in range(2):
        step /= 8
        angles = best_angle[:, None] + step * np.arange(-8, 9)[None, :]
        directions = _cone_side_directions(angles, matrix, slope)
        _, high = _component_projection(component, matrix, bounds, middle, directions,
                                        offset=offset, tip_cut=tip_cut)
        bead = np.einsum('bki,bij->bkj', directions, axes[active])
        extent = (halves[active, 0, None] * abs(bead[..., 0])
                  + halves[active, 1, None] * _radial_norm(bead)
                  + halves[active, 2, None] * abs(bead[..., 2]))
        gaps = np.einsum('bki,bi->bk', directions, centers[active]) - extent - high
        best = np.argmax(gaps, axis=1)
        best_gap = gaps[np.arange(len(active)), best]
        clear = (best_gap > margin) if not allow_touch else (best_gap >= margin)
        if clear.any():
            separated[active[clear]] = True
            keep = ~clear
            active = active[keep]
            if len(active) == 0:
                break
            best = best[keep]
            angles = angles[keep]
        best_angle = angles[np.arange(len(active)), best]
    return separated


def _cone_side_separated(component, matrix, bounds, middle, offset, center, axes, half,
                         margin, tip_cut, allow_touch):
    """Bounded azimuth search for one bead; only a real support gap certifies."""
    return bool(_cone_side_separated_many(
        component, matrix, bounds, middle, offset,
        np.asarray(center)[None, :], np.asarray(axes)[None, :, :], np.asarray(half)[None, :],
        margin, tip_cut, allow_touch)[0])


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
