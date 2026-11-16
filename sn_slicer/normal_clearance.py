"""Exact local obstruction bound for the detected rigid wrist/box topology.

Original mathematics, not a notebook extraction. This rules out only an
orientation cone under the configured component-envelope collision model.
"""
import numpy as np
from .math3d import unit


def bed_arm_normal_obstruction(kin,world,point,normal,tolerance):
    if not kin.wrist_sequence:return None
    arm=kin.components.get('arm');bed=kin.components.get(kin.machine.bed)
    if (arm is None or bed is None or not arm.collision or not bed.collision
            or arm.geometry.kind!='box' or bed.geometry.kind!='box'
            or bed.name in arm.ignore_collisions_with or arm.name in bed.ignore_collisions_with):return None
    bounds=world.bounds.get('arm');bed_bounds=world.bounds.get(bed.name)
    if bounds is None or bed_bounds is None:return None
    offset=bounds.mean(axis=0)-np.asarray(kin.machine.tcp)
    if np.any(offset[:2]!=0):return None
    margin=kin.machine.clearance/2
    half=(bounds[1]-bounds[0])/2+margin
    if np.any(half<=0):return None
    point=np.asarray(point);d=float(offset[2]);radius=float(np.linalg.norm(half))
    position_bound=world.settings.position_tolerance+1e-7
    bed_center=bed_bounds.mean(axis=0);bed_half=(bed_bounds[1]-bed_bounds[0])/2+margin
    # Entire inflated arm lies within the inflated bed's XY rectangle for
    # EVERY heading/normal in the cone (the bound even covers all normals).
    if np.any(abs(point[:2]-bed_center[:2])+position_bound+abs(d)+radius>=bed_half[:2]-1e-8):return None
    nz=float(unit(normal)[2]);elevation=np.arcsin(np.clip(nz,-1.,1.));spread=np.deg2rad(tolerance+2e-6)
    lo=float(np.sin(max(-np.pi/2,elevation-spread)));hi=float(np.sin(min(np.pi/2,elevation+spread)))
    values=[lo,hi]+([0.] if lo<0<hi else [])
    lateral=min(half[:2]);axial=half[2]
    # The bottom bound is convex on each side of zero, the top bound concave;
    # extrema over the interval therefore occur at its ends or the zero cusp.
    bottom=max(point[2]+d*z-axial*abs(z)-lateral*np.sqrt(max(0.,1-z*z)) for z in values)
    top=min(point[2]+d*z+axial*abs(z)+lateral*np.sqrt(max(0.,1-z*z)) for z in values)
    low=bed_center[2]-bed_half[2];high=bed_center[2]+bed_half[2]
    # Numerical IK may deliberately use the allowed TCP error. Include the
    # entire position-error ball rather than assuming an exact endpoint.
    bottom+=position_bound;top-=position_bound
    if bottom<high-1e-8 and top>low+1e-8:
        return {'normal_tolerance_deg':tolerance,'normal_z_interval':[lo,hi],
                'maximum_arm_bottom_mm':float(bottom),'minimum_arm_top_mm':float(top),
                'expanded_bed_z_mm':[float(low),float(high)],
                'tcp_position_error_bound_mm':float(position_bound),
                'scope':'all headings in this normal cone; configured inflated bed/arm boxes only'}
    return None
