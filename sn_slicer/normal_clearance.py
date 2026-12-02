"""Exact local obstruction bound for the detected rigid wrist/box topology.

Original mathematics, not a notebook extraction. This rules out only an
orientation cone under the configured component-envelope collision model.
"""
import numpy as np
from .math3d import unit
from .performance import timed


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


def rigid_tool_boxes(kin, world):
    """Find collision boxes whose transform relative to the TCP is constant.

    Certify the relative transform structurally: variable factors above the
    common ancestor cancel, and every remaining factor must be constant.
    Component names, axis counts and a recognized wrist are irrelevant.
    """
    cached = getattr(world, '_rigid_tool_box_descriptors', None)
    if cached is not None:
        return cached
    bed = kin.components[kin.machine.bed]
    tool = kin.machine.tool
    if not bed.collision or bed.geometry.kind != 'box' or bed.name not in world.bounds:
        world._rigid_tool_box_descriptors = ()
        return ()
    ik = kin.generic_ik
    def path(node):
        result = []
        while node != 'world':
            result.append(node)
            node = kin.components[node].parent
        return result
    tool_path = path(tool)
    result = []
    for component in world.components:
        name = component.name
        if (name == bed.name or component.geometry.kind != 'box'
                or name in bed.ignore_collisions_with or bed.name in component.ignore_collisions_with
                or component.parent == bed.name or bed.parent == name):
            continue
        component_path=path(name)
        relative_nodes = set(component_path).symmetric_difference(tool_path)
        if any(i not in ik._constant_axis for node in relative_nodes
               for i in ik._axis_by_component[node]):
            continue
        # Compose only the divergent constant local factors, avoiding
        # subtraction of large world-space coordinates at a sampled pose.
        def local(chain):
            matrix=np.eye(4)
            for node in reversed(chain):
                if node not in relative_nodes:continue
                matrix=matrix @ ik._origins[node]
                for i in ik._axis_by_component[node]:matrix=matrix @ ik._constant_axis[i]
            return matrix
        a,t=local(component_path),local(tool_path)
        bounds = world.bounds[name]
        half = (bounds[1]-bounds[0])/2 + kin.machine.clearance/2
        if np.any(half <= 0):continue
        offset = a[:3,:3] @ bounds.mean(axis=0) + a[:3,3] - (t[:3,:3]@np.asarray(kin.machine.tcp)+t[:3,3])
        up = unit(t[:3,:3] @ np.asarray(kin.machine.tool_up))
        if not np.isfinite(offset).all():continue
        # Use an inscribed sphere, valid for any relative box rotation.
        # The perpendicular offset can only enlarge the uncertainty interval.
        axial = float(offset @ up)
        radial = float(np.linalg.norm(offset-axial*up))
        # Conservative floating-point guard for the fixed relative factors.
        guard=1e-8*(1.+float(np.linalg.norm(a[:3,3]))+float(np.linalg.norm(t[:3,3]))+float(np.linalg.norm(bounds))+float(np.linalg.norm(kin.machine.tcp)))
        radius = float(np.min(half))-guard
        if radius<=0:continue
        result.append((name, axial, radial+guard, radius, float(np.linalg.norm(offset))+guard))
    cached = tuple(result)
    world._rigid_tool_box_descriptors = cached
    return cached


def rigid_tool_normal_obstruction(kin, world, point, normal, tolerance):
    """Prove all headings in a normal cone collide with a rigid tool box.

    An inscribed sphere is wholly inside the actual inflated component box.
    Bound its centre over ALL orientations within the cone and ALL allowed
    TCP errors. If every such sphere intersects the inflated bed box, no IK
    solve in that cone can be accepted. This is intentionally incomplete;
    unknown relationships, failed bounds and grazing cases never prune.
    """
    if not hasattr(world, 'bounds') or not hasattr(world, 'components'):
        return None
    if not hasattr(kin, 'generic_ik') or not rigid_tool_boxes(kin,world):return None
    elevation = np.arcsin(np.clip(float(unit(normal)[2]), -1., 1.))
    return rigid_tool_elevation_obstruction(kin, world, point, elevation, elevation, tolerance)


@timed('kinematics.collision_sector_bound')
def rigid_tool_elevation_obstruction(kin, world, point, low_elevation, high_elevation, tolerance):
    """Whole sector proof, including all azimuths and all allowed IK errors."""
    if not hasattr(world, 'bounds') or not hasattr(world, 'components') or not hasattr(kin, 'generic_ik'):return None
    boxes = rigid_tool_boxes(kin, world)
    if not boxes:return None
    point = np.asarray(point, dtype=float)
    bed_bounds = world.bounds[kin.machine.bed]
    center = bed_bounds.mean(axis=0)
    half = (bed_bounds[1]-bed_bounds[0])/2 + kin.machine.clearance/2
    pos = world.settings.position_tolerance + 1e-7
    spread = np.deg2rad(float(tolerance)+2e-6)
    lo = float(np.sin(max(-np.pi/2, low_elevation-spread)))
    hi = float(np.sin(min(np.pi/2, high_elevation+spread)))
    bed = kin.components[kin.machine.bed]
    for name, axial, radial, radius, norm in boxes:
        component = kin.components[name]
        if (not component.collision or not bed.collision or name in bed.ignore_collisions_with
                or bed.name in component.ignore_collisions_with):continue
        # Sphere centre is guaranteed inside the XY rectangle, so vertical
        # overlap implies an actual common point (not merely AABB overlap).
        if np.any(abs(point[:2]-center[:2])+pos+norm >= half[:2]-1e-7):
            continue
        z = sorted((axial*lo, axial*hi))
        bottom = point[2]+z[1]+radial+pos-radius
        top = point[2]+z[0]-radial-pos+radius
        if bottom < center[2]+half[2]-1e-7 and top > center[2]-half[2]+1e-7:
            return {'pair':(kin.machine.bed,name), 'normal_z_interval':[lo,hi],
                    'normal_tolerance_deg':float(tolerance), 'sphere_radius_mm':radius,
                    'maximum_sphere_bottom_mm':float(bottom), 'minimum_sphere_top_mm':float(top),
                    'scope':'all headings and allowed TCP errors; rigid attachment inscribed sphere'}
    return None


@timed('kinematics.material_sector_bound')
def axial_material_obstruction(kin, world, point, normal, tolerance):
    """Prove an entire nominal IK family hits already deposited material.

    For an axisymmetric tool an axial inscribed ball belongs to *every* roll.
    Erode it by the maximum permitted TCP and angular errors. Require an
    occupied sphere center in that common volume that is not contact exempt,
    and (when the complete bead model is active) an actual bead center in the
    same volume. The original narrow phase must therefore reject any member
    of this family. A failed proof is not clearance or infeasibility.
    """
    if not getattr(world,'centers',None) or getattr(world,'assumed_solids',None):return None
    tool=kin.components[kin.machine.tool];g=tool.geometry
    tcp=np.asarray(kin.machine.tcp,dtype=float);offset=np.asarray(g.offset,dtype=float)
    if (not tool.collision or g.kind not in ('sphere','cylinder','cone')
            or tuple(kin.machine.tool_up)!=(0.,0.,1.) or np.any(tcp[:2]!=0.) or np.any(offset[:2]!=0.)):
        return None
    # The earlier obstruction certificate assumes the legacy whole-sphere
    # contact predicate. Strict cone clearance uses full-pose real-bead proof.
    if g.kind=='cone' and getattr(getattr(world,'settings',None),'strict_cone_tip_clearance',False):return None
    radius=g.radius
    if g.kind=='cylinder':radius=min(radius,g.height/2.)
    elif g.kind=='cone':radius=radius*g.height/(radius+np.hypot(radius,g.height))
    axial=float(offset[2]-tcp[2]-(radius if g.kind=='cone' else 0.))
    p=np.asarray(point,dtype=float);n=unit(normal)
    center=p+axial*n
    if not np.isfinite(center).all():return None
    guard=1e-7+64*np.finfo(float).eps*(float(np.linalg.norm(p))+abs(axial)+radius)
    shrunk=radius-world.settings.position_tolerance-2*abs(axial)*np.sin(np.deg2rad(min(180.,float(tolerance)))/2)-guard
    if shrunk<=guard:return None
    nearby,radii=world._nearby(center,shrunk)
    if not len(nearby):return None
    # check_pose's contact exemption uses the source target (not actual TCP).
    # Use strict exclusion and a strict inside test, retaining boundary cases.
    witness=(np.linalg.norm(nearby-center,axis=1)<shrunk-guard)&(np.linalg.norm(nearby-p,axis=1)>kin.machine.contact_allowance+radii+guard)
    if not witness.any():return None
    if world.has_material_geometry():
        material=world.material_geometry
        ids=list(material.index.intersection(tuple(center-shrunk)+tuple(center+shrunk)))
        if not ids:return None
        centers=material.geometry_arrays(ids)[0]
        if not np.any(np.linalg.norm(centers-center,axis=1)<shrunk-guard):return None
    return {'pair':(tool.name,'printed_material'),'scope':'all rolls and allowed TCP/normal errors',
            'inscribed_radius_mm':float(radius),'common_radius_mm':float(shrunk),'sphere_center':center.tolist()}
