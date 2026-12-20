"""Whole-template proofs for homogeneous straight paths at fixed rotations.

New geometry, not a notebook extraction. A continuous affine envelope and
inscribed GEOS contact footprints replace instruction-by-instruction search.
Failure here means this sufficient shortcut proof does not apply.
"""

from .performance import timed
from dataclasses import asdict, dataclass
import copy

import numpy as np
from shapely.geometry import LineString,MultiPoint
from shapely.affinity import affine_transform
from shapely.ops import unary_union

from .audit import PlanningError
from .contours import classify_contour
from .instruction_blocks import recipe, records
from .math3d import PATH_POSITION_EPSILON, transform_points
from .quality import held_translation_is_local_optimum, pose_quality


def _separated(a,b,margin):
    return bool(np.any(a[1]+margin<b[0]) or np.any(b[1]+margin<a[0]))


def _minimum_front_gap(centers, extent, fronts, axis, shift, rise):
    """Minimum projected clearance over the template and all its translations."""
    template_gap = np.min(centers @ axis - fronts) - extent @ np.abs(axis)
    # For each template vertex the gap varies linearly in the copy index.
    # The worst copy is the first or last, including any terminal parity.
    return float(template_gap + min(0., shift @ axis - rise))


def _translated(bounds,shift):
    return np.array([bounds[0]+np.minimum(0.,shift),bounds[1]+np.maximum(0.,shift)])


def _compact(points):
    keep=[0]
    for i in range(1,len(points)-1):
        before=points[i]-points[keep[-1]];after=points[i+1]-points[i]
        if (np.dot(before,after)>0 and
                np.linalg.norm(np.cross(before,after))<=1e-10*min(np.linalg.norm(before),np.linalg.norm(after))):continue
        keep.append(i)
    keep.append(len(points)-1)
    for lo,hi in zip(keep[:-1],keep[1:]):
        edge=points[hi]-points[lo];length=np.dot(edge,edge)
        if length<=PATH_POSITION_EPSILON**2:raise ValueError('Degenerate affine template')
        t=(points[lo:hi+1]-points[lo])@edge/length
        if np.any(np.diff(t)<0) or np.max(np.linalg.norm(points[lo:hi+1]-points[lo]-t[:,None]*edge,axis=1))>1e-9:
            raise ValueError('Template compaction is not an affine line')
    return points[keep]


def _entry_contact(planner,chunk,lines,local_level,allowance,margin):
    """Inscribed actual bead prisms clipped to the unchanged contact slab."""
    p=planner;axis=chunk.to_part[:3,2];origin=transform_points(chunk.to_part,[0.,0.,local_level])
    tol=p.support.tolerance-margin
    if tol<=0:raise ValueError('No entry-contact proof margin')
    xmin,ymin,xmax,ymax=lines.bounds
    corners=np.array([[x,y,z] for x in (xmin-allowance,xmax+allowance)
                      for y in (ymin-allowance,ymax+allowance) for z in (local_level-tol,local_level+tol)])
    part=transform_points(chunk.to_part,corners)
    ids=p.support.index.intersection(tuple(part.min(axis=0)-margin)+tuple(part.max(axis=0)+margin))
    footprints=[]
    right=np.linspace(-np.pi/2,np.pi/2,33);angles=np.r_[right,right+np.pi]
    count=len(angles);index=np.arange(count);following=(index+1)%count
    edges=np.vstack((np.c_[index,following],np.c_[index+count,following+count],np.c_[index,index+count]))
    a,b=edges.T
    for bead in ids:
        center,axes,half=p.support.beads[bead]
        if (center-origin)@axis>tol or min(half[1:])<=margin:continue
        radius=half[1]-margin;height=half[2]-margin
        xy=np.c_[np.r_[np.full(33,half[0]),np.full(33,-half[0])]+radius*np.cos(angles),radius*np.sin(angles)]
        local=np.vstack((np.c_[xy,np.full(count,-height)],np.c_[xy,np.full(count,height)]))
        vertices=local@axes.T+center-origin;axial=vertices@axis
        selected=[vertices[abs(axial)<=tol]];denom=axial[b]-axial[a]
        for plane in (-tol,tol):
            fraction=np.divide(plane-axial[a],denom,out=np.full(len(a),np.nan),where=abs(denom)>1e-14)
            valid=(fraction>=0.)&(fraction<=1.)
            selected.append(vertices[a[valid]]+fraction[valid,None]*(vertices[b[valid]]-vertices[a[valid]]))
        clipped=np.vstack(selected)
        if len(clipped):footprints.append(MultiPoint(clipped@chunk.to_part[:3,:2]).convex_hull)
    contact=unary_union(footprints).buffer(allowance,quad_segs=64) if footprints else LineString()
    # Bed contact requires actual finite XY containment, with no lateral
    # overhang enlargement. Its axial tolerance is the same support tolerance.
    if (p.support.bed is not None and np.linalg.norm(axis-[0.,0.,1.])<=1e-10 and abs(origin[2])<=tol):
        inverse=np.linalg.inv(chunk.to_part)
        bed=affine_transform(p.support.bed,[inverse[0,0],inverse[0,1],inverse[1,0],inverse[1,1],inverse[0,3],inverse[1,3]])
        contact=contact.union(bed.buffer(-margin))
    return contact


@dataclass
class AffineProof:
    commands:list
    traces:dict
    copies:int
    height:float
    axis:np.ndarray
    joint_axis:np.ndarray
    paths:list
    material_traces:dict|None=None
    terminal_prefix:int=0
    fallback_parities:tuple=(0,0)


class _NeedsLift(ValueError):
    def __init__(self,keys):
        self.keys=keys
        super().__init__('Direct template travel needs a checked lift')


def _cone_contact_bound(planner,radius,margin):
    """Bound the continuous cone under the legacy contact policy.

    For an axial position z and expanded sphere radius S, the lateral reach
    is R*z/H+sqrt(S²-z²). Maximize analytically on the finite cone. The
    maximum minus bead radius is monotone in bead radius, so its value at
    the maximum radius bounds every earlier bead.
    """
    p=planner;g=p.kinematics.components[p.machine.tool].geometry;tcp=np.asarray(p.machine.tcp)
    if (g.kind!='cone' or np.linalg.norm(np.asarray(g.offset)[:2]-tcp[:2])>1e-12
            or abs(g.offset[2]-g.height-tcp[2])>1e-12):return None
    s=radius+p.machine.clearance+margin
    if getattr(p.settings,'strict_cone_tip_clearance',False):return None
    z=min(g.height,s*g.radius/np.hypot(g.radius,g.height))
    bound=float(g.radius*z/g.height+np.sqrt(max(0.,s*s-z*z))-radius)
    return bound if bound+margin<p.machine.contact_allowance else None


@timed('shortcut.affine_proof')
def prove(planner,chunk,region,items,lift_keys=frozenset()):
    """No planner/material mutation before all sufficient proofs succeed."""
    from .kinematics import Candidate
    from .planner import Instruction
    p=planner;kin=p.kinematics;s=p.settings
    axis=chunk.to_part[:3,2]
    base_pose=kin.forward(p.q);bed=base_pose.frames[p.machine.bed]
    seed=Candidate(base_pose,pose_quality(kin,base_pose,base_pose.tip,p.q),0.,0.,0.,False)
    from .translation_symmetry import certified_xyz_carriage_equivariance
    # An eight-axis carriage with downstream arm joints has no specialized
    # wrist_sequence. Its upright, exactly aligned, unchanged posture is
    # nevertheless globally optimal for the three nonnegative geometric
    # costs: zero tip-distance, zero body angle, zero negative height.
    # Retaining all non-XYZ joints also preserves the exact affine proof.
    geometric_optimum = (certified_xyz_carriage_equivariance(kin)
                         and np.allclose(base_pose.up, [0., 0., 1.], atol=1e-12, rtol=0.)
                         and np.allclose(bed[:3,:3]@axis, base_pose.up, atol=1e-12, rtol=0.)
                         and tuple(seed.score[:3]) == (0., 0., 0.))
    if not (held_translation_is_local_optimum(kin,seed,axis) or geometric_optimum):
        raise ValueError('No proven optimal fixed upright continuation')
    if not np.array_equal(p.current_point,transform_points(np.linalg.inv(bed),base_pose.tip)):
        if np.linalg.norm(p.current_point-transform_points(np.linalg.inv(bed),base_pose.tip))>1e-9:
            raise ValueError('Arrival differs from its actual TCP')
    layers=region.last_layer-region.first_layer+1
    copies=layers//2
    terminal = bool(s.instruction_shortcut_version>=7 and layers%2)
    if copies<2:raise ValueError('Too few layers for a whole-template proof')
    # Certify an entire extra period when there is an unmatched final parity.
    # Only its first layer will be published; a failing stronger certificate
    # falls back to the ordinary even-layer proof below the call site.
    checked_copies = copies+int(terminal)
    height=2*s.layer_height
    joint_axis=np.zeros(len(p.q));joint_axis[:3]=bed[:3,:3]@axis
    commands=[];traces={};q=p.q.copy();point=p.current_point.copy();retracted=p._retracted
    area=np.pi*(p.machine.filament_diameter/2)**2
    entry_local=float(items[0][1][0].points[0,2]-s.layer_height)
    entry_level=float(transform_points(chunk.to_part,[0.,0.,entry_local])@axis)
    groups={region.first_layer:[],region.first_layer+1:[]}
    local_paths={key:[] for key in groups}
    fallback_parities=[0,0]
    margin=1e-6
    travel_keys={}
    lift_distance=max(p.world.maximum_bead_radius,float(np.sqrt((s.line_width/2)**2+(s.layer_height/2)**2+((p.support.spacing+margin)/2)**2)))+p.machine.clearance+3*margin

    def append(destination,target,kind,mode,role,layer,extrusion=0.,requested=0.):
        nonlocal q,point
        seconds=max(.0001,requested,kin.duration(q,destination))
        commands.append(Instruction(kind,destination.tolist(),np.asarray(target).tolist(),axis.tolist(),seconds,
                                    float(extrusion),chunk.id,layer,mode,role,
                                    s.layer_height if kind=='extrude' else None))
        if kind=='extrude':traces[len(commands)-1]=(point.copy(),np.asarray(target).copy())
        q,point=destination.copy(),np.asarray(target).copy()

    def travel(destination,target,key,role,layer):
        if key in lift_keys:
            plane=max(float(point@axis),float(target@axis))+lift_distance
            for lifted in (point+(plane-point@axis)*axis,target+(plane-target@axis)*axis):
                state=q.copy();state[:3]=transform_points(bed,lifted)-base_pose.frames[p.machine.tool][:3,:3]@np.asarray(p.machine.tcp)
                travel_keys[len(commands)]=key
                append(state,lifted,'travel','transition',role,layer,requested=np.linalg.norm(lifted-point)/s.travel_speed)
        travel_keys[len(commands)]=key
        append(destination,target,'travel','transition',role,layer,requested=np.linalg.norm(target-point)/s.travel_speed)

    for path_key,(path,mapped) in items:
        p.audit.checkpoint()
        if (path.layer not in groups or path.thickness!=s.layer_height or path.arc is not None
                or path.widths is not None or path.extrusion is not None or mapped.thickness_scales is not None
                or path.role not in ('wall','solid','infill') or len(path.points)<2
                or not np.array_equal(path.points,mapped.points)
                or not np.array_equal(path.points,mapped.source_points)
                or not np.array_equal(mapped.volume_scales,np.ones(len(path.points)))
                or not np.array_equal(mapped.normals,np.tile([0.,0.,1.],(len(path.points),1)))):
            raise ValueError('The template changes mapping, width, height, flow or role')
        curved = (path.role=='wall' and classify_contour(path.points,s.intent,s.chord_tolerance,
                                                          s.smoothing,s.smoothing_length).curved)
        # In automatic mode a fixed upright posture already attains all three
        # golden bounds and the exact nominal normal. Preserve the source
        # polygon and label free-heading curved moves as planar fallback.
        # Explicit rotary intent and disabled fallback retain the old proof.
        if (s.intent=='curved' or (curved and not (s.instruction_shortcut_version>=7
                and s.intent=='auto' and s.allow_planar_fallback and geometric_optimum))):
            raise ValueError('The contour requires tangent-following rotations')
        mode = 'planar_fallback' if curved else 'conventional'
        if curved:
            fallback_parities[path.layer-region.first_layer]+=1
        source=_compact(path.points)
        if not np.isfinite(source).all() or np.ptp(source[:,2])>1e-9:raise ValueError('Nonplanar template')
        local_paths[path.layer].append(LineString(source[:,:2]))
        groups[path.layer].append(path)
        points=transform_points(chunk.to_part,source)
        expected_level=entry_level+(path.layer-region.first_layer+1)*s.layer_height
        if np.max(abs(points@axis-expected_level))>1e-9:
            raise ValueError('Template layers do not directly follow the actual entry plane')
        destination=q.copy();destination[:3]=transform_points(bed,points[0])-base_pose.frames[p.machine.tool][:3,:3]@np.asarray(p.machine.tcp)
        if s.retraction and not retracted:
            append(q,point,'retract','transition',path.role,path.layer,-s.retraction,s.retraction/20);retracted=True
        travel(destination,points[0],path_key,path.role,path.layer)
        if s.retraction and retracted:
            append(q,point,'unretract','transition',path.role,path.layer,s.retraction,s.retraction/20);retracted=False
        for end in points[1:]:
            distance=float(np.linalg.norm(end-point))
            destination=q.copy();destination[:3]=transform_points(bed,end)-base_pose.frames[p.machine.tool][:3,:3]@np.asarray(p.machine.tcp)
            append(destination,end,'extrude',mode,path.role,path.layer,
                   distance*s.line_width*s.layer_height/area,distance/s.print_speed)
    if any(not paths for paths in groups.values()):raise ValueError('Missing template parity')
    last=commands[-1]
    if s.retraction and not retracted:
        append(q,point,'retract','transition',last.role,last.layer,-s.retraction,s.retraction/20);retracted=True
    destination=p.q+height*joint_axis;target=p.current_point+height*axis
    travel(destination,target,-1,last.role,last.layer)
    if s.retraction and retracted!=p._retracted:
        append(q,point,'unretract','transition',last.role,last.layer,s.retraction,s.retraction/20)

    joints=np.array([p.q,*[c.joints for c in commands]])
    shifted=joints+(checked_copies-1)*height*joint_axis
    if (np.any(np.minimum(joints,shifted)<kin.minimum) or np.any(np.maximum(joints,shifted)>kin.maximum)):
        raise ValueError('A template or repeated coordinate exceeds its joint limit')
    points=np.array([p.current_point,*[c.point for c in commands]])
    actual,ups=kin.part_poses(joints)
    if (np.max(np.linalg.norm(actual-points,axis=1))>min(1e-9,s.position_tolerance)
            or np.max(np.linalg.norm(ups-axis,axis=1))>1e-10
            or np.max(np.rad2deg(np.arccos(np.clip(ups@axis,-1.,1.))))>s.orientation_tolerance):
        raise ValueError('The affine equations do not meet configured TCP/normal fidelity')
    levels=points@axis;fronts=np.full(len(points),-np.inf);fronts[0]=entry_level
    for index,c in enumerate(commands):
        if c.kind=='extrude':fronts[index:index+2]=levels[index:index+2]
    fronts=np.maximum.accumulate(fronts)
    if np.min(np.diff(fronts))<-1e-9 or np.min(levels-fronts)<-1e-9:
        raise ValueError('The affine template returns below its printed front')

    # Exact orientation and affine translations make endpoint envelopes cover
    # the ENTIRE motion, including all inter-path travel and every copy.
    inverse=np.linalg.inv(bed);components=p.world.components
    matrices={c.name:inverse@base_pose.frames[c.name] for c in components}
    jacobians={c.name:np.zeros((3,3)) for c in components}
    for dimension in range(3):
        probe=p.q.copy();probe[dimension]+=1.;pose=kin.forward(probe)
        for c in components:
            jacobians[c.name][:,dimension]=inverse[:3,:3]@(pose.frames[c.name][:3,3]-base_pose.frames[c.name][:3,3])
    boxes={};shifts={}
    max_radius=max(p.world.maximum_bead_radius,float(np.sqrt((s.line_width/2)**2+(s.layer_height/2)**2+((p.support.spacing+margin)/2)**2)))
    tip_bound=_cone_contact_bound(p,max_radius,margin)
    prefix_top=(-np.inf if not p.world.centers else float(np.max(np.asarray(p.world.centers)@axis)))
    prefix_below=prefix_top<=float(np.min(points@axis))+1e-9
    all_material=np.array([point for ends in traces.values() for point in ends])
    material_bounds=np.array([all_material.min(axis=0)-max_radius,all_material.max(axis=0)+max_radius])
    future_material=_translated(material_bounds,(checked_copies-1)*height*axis)
    clearance=p.machine.clearance+margin
    if not p.world.check_pose(base_pose,p.current_point).clear:raise ValueError('The template starts in collision')
    for c in components:
        matrix=matrices[c.name];bounds=p.world.bounds[c.name]
        center=transform_points(matrix,bounds.mean(axis=0));extent=abs(matrix[:3,:3])@((bounds[1]-bounds[0])/2)
        centers=center+(joints[:,:3]-p.q[:3])@jacobians[c.name].T
        envelope=np.array([centers.min(axis=0)-extent,centers.max(axis=0)+extent])
        shift=(checked_copies-1)*height*(jacobians[c.name]@joint_axis[:3])
        boxes[c.name]=_translated(envelope,shift);shifts[c.name]=shift
        if c.name==p.machine.bed:continue
        tool_contact=(c.name==p.machine.tool and tip_bound is not None)
        if (p.world.material_bounds is not None and not _separated(boxes[c.name],p.world.material_bounds,clearance)
                and not (tool_contact and prefix_below)):
            raise ValueError('Existing material reaches an affine swept envelope')
        # New material only exists at or below the instantaneous front. This
        # continuous separating plane retains chronology without enumerating
        # copied instructions or checking against nonexistent future material.
        front_gap=_minimum_front_gap(centers,extent,fronts,axis,shift,(checked_copies-1)*height)
        if (front_gap<=max_radius+clearance and not _separated(boxes[c.name],future_material,clearance)
                and not tool_contact):
            raise ValueError('A component lacks separation from the advancing material front')
    for i,a in enumerate(components):
        for b in components[i+1:]:
            if (b.name in a.ignore_collisions_with or a.name in b.ignore_collisions_with
                    or a.parent==b.name or b.parent==a.name):continue
            # Co-translating rigid components retain their already-checked
            # relative OBB pose. Others require a full swept-box separation.
            if np.allclose(jacobians[a.name],jacobians[b.name],atol=1e-10,rtol=0):continue
            if not _separated(boxes[a.name],boxes[b.name],clearance):
                raise ValueError('Machine components lack continuous affine separation')

    # Entire line/footprint containment, rather than sampled point contact.
    # Both GEOS round buffers are inscribed and slightly shrunk; they cannot
    # enlarge actual circular bead/overhang radii to obtain a certificate.
    chunk_inverse=np.linalg.inv(chunk.to_part)
    first,second=region.first_layer,region.first_layer+1
    lines={layer:unary_union(paths) for layer,paths in local_paths.items()}
    footprints={layer:line.buffer(s.line_width/2-margin,quad_segs=64) for layer,line in lines.items()}
    allowance=s.layer_height*np.tan(np.deg2rad(s.max_overhang))+p.support.tolerance-margin
    if allowance<0:raise ValueError('No numerical support-proof margin')
    entry_union=_entry_contact(p,chunk,lines[first],entry_local,allowance,margin)
    if not entry_union.covers(lines[first]):raise ValueError('Actual entry substrate does not support the complete first layer')
    for substrate,target in ((footprints[first],lines[second]),(footprints[second],lines[first])):
        p.audit.checkpoint()
        if not substrate.buffer(allowance,quad_segs=64).covers(target):
            raise ValueError('Complete mathematical layer footprints do not establish direct support')
    if len(commands)*checked_copies>1_000_000:raise ValueError('Affine block exceeds the output bound')
    proof=AffineProof(commands,traces,copies,height,axis,joint_axis,items)
    proof.fallback_parities=tuple(fallback_parities)
    if terminal:
        from .instruction_shortcuts import terminal_cycle_prefix
        proof.terminal_prefix = terminal_cycle_prefix(commands, region.first_layer)
    if tip_bound is not None:
        long_travels=[i for i,c in enumerate(commands) if c.kind=='travel'
                      and tip_bound+np.linalg.norm(points[i+1]-points[i])*.5+margin>=p.machine.contact_allowance]
        if long_travels:
            if (height<=max_radius+clearance or not prefix_below
                    or float(np.min(points@axis))+height-prefix_top<=max_radius+clearance):
                raise ValueError('Older material can reach a repeated long travel')
            from .collision import CollisionWorld
            from .instruction_shortcuts import ProofAudit,_trace
            proof_machine=p.machine.model_copy(update={'clearance':p.machine.clearance+margin,
                                                       'contact_allowance':p.machine.contact_allowance-margin})
            world=CollisionWorld(type(kin)(proof_machine),s,ProofAudit(p.audit),
                                 {name:{'vertices':mesh.vertices,'faces':mesh.faces} for name,mesh in p.world.meshes.items()})
            world.record_deposits=False
            if p.world.centers:
                world.centers=list(p.world.centers);world.radii=list(p.world.radii)
                world._include_material(np.asarray(world.centers),np.asarray(world.radii))
            proof.material_traces={i:_trace(p,joints[i],joints[i+1],*ends) for i,ends in traces.items()}
            for track,_ in proof.material_traces.values():world.deposit_many(track[:-1]-height*axis,track[1:]-height*axis)
            long_set=set(long_travels)
            need_lift=set()
            for i,c in enumerate(commands):
                p.audit.checkpoint()
                if i in long_set and not world.sweep(joints[i],joints[i+1],points[i:i+2],travel=True).clear:
                    need_lift.add(travel_keys[i])
                if i in proof.material_traces:
                    track,_=proof.material_traces[i];world.deposit_many(track[:-1],track[1:])
            if need_lift:raise _NeedsLift(need_lift)
    return proof


@timed('shortcut.affine_commit')
def commit(planner,chunk,region,proof):
    """Commit only a proven block. Storage failures propagate without fallback."""
    from .instruction_shortcuts import CopyResult,_trace,append_terminal_copy
    from .planner import Instruction
    p=planner;start=len(p.plan.instructions)
    block=recipe(proof.commands,proof.copies,proof.height,0,2,timing_guard=True,
                 point_axis=proof.axis,joint_axis=proof.joint_axis)
    p.plan.instructions.extend(Instruction(**record) for record in records(block))
    material_start=len(p.world.centers);support_start=len(p.support.beads)
    previous=p.q.copy()
    shapes=[]
    tail_traces={}
    for index,command in enumerate(proof.commands):
        p.audit.checkpoint()
        if index in proof.traces:
            a,b=proof.traces[index]
            points,normals=(proof.material_traces[index] if proof.material_traces is not None
                            else _trace(p,previous,np.asarray(command.joints),a,b))
            p._deposit_trace(points,normals,p.settings.layer_height,p.settings.line_width,affine=True)
            shapes.append((index,p.settings.layer_height,p.settings.line_width))
            if index < proof.terminal_prefix:
                tail_traces[index]=(points,normals)
        previous=np.asarray(command.joints)
    offsets=np.arange(1,proof.copies)[:,None]*proof.height*proof.axis
    if len(offsets):
        p.world.copy_material(material_start,offsets);p.support.copy_material(support_start,offsets)
        if p.settings.instruction_shortcut_version>=7 and p.world.material_geometry is p.support:
            p.world.register_material_geometry(p.support)
    final=p.plan.instructions[-1]
    p.q,p.current_point=np.asarray(final.joints),np.asarray(final.point)
    p._context.update(layer=final.layer,role=final.role)
    p.audit.emit('instruction_shortcut','Proved the complete affine layer block without per-instruction planning',
                 data={'region':region.record(),'source_layers':[region.first_layer,region.first_layer+1],
                       'copies':proof.copies,'template_instructions':len(proof.commands),
                       'part_translation_axis':proof.axis.tolist(),
                       'proof':'continuous affine swept-box separation; chronological advancing front; complete inscribed bead-footprint support induction; interval joint limits'})
    p.audit.set_state('planner',{'joints':p.q,'point':p.current_point,'context':p._context,'retracted':p._retracted,
                                 'field_active':False,'contour_fallback':False,'instruction_count':len(p.plan.instructions)})
    p.audit.emit('instruction_cycle','Installed the certified affine instruction block',
                 data={'start_index':start,'count':len(p.plan.instructions)-start,'block':block},
                 visual={'instruction':asdict(final)})
    p._bulk_cycles.append((start,len(p.plan.instructions),block))
    p.plan.stats['shortcut_instructions']=p.plan.stats.get('shortcut_instructions',0)+len(proof.commands)*proof.copies
    p.plan.stats['shortcut_layers']=p.plan.stats.get('shortcut_layers',0)+2*proof.copies
    first=proof.paths[0][0];count=len(proof.paths)*proof.copies
    last_layer=region.first_layer+proof.copies*2-1
    path_block={'chunk':chunk.id,'first_contour':first,'last_contour':first+count-1,'first_layer':region.first_layer,
                'last_layer':last_layer,'path_count':count,'region':getattr(region,'source_record',region.record()),
                'previous':(proof.paths[-1][1][0].points[-1]+[0.,0.,(proof.copies-1)*proof.height]).tolist(),
                'last_role':proof.paths[-1][1][0].role}
    beads=[[start+copy*len(proof.commands)+index,h,w] for copy in range(proof.copies) for index,h,w in shapes]
    if proof.terminal_prefix:
        first_items=[item for item in proof.paths if item[1][0].layer==region.first_layer]
        end_path=first_items[-1][1][0]
        beads.extend(append_terminal_copy(p,proof.commands[:proof.terminal_prefix],tail_traces,
                                          {i:(h,w) for i,h,w in shapes},proof.copies,proof.height,
                                          proof.axis,proof.joint_axis,affine=True))
        path_block.update(last_layer=last_layer+1,last_contour=path_block['last_contour']+len(first_items),
                          path_count=count+len(first_items),
                          previous=(end_path.points[-1]+[0.,0.,proof.copies*proof.height]).tolist(),
                          last_role=end_path.role)
    return CopyResult([],beads,path_block)


def _prepare_candidate(p,chunk,region,collected):
    """Find a validated fixed-upright arrival before giving up on affine reuse.

    A planner may arrive with its rotary bed tilted for the previous contour.
    That arbitrary pose is not a proof that the next planar pillar must use
    those rotations.  Try the existing arrival first, then a checked *parked*
    posture with all bed rotations neutral when certified XYZ carriage axes
    make its TCP placement exact.  No speculative instructions reach p.
    """
    from .planner import Plan
    from .instruction_shortcuts import ProofAudit
    from .translation_symmetry import certified_xyz_carriage_equivariance
    from .kinematics import Candidate
    from .quality import pose_quality

    path, mapped = collected[0][1]
    target = transform_points(chunk.to_part, mapped.points[0])
    normal = chunk.to_part[:3, 2]
    tangent = chunk.to_part[:3, :3] @ (mapped.points[1]-mapped.points[0])

    def isolated():
        scratch=copy.copy(p)
        scratch.q=p.q.copy()
        scratch.current_point=p.current_point.copy()
        scratch._context={**p._context,'layer':region.first_layer,'role':path.role}
        scratch.plan=Plan(p.plan.machine,p.plan.settings,p.plan.source,p.plan.source_sha256)
        scratch.audit=ProofAudit(p.audit)
        scratch.world=copy.copy(p.world)
        scratch.world.audit=scratch.audit
        scratch.world._index_blocks=dict(p.world._index_blocks)
        return scratch

    trial=isolated()
    original_error=None
    try:
        trial.travel_to(target,normal,tangent,False)
        arrival=list(trial.plan.instructions)
        try:
            proof=prove(trial,chunk,region,collected)
        except _NeedsLift as exc:
            proof=prove(trial,chunk,region,collected,exc.keys)
        return arrival,proof
    except (ValueError,PlanningError) as exc:
        if isinstance(exc,PlanningError) and exc.code in ('CANCELLED','LOG_STORAGE','DISPLAY_STORAGE'):
            raise
        original_error=exc

    # This posture search is bounded and meaningful only when the machine's
    # declared first three axes are exact affine carriage translations.
    # Keep the other arm axes unchanged and require exact upright geometry.
    if not certified_xyz_carriage_equivariance(p.kinematics) or len(p.q)<6:
        raise original_error
    trial=isolated()
    q=trial.q.copy()
    q[3:6]=0.
    kin=trial.kinematics
    pose=kin.forward(q)
    bed=pose.frames[p.machine.bed]
    if (np.linalg.norm(pose.up-[0.,0.,1.])>1e-10 or
            np.linalg.norm(bed[:3,:3]@normal-pose.up)>1e-10):
        raise original_error
    q[:3]+=transform_points(bed,target)-pose.tip
    if np.any(q<kin.minimum) or np.any(q>kin.maximum):
        raise original_error
    pose=kin.forward(q)
    if not trial.world.check_pose(pose,target).clear:
        raise original_error
    # A verified joint-space route, not a discontinuous bed teleport.
    with p.audit.optional_search_deadline(2.):
        route=trial._travel_routes(q,target,normal)
    if route is None:
        raise original_error
    candidate=Candidate(pose,pose_quality(kin,pose,transform_points(bed,target),trial.q),0.,0.,0.,False)
    trial._commit_arrival(candidate,route,normal)
    arrival=list(trial.plan.instructions)
    try:
        proof=prove(trial,chunk,region,collected)
    except _NeedsLift as exc:
        proof=prove(trial,chunk,region,collected,exc.keys)
    return arrival,proof


def try_block(shortcuts,current,cursor):
    """Consume two canonical layers only; restore them intact on any decline."""
    from .translation_symmetry import certified_xyz_carriage_equivariance
    p=shortcuts.planner
    if (p.settings.instruction_shortcut_version<6 or not (p.kinematics.wrist_sequence or
            certified_xyz_carriage_equivariance(p.kinematics))
            or not shortcuts.eligible()
            or not cursor.can_skip or p._retracted):return None
    region=None
    mesh=shortcuts.chunk.mesh;h=p.settings.layer_height;low,high=mesh.bounds[:,2]
    # A later certificate may begin above an already-planned prefix. The
    # original complete-section geometry still certifies every interior slab.
    candidates = [*shortcuts.chunk.homogeneity, *shortcuts.retry_regions.values()]
    for original in candidates:
        first=max(0,int(np.ceil((original.bottom-low)/h-1e-9)))
        last=int(np.floor((original.top-low)/h+1e-9))-1
        # Retain the final epsilon-offset/partial layer exactly as ordinary
        # slicing commands it. All other included slabs lie within the proof.
        if (p.settings.instruction_shortcut_version < 7 or p.settings.hollow or p.settings.infill != 1):
            last=min(last,int(np.ceil((high-low)/h))-2)
        # A background certificate may arrive after earlier layers have
        # already been committed.  Never revisit the accepted prefix even
        # when hollow mode is OFF; begin at the first untouched full layer.
        first=max(first,original.first_layer)
        last=min(last,original.last_layer)
        if first==current[1][0].layer and first not in shortcuts.affine_attempted:
            region=copy.copy(original);region.first_layer=first;region.last_layer=last
            region.source_record=getattr(original, 'source_record', original.record())
            shortcuts.affine_attempted.add(first)
            break
    if region is None:return None
    collected=[current];extra=[]
    complete_template=False
    try:
        while True:
            p.audit.checkpoint()
            item=next(cursor)
            if item[1][0].layer>=region.first_layer+2:
                extra=[item];complete_template=True;break
            collected.append(item)
            if len(collected)>4000:raise ValueError('Affine template exceeds the bounded path count')
        # Select the actual configured bed/head arrival once. This is a
        # read-only speculative planner; no commands/material enter the real
        # plan unless the complete block proof subsequently succeeds.
        with p.audit.deadline(p.settings.arrival_time_limit,operation='affine_instruction_certificate'):
            try:
                arrival,proof=_prepare_candidate(p,shortcuts.chunk,region,collected)
            except (ValueError,PlanningError) as exc:
                if isinstance(exc,PlanningError) and exc.code in ('CANCELLED','LOG_STORAGE','DISPLAY_STORAGE'):
                    raise
                if p.settings.instruction_shortcut_version<7 or (region.last_layer-region.first_layer+1)%2==0:
                    raise
                # Avoid losing a valid even block because the additional,
                # conservative full-period bound is inconclusive.
                even=copy.copy(region);even.last_layer-=1
                arrival,proof=_prepare_candidate(p,shortcuts.chunk,even,collected)
    except (ValueError,PlanningError,StopIteration) as exc:
        if isinstance(exc,PlanningError) and exc.code in ('CANCELLED','LOG_STORAGE','DISPLAY_STORAGE'):raise
        p.audit.emit('affine_shortcut_declined','Whole-template affine proof declined',level='DEBUG',
                     data={'chunk':shortcuts.chunk.id,'reason':str(exc)})
        if (p.settings.instruction_shortcut_version>=7 and complete_template and cursor.can_skip
                and shortcuts.eligible() and not p._retracted
                and certified_xyz_carriage_equivariance(p.kinematics)
                and region.last_layer-region.first_layer+1>=4
                and region.first_layer not in shortcuts.speculative_attempted):
            # The first path can be straight even when another path in the
            # same template requires rotary motion. Try the complete normal
            # motion proof at this very boundary, not two live layers later.
            from .speculative_cycle import try_speculative
            return try_speculative(shortcuts,current,cursor,template=(collected,extra),region_override=region)
        cursor.restore(collected[1:]+extra)
        shortcuts.retry_after_material_collision(region, str(exc), next_layer=region.first_layer+2)
        return None
    with p.audit.transaction():
        p._context.update(layer=region.first_layer,role=collected[0][1][0].role)
        for command in arrival:
            p._append(np.asarray(command.joints),np.asarray(command.point),command.normal,command.kind,
                      command.mode,command.extrusion,command.seconds)
            if command.kind in ('retract','unretract'):p._retracted=command.kind=='retract'
        result=commit(p,shortcuts.chunk,region,proof)
    # The stream has generated the template plus one lookahead path; the
    # remaining certified paths are skipped without generating their layers.
    block=result.path_block
    cursor.source.skip_layers(block['last_layer'],block['path_count']-len(collected),block['previous'])
    cursor.index=block['last_contour']+1
    return result
