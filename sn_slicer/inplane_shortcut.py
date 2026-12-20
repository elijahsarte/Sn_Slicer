"""Closed-section interior strokes via exact affine joint interpolation.

The section generator has already clipped each row against every exterior and
interior ring. This module never joins disjoint intervals. It derives an exact
joint-coordinate map from a checked current pose and the configured translation
chain, rather than running endpoint IK/route search for each resampled point.
"""
from dataclasses import dataclass
import numpy as np
from shapely.geometry import LineString
from .audit import PlanningError
from .math3d import PATH_POSITION_EPSILON, transform_points
from .performance import timed
from .translation_symmetry import certified_xyz_carriage_equivariance
from .instruction_shortcuts import ProofAudit
from .affine_shortcut import _cone_contact_bound
from .position_budget import scaled_position_tolerance

_MARGIN=1e-7

@dataclass
class Row:
    points: np.ndarray
    normal: np.ndarray
    length: float
    thickness: float
    width: float


def row_geometry(chunk, path, mapped, settings):
    """One monotone clipped interval. Never infer a chord across a hole."""
    if (path.role not in ('solid','infill') or path.arc is not None or path.front is not None
            or path.extrusion is not None or mapped.thickness_scales is not None
            or settings.intent=='curved' or settings.intent_regions):return None
    points=np.asarray(path.points); normals=np.asarray(mapped.normals)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<2
            or not np.isfinite(points).all() or not np.array_equal(points,mapped.points)
            or not np.array_equal(points,mapped.source_points)
            or not np.array_equal(mapped.volume_scales,np.ones(len(points)))
            or not np.array_equal(normals,np.tile([0.,0.,1.],(len(points),1)))):return None
    delta=points[-1]-points[0];length=float(np.linalg.norm(delta))
    if length<=PATH_POSITION_EPSILON or abs(delta[2])>1e-10:return None
    fraction=(points-points[0])@delta/(length*length)
    if (np.any(np.diff(fraction)<=0.) or np.max(np.linalg.norm(points-points[0]-fraction[:,None]*delta,axis=1))>1e-9):return None
    width=settings.line_width
    if path.widths is not None:
        w=np.asarray(path.widths)
        if w.shape!=(len(points)-1,) or not np.isfinite(w).all() or not np.all(w==w[0]) or not 0<w[0]<=width:return None
        width=float(w[0])
    thickness=float(settings.layer_height if path.thickness is None else path.thickness)
    if not np.isfinite(thickness) or thickness<=0:return None
    frame=np.asarray(chunk.to_part);rot=frame[:3,:3]
    if not np.allclose(rot.T@rot,np.eye(3),atol=1e-10,rtol=0.) or np.linalg.det(rot)<0:return None
    return Row(transform_points(frame,points[[0,-1]]),rot[:,2].copy(),length,thickness,width)


class AffineFrame:
    """All other joints remain fixed; q(P)=q_anchor+R_bed(P-P_anchor)."""
    def __init__(self,p,normal):
        self.p=p;self.anchor=p.q.copy();pose=p.kinematics.forward(self.anchor)
        bed=pose.frames[p.machine.bed];self.rotation=bed[:3,:3]
        self.origin=transform_points(np.linalg.inv(bed),pose.tip)
        self.valid=(np.allclose(pose.up,[0.,0.,1.],atol=1e-12,rtol=0.)
                    and np.allclose(self.rotation@normal,pose.up,atol=1e-12,rtol=0.))
    def joint(self,point):
        q=self.anchor.copy();q[:3]+=self.rotation@(point-self.origin)
        return q
    def limits(self,*qs):
        k=self.p.kinematics
        return all(np.isfinite(q).all() and np.all(q>=k.minimum) and np.all(q<=k.maximum) for q in qs)


def _prefix_top(p,axis):
    # Only read append-only occupancy. Check the identity of the retained
    # boundary too, so replacing/restoring a prefix cannot reuse its bound.
    centers=p.world.centers;n=len(centers)
    old=getattr(p,'_inplane_front_cache',None);key=tuple(axis)
    if (old is not None and old[0] is centers and old[1]==key and old[2]<=n
            and (old[2]==0 or centers[old[2]-1] is old[3])):
        start,top=old[2],old[4]
    else:start,top=0,-np.inf
    for i in range(start,n,4096):
        p.audit.checkpoint();top=max(top,float(np.max(np.asarray(centers[i:min(n,i+4096)])@axis)))
    p._inplane_front_cache=(centers,key,n,centers[-1] if n else None,top)
    return top


def _continuous_clear(p,frame,qa,qb,a,b,normal,travel=False,travel_contacts=None):
    """Continuous rigid translation certificate for the existing collision policy.

    Component-pair separation uses one fixed separating axis throughout.
    Material uses disjoint swept AABBs, or the analytic cone/contact bound
    for a proven advancing plane. Unresolved cases keep ordinary sweeps.
    """
    w=p.world;m=p.machine;k=p.kinematics
    if (w.assumed_solids or getattr(w.settings,'strict_cone_tip_clearance',False)
            or not frame.limits(qa,qb) or not np.array_equal(qa[3:],qb[3:])):return False
    f0=k.forward(qa).frames;f1=k.forward(qb).frames
    inv=np.linalg.inv(f0[m.bed]);boxes={}
    for c in w.components:
        name=c.name;x,y=f0[name],f1[name]
        if not np.array_equal(x[:3,:3],y[:3,:3]):return False
        center,half=w._box_geometry[name]
        x0=transform_points(x,center);x1=transform_points(y,center)
        boxes[name]=(x0,x1,x[:3,:3],half+m.clearance/2)
        if name==m.bed or not w.centers:continue
        if w.material_bounds is None:return False
        u,v=transform_points(inv,np.asarray([x0,x1]));extent=abs(inv[:3,:3]@x[:3,:3])@half+m.clearance+_MARGIN
        if np.any(np.maximum(u,v)+extent<w.material_bounds[0]) or np.any(np.minimum(u,v)-extent>w.material_bounds[1]):continue
        if name!=m.tool or not np.allclose(m.tool_up,[0.,0.,1.],atol=1e-12,rtol=0.):return False
        bound=_cone_contact_bound(p,w.maximum_bead_radius,_MARGIN)
        if bound is None or _prefix_top(p,normal)>min(a@normal,b@normal)+1e-10:return False
        # Travel contact is the nearest endpoint, not the moving TCP. A
        # sufficient triangle-inequality bound includes half the travel length.
        if travel:
            # Only the complete direct leg uses its own two endpoint contacts.
            # Lifted legs use the original departure/arrival contacts and may
            # not exempt material around an invented intermediate point.
            if (travel_contacts is None or not np.array_equal(travel_contacts,np.array([a,b]))
                    or bound+np.linalg.norm(b-a)/2+_MARGIN>=m.contact_allowance):return False
    for ca,cb in w._collision_pairs:
        a0,a1,ra,ha=boxes[ca.name];b0,b1,rb,hb=boxes[cb.name]
        axes=np.column_stack((ra,rb));d0=(b0-a0)@axes;d1=(b1-a1)@axes
        radius=ha@(abs(ra.T@axes)+1e-10)+hb@(abs(rb.T@axes)+1e-10)
        guard=_MARGIN+64*np.finfo(float).eps*(np.abs(a0).max()+np.abs(a1).max()+np.abs(b0).max()+np.abs(b1).max()+ha.sum()+hb.sum())
        if not np.any((np.minimum(d0,d1)>radius+guard)|(np.maximum(d0,d1)<-radius-guard)):return False
    return True


def _support_checked(p,row,actual,ups,role):
    support=p.deposition_support
    # First-layer finite-bed certificate, with a strict interior margin.
    if (support.bed is not None and np.array_equal(row.normal,[0.,0.,1.])
            and np.max(abs(row.points[:,2]-row.thickness))<support.tolerance-_MARGIN
            and support.bed.buffer(-_MARGIN).covers(LineString(row.points[:,:2]))):
        return 'continuous bed containment'
    # Reuse the exact preceding horizontal bead footprints, never the model's
    # ideal surface. Restored/tilted substrates retain normal support checks.
    if np.array_equal(row.normal,[0.,0.,1.]):
        from shapely.ops import unary_union
        z=row.points[0,2]-row.thickness
        allowance=row.thickness*np.tan(np.deg2rad(p.settings.max_overhang))+support.tolerance-_MARGIN
        line=LineString(row.points[:,:2]);footprints=[]
        for (top,h),layer in support.visible_planar_layers():
            if not top-h/2-support.tolerance+_MARGIN<=z<=top+support.tolerance-_MARGIN:continue
            limit=len(layer['radii']) if support._planar_limits is None else support._planar_limits.get((top,h),0)
            for center,r in zip(layer['centerlines'][:limit],layer['radii'][:limit]):
                radius=r+allowance
                if radius>0 and center.distance(line)<=radius:
                    footprints.append(center.buffer(radius,quad_segs=16))
        if footprints and unary_union(footprints).covers(line):return 'continuous prior-bead footprint'
    audit=ProofAudit(p.audit)
    assessment=support.check_path(row.points,np.tile(row.normal,(2,1)),row.thickness,role,audit)
    support.check_motion(actual,ups,row.thickness,assessment,role=role)
    return 'ordinary sampled support and bridge checks'


@timed('shortcut.inplane_row')
def try_row(p,chunk,path,mapped,material_area,path_index):
    """Return True only after a fully checked row has actually been committed."""
    # Reproduce the same affine arithmetic during prefix verification.
    # Each command still passes through Planner._append before deposition.
    s=p.settings
    if (s.instruction_shortcut_version<9 or not s.fast_slicing or s.backend!='builtin'
            or getattr(s,'strict_cone_tip_clearance',False)
            or getattr(p,'_parallel_instruction_mode',False) or p.plan.preview
            or p.world.assumed_solids or p.support.substrates):return False
    row=row_geometry(chunk,path,mapped,s)
    if row is None:return False
    k=p.kinematics
    equivariant=getattr(k,'_shortcut_xyz_equivariant',None)
    if equivariant is None:equivariant=k._shortcut_xyz_equivariant=certified_xyz_carriage_equivariance(k)
    if not equivariant:return False
    frame=AffineFrame(p,row.normal)
    if not frame.valid or np.linalg.norm(p.current_point-frame.origin)>1e-9:return False
    a,b=row.points;qa,qb=frame.joint(a),frame.joint(b)
    if not frame.limits(qa,qb):return False
    cap=scaled_position_tolerance(s,row.length)
    try:
        count=p._motion_sample_count(qb,b,qa,a)
        actual,ups=p._motion_trace(qb,b,qa,a)
        desired=a+(b-a)*np.linspace(0.,1.,count)[:,None]
        error=float(np.max(np.linalg.norm(actual-desired,axis=1)))
        length=float(np.linalg.norm(np.diff(actual,axis=0),axis=1).sum())
        if error>min(cap,1e-9) or abs(length-row.length)>1e-9 or np.max(np.linalg.norm(ups-row.normal,axis=1))>1e-10:return False
        # The usual support check sees the same frozen, already-deposited
        # material and the same exact physical trace. Do not reuse later rows.
        proof_support=_support_checked(p,row,actual,ups,path.role)
        continuous=_continuous_clear(p,frame,qa,qb,a,b,row.normal)
        if not continuous and not p.world.sweep(qa,qb,row.points).clear:return False
        # All travel is independently checked before committing even a retract.
        # No material is extruded between two disjoint row intervals.
        origin=frame.origin;route=None
        proposals=[[(qa,a)]]
        top=max(origin@row.normal,a@row.normal)+s.travel_lift
        if s.travel_lift>0:
            lift0=origin+(top-origin@row.normal)*row.normal;lift1=a+(top-a@row.normal)*row.normal
            proposals.append([(frame.joint(lift0),lift0),(frame.joint(lift1),lift1),(qa,a)])
        for proposal in proposals:
            prevq,prevp=frame.anchor,origin;ok=True
            for q,target in proposal:
                if not frame.limits(q):ok=False;break
                arrival=k.forward(q);tip=transform_points(np.linalg.inv(arrival.frames[p.machine.bed]),arrival.tip)
                if np.linalg.norm(tip-target)>1e-9:ok=False;break
                if not _continuous_clear(p,frame,prevq,q,prevp,target,row.normal,travel=True,travel_contacts=np.array([origin,a])):
                    # Same endpoint contact convention as ordinary travel.
                    if not p.world.sweep(prevq,q,np.array([origin,a]),travel=True).clear:ok=False;break
                prevq,prevp=q,target
            if ok:route=proposal;break
        if route is None:return False
    except PlanningError as exc:
        if exc.code not in ('UNSUPPORTED_DEPOSITION','UNSUPPORTED_MOTION','MOTION_SAMPLE_LIMIT','SEGMENT_TIME_LIMIT'):raise
        p.audit.emit('inplane_shortcut_declined','Row requires ordinary motion planning',level='DEBUG',data={'reason':exc.code,'contour':path_index})
        return False
    # No command/material mutation happened in the preceding proof. Keep
    # physical mode conventional; provenance is independent of axis strategy.
    with p.audit.transaction(),p.audit.scope(interpolated=True):
        p._active_chunk=chunk;p._path_index=path_index;p._context.update(chunk=chunk.id,layer=path.layer,role=path.role)
        p._field_active=False;p._curve=None;p._field_adjustment=None;p._contour_fallback=False
        p._fallback_anchor=None;p._fallback_tangent=None;p._prefer_bed_yaw=False;p._source_heading_required=False
        p._path_beads=[];p._layer_thickness=row.thickness;p._supported_path=None
        p._last_source_tangent=(b-a)/row.length;p._target_start_normal=row.normal.copy()
        p._source_calculation=None
        p._retract()
        for q,target in route:
            if np.linalg.norm(q-p.q)>1e-10:
                p._append(q,target,row.normal,'travel','transition',seconds=float(np.linalg.norm(target-p._actual_point()))/s.travel_speed)
        p._retract(undo=True)
        p.current_point=a.copy()
        extrusion=length*row.width*row.thickness/material_area
        decision={'shortcut':'inplane_affine_row','q_start':qa,'q_end':qb,'boundary_start':a,'boundary_end':b,
                  'maximum_error_mm':error,'support':proof_support,'continuous_collision':continuous}
        p._append(qb,b,row.normal,'extrude','conventional',extrusion,length/s.print_speed,decision=decision,bead_height=row.thickness)
        p._deposit_trace(actual,ups,row.thickness,row.width,affine=True)
        record=[len(p.plan.instructions)-1,row.thickness,row.width];p._path_beads.append(record)
        if hasattr(p,'_parallel_bead_records'):p._parallel_bead_records.append(record.copy())
        p.plan.stats['inplane_shortcut_rows']=p.plan.stats.get('inplane_shortcut_rows',0)+1
        p.plan.stats['inplane_shortcut_continuous_collision']=p.plan.stats.get('inplane_shortcut_continuous_collision',0)+int(continuous)
        p.plan.stats['inplane_shortcut_length_mm']=p.plan.stats.get('inplane_shortcut_length_mm',0.)+length
        p.audit.emit('inplane_instruction_shortcut','Interpolated machine coordinates across a closed-section fill interval',
                     data={'chunk':chunk.id,'layer':path.layer,'contour':path_index,'instruction':record[0],
                           'source_points':len(path.points),'length_mm':length,'filament_mm':extrusion,**decision})
    return True
