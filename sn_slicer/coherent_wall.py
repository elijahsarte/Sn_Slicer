"""Transactional fixed-frame wall proposal for obstructed constant-normal contours.

Original algorithm, not a notebook extraction. A complete contour is planned
against chronological material in a private suffix before any bead is committed.
No physical gate is replaced by the candidate generation heuristic.
"""
from dataclasses import replace
import numpy as np
from .audit import PlanningError
from .performance import timed
from .math3d import angle, unit, PATH_POSITION_EPSILON
from .quality import candidate_quality, deposition_height, ideal_geometry
from .deposition_recovery import EdgeTrial, _RETRYABLE
from .position_budget import position_budget
from .routing import ArrivalSearch
from .future_access import preserves_future_access
from .normal_clearance import rigid_tool_normal_obstruction


def wall_directions(normal):
    """Directions in the original part frame; prefer less normal error.

    Part build-up is just a proposal ordering, not a kinematic assumption.
    Other azimuths and the ordinary unrestricted planner remain available.
    """
    n=unit(normal); z=np.array([0.,0.,1.]); v=z-n*np.dot(z,n)
    if np.linalg.norm(v)<1e-8:
        axis=np.eye(3)[np.argmin(abs(n))]; v=axis-n*np.dot(axis,n)
    v=unit(v); w=np.cross(n,v)
    # Round-robin elevations, with the upward direction tested first.
    for tilt in (0, 20, 30, 35, 40, 45, 50, 55, 60, 70, 80):
        a=np.deg2rad(tilt)
        for az in ((0,) if tilt==0 else (0, 30, -30, 60, -60, 90, -90, 180)):
            b=np.deg2rad(az)
            yield unit(n*np.cos(a)+(v*np.cos(b)+w*np.sin(b))*np.sin(a))


def _fixed_wall_trial(p, candidate, points, normal, amounts, thickness, *, profiles=None, require_seam=False):
    """Check actual arrival and every source edge, including the new bead's exit."""
    trial=EdgeTrial(p); t=trial.planner; kin=t.kinematics
    start=points[0]
    if profiles is not None:t._layer_thickness=float(thickness[0])
    # Source-position fidelity is as strict as the first edge's own cap.
    with position_budget(t,float(np.linalg.norm(points[1]-start))) as cap:
        if candidate.position_error>cap+1e-10:return False
        search=ArrivalSearch(t,start,normal)
        route=search.quick(candidate,'quality_fallback')
        if route is None:route=search._try(candidate,False,3.)
        if route is None:return False
        deviation=angle(candidate.pose.up,candidate.pose.frames[t.machine.bed][:3,:3]@normal)
        t._commit_arrival(replace(candidate,orientation_error=deviation,
                                  degraded=deviation>t.settings.orientation_tolerance),route,normal)
    t.current_point=start.copy(); t._target_start_normal=normal.copy()
    actual_up=candidate.pose.frames[t.machine.bed][:3,:3].T@candidate.pose.up
    for i, amount in enumerate(amounts,1):
        t.audit.checkpoint(); tangent=unit(points[i]-points[i-1]); t._last_source_tangent=tangent
        height=thickness if profiles is None else float(thickness[i-1])
        if profiles is not None:
            t._layer_thickness=height;t._height_profile=profiles[i-1]
        with position_budget(t,float(np.linalg.norm(points[i]-points[i-1]))):
            c=kin.generic_ik.affine_continuation(points[i],actual_up,tangent,t.q,t.settings)
            if c is None or c.position_error>t.settings.position_tolerance+1e-10:return False
            deviation=angle(c.pose.up,c.pose.frames[t.machine.bed][:3,:3]@normal)
            c=replace(c,orientation_error=deviation,degraded=deviation>t.settings.orientation_tolerance)
            before=len(t.support.beads)
            t._source_heading_required=False
            if t.settings.instruction_math:
                t._source_calculation={'equations':['E_command = E_mapped * executed_length/source_length'],
                                       'source_length_mm':float(np.linalg.norm(points[i]-points[i-1])),
                                       'thickness_mm':height,'mapped_filament_mm':float(amount),
                                       'method':'complete checked fixed-frame contour'}
            t._print_segment(points[i],normal,tangent,False,float(amount),0,
                             {'remaining':t.settings.segment_work_limit,'forced_options':[c],
                              'forced_mode':'quality_fallback' if c.degraded else 'conventional',
                              'fixed_contour_only':True})
            t._source_calculation=None
        if len(t.support.beads)<=before or not np.allclose(t.current_point,points[i],rtol=0,atol=1e-8):return False
        # The ordinary sweep tested the earlier prefix. Test the pose again
        # against the just-deposited bead before the next edge or departure.
        if not t.world.check_pose(kin.forward(t.q),points[i]).clear:return False
    if profiles is not None:
        t._height_profile=getattr(p,'_height_profile',None)
    if (profiles is not None or np.linalg.norm(points[0]-points[-1])>PATH_POSITION_EPSILON) and not preserves_future_access(p,trial):return False
    if require_seam:
        from .deposition_recovery import seam_overlap
        if not trial.b or not seam_overlap(t.support.beads[trial.b-1], t.support.beads[trial.b]):
            return False
    trial.commit()
    p.plan.stats['coherent_wall_recoveries']=p.plan.stats.get('coherent_wall_recoveries',0)+1
    p.audit.emit('coherent_wall_committed','Validated complete fixed-frame wall before publishing its first bead',
                 data={'edges':len(amounts),'height_profile_preserved':profiles is not None,'relative_normal':actual_up,'source_normal':normal,
                       'normal_error_degrees':angle(actual_up,normal),'source_filament_mm':float(np.sum(amounts))})
    return True


def _fixed_wall_preflight(p, candidate, points, actual_up):
    """Reject a fixed-frame proposal before searching for a costly arrival.

    Only the immutable existing material is tested here. This is a necessary
    screen for this particular proposal, not an acceptance certificate: the
    private chronological deposition trial still checks every new bead.
    """
    q=candidate.pose.q
    if not p.world.check_pose(candidate.pose,points[0]).clear:return False
    for a,b in zip(points[:-1],points[1:]):
        p.audit.checkpoint()
        with position_budget(p,float(np.linalg.norm(b-a))):
            c=p.kinematics.generic_ik.affine_continuation(b,actual_up,unit(b-a),q,p.settings)
            if c is None or c.position_error>p.settings.position_tolerance+1e-10:return False
            if not p.world.sweep(q,c.pose.q,np.array([a,b])).clear:return False
            q=c.pose.q
    return True


def _held_wall_candidate(p, points, samples, normal, thickness):
    """Project the already accepted orientation, not just an upright seed."""
    pose=p.kinematics.forward(p.q)
    direction=pose.frames[p.machine.bed][:3,:3].T@pose.up
    dev=angle(normal,direction)
    h=deposition_height(thickness,dev) if dev>p.settings.orientation_tolerance else thickness
    if not p.deposition_support.contacts(samples,np.broadcast_to(direction,samples.shape),h).all():return None
    with position_budget(p,float(np.linalg.norm(points[1]-points[0]))):
        candidate=p.kinematics.generic_ik.affine_continuation(points[0],direction,unit(points[1]-points[0]),p.q,p.settings)
        if candidate is None or candidate.position_error>p.settings.position_tolerance+1e-10:return None
    if not _fixed_wall_preflight(p,candidate,points,direction):return None
    return candidate


def profiled_wall_pieces(points, heights, scales, amounts, nominal):
    """Use exactly the ordinary field profile intervals, without losing flow."""
    from .height_profile import height_profile_intervals
    positions=[np.asarray(points[0])];heights_out=[];flow=[];profiles=[]
    for j,(a,b,amount) in enumerate(zip(points[:-1],points[1:],amounts)):
        u,h,e=height_profile_intervals(heights[j:j+2],scales[j:j+2],amount,nominal)
        count=len(e)
        if len(flow)+count>819: return None  # at least five contacts per piece; 4096 cap
        for k,value in enumerate(e):
            end=b if k+1==count else (1-u[k+1])*a+u[k+1]*b
            height=float(max(h[k],h[k+1]))
            positions.append(end);heights_out.append(height);flow.append(float(value))
            profiles.append({'piece':k,'pieces':count,'fraction_start':float(u[k]),'fraction_end':float(u[k+1]),
                             'source_start':a,'source_end':b,'height_start_mm':float(h[k]),'height_end_mm':float(h[k+1]),
                             'scalar_height_mm':height,'source_edge_filament_mm':float(amount)})
    return np.asarray(positions),np.asarray(heights_out),np.asarray(flow),profiles


def profiled_directions(p, point, normal, tangent):
    """Fine polar proposals near an accepted orientation, then broad rings.

    Orientation spacing is a search heuristic, not a feasibility tolerance.
    An upright solution still has priority over a tilted nozzle.
    """
    from .deposition_routes import TargetRouteSpace
    space=TargetRouteSpace.at(point,normal,tangent)
    pose=p.kinematics.forward(p.q);prior=pose.frames[p.machine.bed][:3,:3].T@pose.up
    az=float(np.degrees(np.arctan2(prior@space.side,prior@space.forward)))%360
    tilt=angle(prior,normal)
    base=int(round(az/5.625));radius=round(tilt/2.5)*2.5
    seen=set()
    def proposal(r,i):
        key=(r,i%64)
        if key in seen or not 0<=r<=180:return None
        seen.add(key);return space.frame(np.deg2rad(r),np.deg2rad(key[1]*5.625))
    # The preceding accepted posture identifies a promising approach basin.
    # Search in growing local rings, using the same global quality preference
    # among valid upright candidates. No previous posture is treated as proof.
    for dr in (0.,5.,10.,12.5,15.,20.,2.5,7.5,-2.5,-5.,-7.5,-10.,-12.5,-15.,-20.):
        for da in (0,1,2,-1,-2,3,-3,4,-4,6,-6,8,-8):
            item=proposal(radius+dr,base+da)
            if item is not None:yield item
    for r in range(0,181,10):
        for i in range(0,64,4):
            item=proposal(r,i)
            if item is not None:yield item


def profiled_wall_eligible(p, point, normal):
    """Do not require a global rigid-bed proof for lateral/descending walls."""
    return bool(normal[2] <= 1e-8 or rigid_tool_normal_obstruction(
        p.kinematics,p.world,point,normal,p.settings.orientation_tolerance))


@timed('deposition.profiled_wall')
def try_profiled_wall(p,mapped,points,normal,amounts,thickness):
    """Offer a whole-wall witness for obstructed constant-normal field paths."""
    # A horizontal/downward nominal normal can be obstructed by earlier
    # material even when the rigid-bed bound cannot prove obstruction.
    # This is proposal eligibility only: every acceptance gate stays intact.
    if not profiled_wall_eligible(p,points[0],normal):return False
    data=profiled_wall_pieces(points,thickness*mapped.thickness_scales,mapped.volume_scales,amounts,thickness)
    if data is None:return False
    pts,heights,flow,profiles=data
    counts=np.maximum(5,np.ceil(np.linalg.norm(np.diff(pts,axis=0),axis=1)/p.support.spacing)+1).astype(int)
    if counts.sum()>4096:return False
    samples=np.concatenate([np.linspace(a,b,count) for a,b,count in zip(pts[:-1],pts[1:],counts)])
    sample_heights=np.repeat(heights,counts)
    subset=np.unique(np.r_[0,np.cumsum(counts)-1])
    tangent=unit(pts[1]-pts[0]);kin=p.kinematics;tried=set()
    try:
        with p.audit.optional_search_deadline(min(12.,p.settings.arrival_time_limit*.3)):
            for direction,heading in profiled_directions(p,pts[0],normal,tangent):
                p.audit.checkpoint()
                if rigid_tool_normal_obstruction(kin,p.world,pts[0],direction,p.settings.orientation_tolerance):continue
                dev=angle(normal,direction)
                factor=deposition_height(1.,dev) if dev>p.settings.orientation_tolerance else 1.
                # Check a subset of the exact same sampled contacts first.
                # Full sampling remains mandatory for every accepted proposal.
                if not p.deposition_support.contacts(samples[subset],np.broadcast_to(direction,(len(subset),3)),sample_heights[subset]*factor).all():continue
                candidates=kin.generic_ik.upright_arrival_candidates(pts[0],direction,heading,p.q,p.settings,p.audit,rotary=False)
                for c in sorted(candidates,key=candidate_quality):
                    if not ideal_geometry(c) or c.pose.q.tobytes() in tried:continue
                    tried.add(c.pose.q.tobytes())
                    if not p.world.check_pose(c.pose,pts[0]).clear:continue
                    # Reject a fixed orientation at original contour vertices
                    # before computing the complete scalar-height sweep.
                    viable=True
                    for a,b in zip(points[:-1],points[1:]):
                        p.audit.checkpoint()
                        with position_budget(p,float(np.linalg.norm(b-a))):
                            end=kin.generic_ik.affine_continuation(b,direction,unit(b-a),c.pose.q,p.settings)
                        if end is None or not p.world.check_pose(end.pose,b).clear:
                            viable=False;break
                    if not viable:continue
                    if not p.deposition_support.contacts(samples,np.broadcast_to(direction,samples.shape),sample_heights*factor).all():continue
                    if not _fixed_wall_preflight(p,c,pts,direction):continue
                    try:
                        if _fixed_wall_trial(p,c,pts,normal,flow,heights,profiles=profiles):return True
                    except PlanningError as exc:
                        if exc.code not in _RETRYABLE:raise
                        p.audit.checkpoint()
    except PlanningError as exc:
        if exc.code!='SEGMENT_TIME_LIMIT':raise
        p.audit.checkpoint()
    return False



def constant_normal_annular_hint(path, chunk, normals, tolerance):
    """Certify that the optional radial-chart hint requires no normal winding.

    Source normals remain unchanged. A genuine winding, undefined axis or
    directional path cannot be reinterpreted as an ordinary contour.
    """
    hint=getattr(path,'annular_axis',None)
    if hint is None or len(normals)<2 or not np.isfinite(normals).all():return False
    if np.max(np.linalg.norm(normals-normals[0],axis=1))>1e-10:return False
    from .annular_motion import normal_orbit
    hint=np.asarray(hint,dtype=float)
    if hint.shape!=(3,) or not np.isfinite(hint).all():return False
    axis=chunk.to_part[:3,:3]@hint
    orbit=normal_orbit(normals,tolerance,axis_hint=axis)
    return orbit is not None and np.ptp(orbit[1])<=1e-10


def ranked_profiled_seams(path, mapped):
    """Rotate an unchanged closed contour; favor thicker local support.

    A height profile is preserved at each vertex, along with all source
    edges and their integrated flow. Greater available local bead height is
    only an ordering heuristic for an alternate start, not a support proof.
    """
    from .path_arrival import closed_wall_starts
    if mapped.thickness_scales is None:
        return []
    options = list(closed_wall_starts(path, mapped))
    cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path.points,axis=0),axis=1))]
    return sorted(options,key=lambda opt:(-float(opt[2].thickness_scales[0]),
        min(cumulative[opt[0]],cumulative[-1]-cumulative[opt[0]]),opt[0]))


def diverse_profiled_seams(path, mapped):
    """Retain the preferred supported seam, then try a distinct contour basin.

    Ordering only: a seam at least a third of the way around the source
    perimeter from the first is less likely to reproduce the same early
    deposition obstruction. No edge, normal, or height is changed here.
    """
    options = ranked_profiled_seams(path, mapped)
    if len(options) < 4:
        return options
    cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path.points, axis=0), axis=1))]
    perimeter = cumulative[-1]
    first = cumulative[options[0][0]]
    for i, (vertex, _, _) in enumerate(options[1:], 1):
        distance = abs(cumulative[vertex] - first)
        if min(distance, perimeter - distance) >= perimeter / 3:
            return [options[0], options[i], *options[1:i], *options[i+1:]]
    return options


def profiled_traversals(path, mapped):
    """Offer opposite chronological orders of the same undirected wall.

    Closed wall traversal is reversible only for generated straight source
    edges with no direction annotations. Normals are material-facing, not
    tangent vectors; reverse their order without negating them.
    """
    from dataclasses import replace
    from .path_arrival import _closed_to_roundoff
    forward = diverse_profiled_seams(path, mapped)
    if not forward:
        return []
    result = [(v, False, p, m) for v, p, m in forward]
    if (path.role != 'wall' or path.arc is not None or path.front is not None
            or path.widths is not None or path.extrusion is not None
            or not all(_closed_to_roundoff(a) for a in
                       (path.points, mapped.points, mapped.source_points))
            or any(np.any(np.linalg.norm(np.diff(a, axis=0), axis=1) <= PATH_POSITION_EPSILON)
                   for a in (path.points, mapped.points, mapped.source_points))):
        return result
    def opposite(v, p, m):
        return (v, True, replace(p, points=p.points[::-1].copy()),
                replace(m, points=m.points[::-1].copy(), normals=m.normals[::-1].copy(),
                        source_points=m.source_points[::-1].copy(),
                        volume_scales=m.volume_scales[::-1].copy(),
                        thickness_scales=m.thickness_scales[::-1].copy()))
    # Preserve the successful preferred forward basin, but give its opposite
    # chronological order a full independent trial before spending the rest
    # on forward-only starts. The unchanged original seam is also available.
    reverse = [opposite(v,p,m) for v,p,m in forward]
    reverse.append(opposite(0,path,mapped))
    return [result[0], reverse[0], *[o for pair in zip(result[1:], reverse[1:]) for o in pair], reverse[-1], (0, False, path, mapped)]


def narrow_wall_traversal_order(options, chunk, current_point, settings):
    """Search short-edge starts before long strokes on narrow profiled walls.

    The rank is a search heuristic only; all candidates retain their original
    geometry and ordinary collision, volume and golden-quality predicates.
    Leave other wall shapes and the existing alternative set unchanged.
    """
    from .math3d import transform_points
    if not options or current_point is None:return options
    first=transform_points(chunk.to_part,options[0][3].points)
    lengths=np.linalg.norm(np.diff(first,axis=0),axis=1)
    if (not len(lengths) or not np.isfinite(lengths).all()
            or lengths.min()<=PATH_POSITION_EPSILON
            or lengths.min()>settings.line_width or lengths.max()<4*lengths.min()):return options
    def rank(option):
        pts=transform_points(chunk.to_part,option[3].points[:2])
        short=np.linalg.norm(pts[1]-pts[0])<=settings.line_width
        return (not short,float(np.linalg.norm(pts[0]-current_point)) if short else 0.)
    return sorted(options,key=rank)


@timed('deposition.profiled_wall_seam')
def try_profiled_seams(p, chunk, path, mapped, points, normals, material_area, path_index):
    """A changed seam can avoid a chronological deposition dead end.

    Called only after the fixed-frame proposal declined, for closed profiled
    walls with a certified nominal obstruction. Each alternate uses the
    ordinary source-edge planner, but on an isolated full-path suffix. A
    failed trial never changes the accepted occupancy or instruction prefix.
    """
    from .audit import advisory_path_motion
    from .path_arrival import _closed_to_roundoff
    from .math3d import transform_points
    if (getattr(p,'_in_edge_recovery',False) or getattr(p,'_in_profiled_seam_trial',False)
            or getattr(p,'_verify_prefix',None) is not None
            or p.settings.intent!='auto' or p.settings.intent_regions
            or path.role!='wall' or path.arc is not None or path.front is not None
            or path.widths is not None or path.extrusion is not None
            or mapped.thickness_scales is None or len(points)<4
            or not _closed_to_roundoff(points)
            or np.max(np.linalg.norm(normals-normals[0],axis=1))>1e-8
            or not p.world.has_material_geometry() or p.world.material_geometry is not p.support
            or p.world.assumed_solids
            or not rigid_tool_normal_obstruction(p.kinematics,p.world,points[0],unit(normals[0]),p.settings.orientation_tolerance)):
        return False
    # A radial chart may mark even a locally stationary normal. A spindle
    # seed is then only a search preference; ordinary arrival is an independent
    # physically checked candidate family. Do not change any mapped geometry,
    # flow or source normal, and retain the original hinted family as fallback.
    unhinted_ok=constant_normal_annular_hint(path,chunk,normals,p.settings.orientation_tolerance)
    families=[(False,path)]
    if unhinted_ok:families.insert(0,(True,replace(path,annular_axis=None)))
    for unhinted,family in families:
        options=profiled_traversals(family,mapped)
        options=narrow_wall_traversal_order(options,chunk,getattr(p,'current_point',None),p.settings)
        if not options:continue
        # Keep the established fast traversal search, then give the same exact
        # geometries an independent opportunity with ordinary edge recovery.
        # The outer path transaction owns all material; a nested successful edge
        # can only commit to that private suffix, never the live planner.
        allowance=min(60.,2*p.settings.segment_time_limit,p.settings.arrival_time_limit)
        progress={}
        timed_out=set()
        for recover_edges in (False, True):
            # A prior arrival-only failure is less promising than a traversal
            # that actually deposited material. Stable ordering preserves the
            # original seam preference among otherwise equal observations.
            ordered=sorted(options,key=lambda x:-progress.get((x[0],x[1]),0)) if recover_edges else options
            try:
                with p.audit.optional_search_deadline(allowance):
                    for vertex,reverse,proposal,values in ordered:
                        p.audit.checkpoint()
                        trial=EdgeTrial(p);t=trial.planner
                        t._context=dict(p._context);t._resume_path_boundary=None
                        t._path_beads=[];trial.path_n=0
                        t._in_profiled_seam_trial=True
                        t._in_edge_recovery=not recover_edges
                        try:
                            # Inner edge deadlines cannot extend the outer trial.
                            candidate_seconds = min(p.settings.segment_time_limit, allowance / min(3, len(options)))
                            if recover_edges:
                                candidate_seconds = min(allowance/2, p.settings.segment_time_limit)
                            with t.audit.deadline(candidate_seconds, operation='profiled_seam', source_vertex=vertex, reverse=reverse):
                                with advisory_path_motion():
                                    result=t._plan_path_impl(chunk,proposal,values,material_area,path_index)
                                endpoint=transform_points(chunk.to_part,values.points[-1:])[0]
                                if (not result or len(t.support.beads)<=trial.b
                                        or np.linalg.norm(t.current_point-endpoint)>t.settings.position_tolerance+1e-9
                                        or not t.world.check_pose(t.kinematics.forward(t.q),endpoint).clear):
                                    continue
                                t.audit.checkpoint()
                            p.audit.checkpoint()
                        except PlanningError as exc:
                            if exc.code not in _RETRYABLE:raise
                            if not recover_edges:progress[(vertex,reverse)]=len(t.support.beads)-trial.b
                            if exc.code=='SEGMENT_TIME_LIMIT':timed_out.add((vertex,reverse))
                            p.audit.emit('profiled_seam_declined','Private alternate wall traversal declined',level='INFO',
                                         data={'source_vertex':vertex,'reverse':reverse,'code':exc.code,'candidate_seconds':candidate_seconds,
                                               'edge_recovery_enabled':recover_edges,'ordinary_arrival':unhinted})
                            p.audit.checkpoint()
                            continue
                        if not preserves_future_access(p,trial):continue
                        p._path_beads=[];trial.commit()
                        for name in ('_active_chunk','_context','_path_index','_supported_path','_field_active','_curve',
                                     '_annular_spindle_axis','_annular_arrival_path','_prefer_bed_yaw'):
                            if hasattr(t,name):setattr(p,name,getattr(t,name))
                        p.plan.stats['profiled_seam_recoveries']=p.plan.stats.get('profiled_seam_recoveries',0)+1
                        p.audit.emit('profiled_seam_committed','Validated complete alternate variable-height wall traversal',
                                     data={'source_vertex':vertex,'reverse':reverse,'original_geometry_retained':True,
                                           'edge_recovery_enabled':recover_edges,'beads':len(p.support.beads)-trial.b})
                        if unhinted:
                            p.plan.stats['unhinted_profiled_wall_recoveries']=p.plan.stats.get('unhinted_profiled_wall_recoveries',0)+1
                            p.audit.emit('unhinted_profiled_wall_committed','Validated stationary-normal wall using ordinary arrival instead of an optional spindle seed',data={'source_vertex':vertex,'reverse':reverse,'normal_winding_degrees':0.})
                        return True
            except PlanningError as exc:
                if exc.code!='SEGMENT_TIME_LIMIT':raise
                p.audit.checkpoint()
        # The earlier rounds cap a complete wall at a single-segment limit.
        # Retry the most promising timed-out chronology once, with a separate
        # whole-wall allowance. Individual operation deadlines remain intact.
        if timed_out:
            from .sharp_return_wall import whole_wall_allowances
            _, proof_seconds=whole_wall_allowances(p.settings)
            ranked=sorted((o for o in options if (o[0],o[1]) in timed_out),
                          key=lambda o:-progress.get((o[0],o[1]),0))
            if ranked:
                vertex,reverse,proposal,values=ranked[0]
                trial=EdgeTrial(p);t=trial.planner
                t._context=dict(p._context);t._resume_path_boundary=None
                t._path_beads=[];trial.path_n=0
                t._in_profiled_seam_trial=True;t._in_edge_recovery=False
                try:
                    with p.audit.optional_search_deadline(proof_seconds):
                        with advisory_path_motion():
                            result=t._plan_path_impl(chunk,proposal,values,material_area,path_index)
                        endpoint=transform_points(chunk.to_part,values.points[-1:])[0]
                        thickness=path.thickness if path.thickness is not None else p.settings.layer_height
                        scales=values.volume_scales
                        expected=float(np.sum(np.linalg.norm(np.diff(values.source_points,axis=0),axis=1)*(scales[:-1]+scales[1:])*.5)*thickness*p.settings.line_width/material_area)
                        actual=sum(c.extrusion for c in t.plan.instructions[trial.n:] if c.kind=='extrude')
                        if (result and len(t.support.beads)>trial.b and np.isfinite(expected) and expected>0
                                and np.isfinite(actual) and abs(actual-expected)<=max(1e-12,.05*expected)
                                and np.linalg.norm(t.current_point-endpoint)<=t.settings.position_tolerance+1e-9
                                and t.world.check_pose(t.kinematics.forward(t.q),endpoint).clear
                                and preserves_future_access(p,trial)):
                            t.audit.checkpoint();p.audit.checkpoint()
                            p._path_beads=[];trial.commit()
                            for name in ('_active_chunk','_context','_path_index','_supported_path','_field_active','_curve',
                                         '_annular_spindle_axis','_annular_arrival_path','_prefer_bed_yaw'):
                                if hasattr(t,name):setattr(p,name,getattr(t,name))
                            p.plan.stats['profiled_seam_recoveries']=p.plan.stats.get('profiled_seam_recoveries',0)+1
                            p.audit.emit('profiled_wall_proof_committed','Completed timed-out profiled seam with separate whole-wall allowance',data={'source_vertex':vertex,'reverse':reverse,'ordinary_arrival':unhinted,'proof_seconds':proof_seconds})
                            return True
                except PlanningError as exc:
                    if exc.code not in _RETRYABLE:raise
                    p.audit.checkpoint()
    return False


@timed("deposition.coherent_wall")
def try_coherent_wall(p,path,mapped,points,normals,ends,strategies,amounts,thickness):
    """Only a bounded optional proposal; ordinary unrestricted search is fallback."""
    # Open generated straight strokes can suffer the same chronological trap
    # as a closed wall. Preserve each mapped amount (including variable width)
    # and prove the full stroke privately; never join its endpoints.
    closed = len(points)>1 and np.linalg.norm(points[0]-points[-1])<=PATH_POSITION_EPSILON
    open_straight = False
    if not closed and len(points)>1 and path.front is None and path.extrusion is None and mapped.thickness_scales is None:
        delta=np.diff(points,axis=0); lens=np.linalg.norm(delta,axis=1)
        if np.all(lens>PATH_POSITION_EPSILON):
            direction=delta[0]/lens[0]
            open_straight=bool(np.all(delta@direction>0) and np.max(np.linalg.norm(np.cross(delta,direction),axis=1))<=PATH_POSITION_EPSILON)
    if (getattr(p,'_in_edge_recovery',False) or getattr(p,'_in_profiled_seam_trial',False)
            or getattr(p,'_verify_prefix',None) is not None
            or p.settings.intent!='auto' or p.settings.intent_regions or path.role!='wall'
            or path.arc is not None
            or len(ends)<3 or len(points)!=len(ends)+1
            or not np.array_equal(ends,np.arange(1,len(points))) or np.any(strategies)
            or not (closed or open_straight)
            or np.max(np.linalg.norm(normals-normals[0],axis=1))>1e-8
            or not p.kinematics.generic_ik.affine_translation_axes
            or not p.world.has_material_geometry() and not p.world.assumed_solids):return False
    n=unit(normals[0]);kin=p.kinematics
    if mapped.thickness_scales is not None:
        return try_profiled_wall(p,mapped,points,n,amounts,thickness)
    # Avoid paying for a whole-contour search on routine planar walls.
    obstructed=bool(rigid_tool_normal_obstruction(kin,p.world,points[0],n,p.settings.orientation_tolerance))
    # A negative part-space elevation is a proposal trigger, not a collision
    # proof. The inscribed-box bound can be inconclusive while the real tool
    # or already deposited material obstructs a later edge.
    if not obstructed and n[2]>=-1e-8:return False
    # Cheap contact screen: no new material is allowed to count as substrate.
    # Bound by the actual contact-sampling work, not an unrelated edge
    # count: valid tessellated walls may have many short straight edges.
    # The existing absolute trial deadline also bounds collision/IK work.
    counts=np.maximum(5,np.ceil(np.linalg.norm(np.diff(points,axis=0),axis=1)/p.support.spacing)+1)
    if counts.sum()>4096:return False
    samples=np.concatenate([np.linspace(a,b,int(count))
                            for a,b,count in zip(points[:-1],points[1:],counts)])
    tangent=unit(points[1]-points[0]); tried=set()
    allowance=min(12.,p.settings.arrival_time_limit*.3)
    held=None
    # Reserve an independent, short held-frame probe for oblique downward
    # contours with an inconclusive bed bound. Do not let upright arrival
    # detours consume the entire allowance before this continuation is tried.
    # Preserve the existing upright family and full ordinary fallback.
    if not obstructed:
        try:
            with p.audit.optional_search_deadline(min(2.,allowance/4)):
                held=_held_wall_candidate(p,points,samples,n,thickness)
        except PlanningError as exc:
            if exc.code!='SEGMENT_TIME_LIMIT':raise
            p.audit.checkpoint()
    try:
        upright_allowance=allowance if obstructed else (allowance*.75 if held is None else min(3.,allowance/2))
        with p.audit.optional_search_deadline(upright_allowance):
            for direction in wall_directions(n):
                p.audit.checkpoint()
                if rigid_tool_normal_obstruction(kin,p.world,points[0],direction,p.settings.orientation_tolerance):continue
                dev=angle(n,direction);h=deposition_height(thickness,dev) if dev>p.settings.orientation_tolerance else thickness
                if not p.deposition_support.contacts(samples,np.broadcast_to(direction,samples.shape),h).all():continue
                heading=tangent-direction*np.dot(tangent,direction)
                if np.linalg.norm(heading)<1e-8:continue
                heading=unit(heading)
                candidates=kin.generic_ik.upright_arrival_candidates(points[0],direction,heading,p.q,p.settings,p.audit,rotary=False)
                for c in sorted(candidates,key=candidate_quality):
                    if not ideal_geometry(c) or c.pose.q.tobytes() in tried:continue
                    tried.add(c.pose.q.tobytes())
                    if not p.world.check_pose(c.pose,points[0]).clear:continue
                    if not obstructed and not _fixed_wall_preflight(p,c,points,direction):continue
                    try:
                        if _fixed_wall_trial(p,c,points,n,amounts,thickness):return True
                    except PlanningError as exc:
                        if exc.code not in _RETRYABLE:raise
                        p.audit.checkpoint()
    except PlanningError as exc:
        if exc.code!='SEGMENT_TIME_LIMIT':raise
        p.audit.checkpoint()
    if held is not None:
        try:
            with p.audit.optional_search_deadline(min(4.,allowance/4)):
                if _fixed_wall_trial(p,held,points,n,amounts,thickness):return True
        except PlanningError as exc:
            if exc.code not in _RETRYABLE:raise
            p.audit.checkpoint()
    return False


def try_collision_seam(p, point, normal, tangent, extrusion):
    """Retry an uncommitted straight edge after a colliding continuation."""
    from .deposition_recovery import _eligible
    if (p._field_active or p._curve is not None or getattr(p,'_in_edge_recovery',False)
            or p.settings.intent != 'auto' or p.settings.intent_regions
            or getattr(p,'_height_profile',None) is not None
            or getattr(p,'_target_start_normal',None) is None
            or not np.array_equal(p._target_start_normal, normal)
            or not _eligible(p,p.current_point,field_only=False)
            or not p.kinematics.generic_ik.affine_translation_axes):
        return False
    points = np.array([p.current_point, point])
    if np.linalg.norm(points[1]-points[0]) <= PATH_POSITION_EPSILON:
        return False
    p.audit.emit('collision_seam_begin','Testing independent checked arrivals for the obstructed source edge',
                 data={'start':points[0], 'end':point})
    seen = set()
    viable = 0
    try:
        with p.audit.optional_search_deadline(min(8., p.settings.segment_time_limit)):
            for direction, heading in profiled_directions(p, points[0], normal, tangent):
                p.audit.checkpoint()
                candidates = p.kinematics.generic_ik.upright_arrival_candidates(
                    points[0],direction,heading,p.q,p.settings,p.audit,rotary=False)
                for c in sorted(candidates,key=candidate_quality):
                    key = c.pose.q.tobytes()
                    if key in seen:
                        continue
                    seen.add(key)
                    actual_up = c.pose.frames[p.machine.bed][:3,:3].T @ c.pose.up
                    if not _fixed_wall_preflight(p,c,points,actual_up):
                        continue
                    viable += 1
                    try:
                        if _fixed_wall_trial(p,c,points,normal,[extrusion],p._layer_thickness,require_seam=True):
                            return True
                    except PlanningError as exc:
                        if exc.code not in _RETRYABLE:
                            raise
                        p.audit.checkpoint()
    except PlanningError as exc:
        if exc.code != 'SEGMENT_TIME_LIMIT':
            raise
        p.audit.checkpoint()
    p.audit.emit('collision_seam_declined','Bounded independent seam proposals declined',
                 data={'distinct_postures':len(seen),'preflight_clear':viable})
    return False
