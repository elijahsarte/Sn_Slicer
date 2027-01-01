"""Private whole-wall seam proposals for sharp returning profiled geometry.

A sharp short outgoing edge may be enclosed by an earlier bead. The normal
field need not be constant for an exact cyclic change of starting vertex.
Original chronological edge order, all markers, normal and scalar profiles
are retained. No acceptance predicate is relaxed.
"""
from dataclasses import replace
import time
import numpy as np
from .audit import PlanningError, advisory_path_motion
from .deposition_recovery import EdgeTrial, _RETRYABLE
from .future_access import preserves_future_access, local_short_targets, _contains_ball
from .math3d import transform_points, PATH_POSITION_EPSILON
from .path_arrival import closed_wall_starts, _closed_to_roundoff
from .performance import timed


def _profiled_wall_eligible(path, mapped):
    """Common geometry restrictions; no seam or local-screen heuristic."""
    if (path.role != 'wall' or path.arc is not None or path.front is not None
            or path.widths is not None or path.extrusion is not None
            or path.annular_axis is not None or mapped.thickness_scales is None
            or len(path.points)<4 or len(mapped.points)<4
            or not all(_closed_to_roundoff(a) for a in (path.points,mapped.points,mapped.source_points))
            or not np.isfinite(mapped.points).all() or not np.isfinite(mapped.normals).all()
            or np.max(np.linalg.norm(mapped.normals-mapped.normals[0],axis=1))<=1e-8):
        return False
    return True


def has_local_access_candidates(path, mapped, settings):
    """Recognize accumulated turns even when no single source corner returns.

    This is a proposal gate, not an acceptance test. The exact
    post-compaction motion planner still determines actual local rejections.
    """
    if not _profiled_wall_eligible(path, mapped):
        return False
    points = np.asarray(mapped.points)
    ends = np.flatnonzero(np.linalg.norm(np.diff(points, axis=0), axis=1)
                         > PATH_POSITION_EPSILON) + 1
    return any(local_short_targets(points, ends, i, settings, -1)
               for i in range(len(ends)))


def sharp_return_vertices(path, mapped, settings):
    """Rank actual source corners by the turn of their mapped incident edges.

    Use unique, non-marker source vertices on walls with a short mapped edge.
    The return itself need not be short: another edge can trigger local
    lookahead rejection. An obtuse turn indicates a returning edge.
    This is a proposal heuristic, not a quality or collision cap.
    Return at most four candidates. The ordinary planner remains a fallback.
    """
    if not _profiled_wall_eligible(path, mapped):
        return []
    # Mapping can insert many samples and duplicate height-boundary markers.
    # Do not reverse or compact those markers to make a seam available.
    points=np.asarray(mapped.points)
    lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
    if not np.any((lengths>=settings.minimum_deposition_segment_mm)&(lengths<=settings.line_width)):
        return []
    candidates=[]
    for i in range(1,len(path.points)-1):
        hits=np.flatnonzero(np.all(mapped.source_points[:-1]==path.points[i],axis=1))
        if len(hits)!=1:continue
        j=int(hits[0])
        if j==0:continue
        a=points[j]-points[j-1];b=points[j+1]-points[j]
        al=float(np.linalg.norm(a));bl=float(np.linalg.norm(b))
        if al<=PATH_POSITION_EPSILON or bl<settings.minimum_deposition_segment_mm:continue
        turn=float(np.arctan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b)))
        if np.dot(a,b)<0.:candidates.append((bl>settings.line_width,turn,i))
    # Keep existing short-return priorities; add long returns only to spare
    # slots in the bounded candidate list.
    return [i for _,_,i in sorted(candidates,key=lambda x:(x[0],-x[1],x[2]))[:4]]


def _reversed_profiled(path, mapped):
    """Return the exact undirected reversal, or None for degenerate markers."""
    reversible = all(np.isfinite(a).all() and
                     np.all(np.linalg.norm(np.diff(a, axis=0), axis=1) > PATH_POSITION_EPSILON)
                     for a in (path.points, mapped.points, mapped.source_points))
    if not reversible:
        return None
    thickness = (None if mapped.thickness_scales is None
                 else mapped.thickness_scales[::-1].copy())
    return (replace(path, points=path.points[::-1].copy()),
            replace(mapped, points=mapped.points[::-1].copy(), normals=mapped.normals[::-1].copy(),
                    source_points=mapped.source_points[::-1].copy(),
                    volume_scales=mapped.volume_scales[::-1].copy(), thickness_scales=thickness))


def nominal_local_enclosure_count(path, mapped, settings):
    """Count nominal beads that enclose a next local short target.

    Proposal ordering only: the private proof still uses actual deposition
    sweeps and collision checks. Each bead uses the mapped normal, line width
    and scalar layer thickness at the ending vertex.
    """
    if mapped.thickness_scales is None:
        return 0
    points = np.asarray(mapped.points)
    ends = np.flatnonzero(np.linalg.norm(np.diff(points, axis=0), axis=1)
                          > PATH_POSITION_EPSILON) + 1
    thickness = path.thickness if path.thickness is not None else settings.layer_height
    count = 0
    for position in range(len(ends)):
        targets = local_short_targets(points, ends, position, settings, -1)
        if not targets:
            continue
        i = int(ends[position]); a, b = points[i-1], points[i]
        up = np.asarray(mapped.normals[i], dtype=float)
        up_length = float(np.linalg.norm(up))
        height = float(thickness * mapped.thickness_scales[i])
        axis = b - a; length = float(np.linalg.norm(axis))
        if up_length <= 1e-12 or height <= 0 or length <= PATH_POSITION_EPSILON:
            continue
        up = up / up_length; axis = axis / length
        side = np.cross(up, axis); side_length = float(np.linalg.norm(side))
        if side_length <= 1e-8:
            continue
        side = side / side_length
        bead = ((a + b) * .5 - up * height * .5, np.array((axis, side, up)),
                np.array((length * .5, settings.line_width * .5, height * .5)))
        count += sum(_contains_ball(bead, point, radius) for _, point, radius in targets)
    return count


def nominal_local_enclosure(path, mapped, settings):
    return nominal_local_enclosure_count(path, mapped, settings) > 0


def deferred_complete_wall(path, mapped, settings, source=0):
    """Offer complete proofs in the traversal least obstructed by local targets."""
    candidates = [(source, False, path, mapped, True)]
    reversed_pair = _reversed_profiled(path, mapped)
    if reversed_pair is not None:
        reversed_path, reversed_mapped = reversed_pair
        forward_enclosures = nominal_local_enclosure_count(path, mapped, settings)
        reverse_enclosures = nominal_local_enclosure_count(reversed_path, reversed_mapped, settings)
        if reverse_enclosures < forward_enclosures:
            candidates.insert(0, (source, True, reversed_path, reversed_mapped, True))
    return candidates


def sharp_return_traversals(path, mapped, settings):
    """Interleave opposite exact traversals at ranked sharp-return seams.

    Only reverse undirected, nondegenerate source and mapped edges. Marker
    redistribution can depend on chronology; leave those paths forward-only.
    Normals and scalar values belong to vertices and are not negated.
    """
    options = list(closed_wall_starts(path, mapped,
                                    source_vertices=sharp_return_vertices(path, mapped, settings)))
    for vertex, proposal, values in options:
        yield vertex, False, proposal, values
        reversed_pair = _reversed_profiled(proposal, values)
        if reversed_pair is not None:
            yield vertex, True, *reversed_pair


def whole_wall_allowances(settings):
    """Separate a complete chronological proof from a single-segment search.

    Preserve the former strict-seam allowance. A proof may contain hundreds
    of individually bounded scalar-height segments, so give it a separate
    whole-wall cap derived from the existing arrival and segment settings.
    The proof remains bounded and cannot extend an enclosing audit deadline.
    """
    segment = float(settings.segment_time_limit)
    arrival = float(settings.arrival_time_limit)
    strict = min(60., 2*segment, arrival)*.5
    proof = min(2*segment, arrival)
    return strict, proof


def whole_wall_hard_allowance(settings, point_count):
    """Scale the bounded proof envelope with the mapped wall size.

    A fixed 2P hard cap (120 s at default settings) is independent of how
    many mapped source edges a complete wall contains.  Give each mapped
    point a bounded progress credit of segment_time_limit/8, while keeping
    the existing 2P floor and a 12P ceiling.  This changes only the private
    complete-wall proof allowance; every individual segment keeps its own
    deadline and parent audit deadlines remain binding.
    """
    segment = float(settings.segment_time_limit)
    _, proof = whole_wall_allowances(settings)
    floor = 2*proof
    scaled = max(0, int(point_count)-1) * segment / 8.
    return max(floor, min(12*proof, scaled))


def whole_wall_record_allowance(settings, point_count):
    """Bound buffered trial records by the scaled complete-wall envelope.

    Rejected candidate searches can emit many sampled-collision records per
    completed source edge.  Keep the original 50000-record limit for single
    segment trials.  A complete-wall trial uses the same bounded allowance
    as its deadline: 256 records per allowed second, with a 300000-record
    ceiling.  This preserves a finite memory bound while not rejecting an
    in-budget whole-wall proof merely because earlier candidate searches
    were verbose.  No acceptance predicate or event content changes.
    """
    allowance = whole_wall_hard_allowance(settings, point_count)
    return max(50000, min(300000, int(np.ceil(allowance*256.))))


class WallProofProgress:
    """Bounded extension of a private chronological proof at checked edges.

    Never renew a stalled or expired edge. Child segment/arrival deadlines
    remain independent, and the enclosing absolute cap is never extended.
    A callback is installed only on the private complete-wall proposal.
    """
    def __init__(self, audit, hard_deadline, segment_seconds):
        self.audit = audit
        self.hard_deadline = hard_deadline
        self.segment_seconds = float(segment_seconds)
        self.completed_edges = 0
        self.extensions = 0

    def __call__(self, audit):
        if audit is not self.audit:
            return
        audit.checkpoint()
        now = time.monotonic()
        deadline = audit._deadline
        # Check again after the cooperative checkpoint. Do not resurrect an
        # expired proof, including one that expired during its last edge.
        if deadline is None or deadline <= now:
            return
        self.completed_edges += 1
        if deadline-now >= self.segment_seconds*.5:
            return
        extended = min(self.hard_deadline, deadline+self.segment_seconds)
        if extended <= deadline:
            return
        audit._deadline = extended
        self.extensions += 1
        audit.emit('sharp_return_proof_progress',
                   'Extend bounded private wall proof after completed source edge',
                   level='INFO', data={'completed_edges':self.completed_edges,
                       'extension_seconds':extended-deadline,
                       'extensions':self.extensions})


@timed('deposition.sharp_return_seams')
def try_sharp_return_seams(p, chunk, path, mapped, material_area, path_index, *, alternate=None):
    if (getattr(p,'_in_profiled_seam_trial',False) or getattr(p,'_in_edge_recovery',False)
            or getattr(p,'_verify_prefix',None) is not None or p.settings.intent!='auto'
            or p.settings.intent_regions or not p.world.has_material_geometry()
            or p.world.material_geometry is not p.support or p.world.assumed_solids):return False
    # A caller-selected alternate is already rotated. Preserve its source
    # identity, arrival cap and traversal in both private passes.
    source, arrival_limit = alternate if alternate is not None else (0, None)
    arrival_options = {} if alternate is None else {'arrival_limit':arrival_limit}
    options=[] if alternate is not None else list(sharp_return_traversals(path,mapped,p.settings))
    if not options:
        # Accumulated turns can trigger the local screen even with no eligible
        # sharp seam (including height markers). First prove the unchanged
        # order with the strict screen in a transaction. Only a recorded
        # local rejection or strict timeout permits the atomic fallback.
        if not has_local_access_candidates(path, mapped, p.settings):return False
        options=[(source,False,path,mapped)]
    # The local lookahead predicate is only an advisory rejection of a
    # candidate, not a collision certificate. If strict proposals encounter
    # that predicate, a complete chronological private proof may supersede
    # it. The original source order remains available for this final trial.
    options=[(*option,False) for option in options]+deferred_complete_wall(path,mapped,p.settings,source)
    local_rejected=False
    strict_timed_out=False
    thickness=path.thickness if path.thickness is not None else p.settings.layer_height
    # Same source integral as _plan_path_impl for generated profiled walls.
    scales=mapped.volume_scales
    expected=float(np.sum(np.linalg.norm(np.diff(mapped.source_points,axis=0),axis=1)*
                           (scales[:-1]*.5+scales[1:]*.5))*thickness*p.settings.line_width/material_area)
    if not np.isfinite(expected) or expected<=0:return False
    strict_allowance, proof_allowance = whole_wall_allowances(p.settings)
    proof_hard_allowance = whole_wall_hard_allowance(p.settings, len(mapped.points))
    allowance = strict_allowance + proof_hard_allowance
    try:
        with p.audit.optional_search_deadline(allowance):
            # Reserve a complete chronological proof before strict seam trials.
            # Fair shares keep one expensive seam from starving every later
            # candidate. Read the audit's actual enclosing deadline so nested
            # callers never extend their parent allowance.
            reserve=min(proof_hard_allowance, max(0.,p.audit._deadline-time.monotonic())*proof_hard_allowance/allowance)
            for index,(vertex,reverse,proposal,values,defer_local) in enumerate(options):
                p.audit.checkpoint()
                if defer_local and not (local_rejected or strict_timed_out):continue
                remaining=max(0.,p.audit._deadline-time.monotonic())
                if defer_local:
                    trial_seconds=min(proof_allowance,remaining)
                    hard_deadline=min(p.audit._deadline,time.monotonic()+proof_hard_allowance)
                else:
                    # The original strict budget is divided among seam trials;
                    # the separately reserved proof budget includes overhead.
                    trial_seconds=min(p.settings.segment_time_limit,
                                      max(0.,remaining-reserve)/(len(options)-1-index))
                if trial_seconds<=0:continue
                trial=EdgeTrial(p);t=trial.planner
                t._context=dict(p._context);t._resume_path_boundary=None
                t._path_beads=[];trial.path_n=0
                t._in_profiled_seam_trial=True;t._in_edge_recovery=False
                t._defer_local_access_in_complete_trial=defer_local
                if defer_local:
                    t.audit.records_limit=whole_wall_record_allowance(p.settings,len(values.points))
                    t._complete_wall_progress=WallProofProgress(t.audit,hard_deadline,p.settings.segment_time_limit)
                try:
                    with t.audit.deadline(trial_seconds,operation='sharp_return_seam',source_vertex=vertex,reverse=reverse):
                        with advisory_path_motion():
                            result=t._plan_path_impl(chunk,proposal,values,material_area,path_index,**arrival_options)
                        actual=sum(c.extrusion for c in t.plan.instructions[trial.n:] if c.kind=='extrude')
                        endpoint=transform_points(chunk.to_part,values.points[-1:])[0]
                        if (not result or len(t.support.beads)<=trial.b or not np.isfinite(actual)
                                or abs(actual-expected)>max(1e-12,.05*expected)
                                or np.linalg.norm(t.current_point-endpoint)>t.settings.position_tolerance+1e-9
                                or not t.world.check_pose(t.kinematics.forward(t.q),endpoint).clear
                                or not preserves_future_access(p,trial)):continue
                        t.audit.checkpoint()
                    p.audit.checkpoint()
                except PlanningError as exc:
                    if exc.code not in _RETRYABLE:raise
                    def has_local(reason):
                        return reason.get('code')=='LOCAL_FUTURE_ACCESS_BLOCKED' or any(
                            has_local(child) for child in reason.get('causes',()))
                    strict_timed_out |= not defer_local and exc.code=='SEGMENT_TIME_LIMIT'
                    reason = exc.as_reason()
                    # Private records disappear on rollback. Keep the last
                    # observed enclosure for each screen, independently of
                    # the terminal error (which can be a different cause).
                    witnesses = {}
                    for name, args, kwargs, _ in t.audit.records:
                        if name == 'emit' and args and args[0] in (
                                'local_future_access_declined', 'future_access_declined'):
                            witnesses[args[0]] = kwargs.get('data', {})
                    local_rejected |= has_local(reason) or 'local_future_access_declined' in witnesses
                    p.audit.emit('sharp_return_seam_declined', 'Private sharp-return wall trial declined',
                                 level='INFO', data={'source_vertex':vertex, 'reverse':reverse,
                                                     'code':exc.code, 'reason':reason,
                                                     'last_access_witnesses':witnesses,
                                                     'deferred_local_advisory':defer_local,
                                                     'private_commands':len(t.plan.instructions)-trial.n})
                    p.audit.checkpoint();continue
                p._path_beads=[];trial.commit()
                for name in ('_active_chunk','_context','_path_index','_supported_path','_field_active','_curve',
                             '_annular_spindle_axis','_annular_arrival_path','_prefer_bed_yaw'):
                    if hasattr(t,name):setattr(p,name,getattr(t,name))
                p.plan.stats['sharp_return_seam_recoveries']=p.plan.stats.get('sharp_return_seam_recoveries',0)+1
                p.audit.emit('sharp_return_seam_committed','Validated entire profiled wall beginning at sharp return',data={'source_vertex':vertex,'reverse':reverse,'deferred_local_advisory':defer_local,'source_filament_mm':expected,'executed_filament_mm':actual,'beads':len(p.support.beads)-trial.b,
                    'proof_extensions':getattr(getattr(t,'_complete_wall_progress',None),'extensions',0),
                    'proof_completed_edges':getattr(getattr(t,'_complete_wall_progress',None),'completed_edges',0)})
                return True
    except PlanningError as exc:
        if exc.code!='SEGMENT_TIME_LIMIT':raise
        p.audit.checkpoint()
    return False


def stationary_local_proof_eligible(path, mapped, points, normals, ends, settings):
    """The same advisory screen can obstruct a stationary profiled wall.

    Unlike seam rotation, an original-order proof does not need to remove an
    optional spindle hint or rearrange any scalar boundary. Use the actual
    compacted points/ends that the live planner would screen.
    """
    if (path.role!='wall' or path.arc is not None or path.front is not None
            or path.widths is not None or path.extrusion is not None
            or mapped.thickness_scales is None or len(points)<4
            or not all(_closed_to_roundoff(a) for a in (path.points,mapped.source_points,points))
            or not np.isfinite(points).all() or not np.isfinite(normals).all()
            or np.max(np.linalg.norm(normals-normals[0],axis=1))>1e-8):
        return False
    return any(local_short_targets(points,ends,i,settings,-1) for i in range(len(ends)))


@timed('deposition.stationary_local_wall_proof')
def try_stationary_local_proof(p, chunk, path, mapped, points, normals, ends,
                               strategies, material_area, path_index):
    """Last atomic original-order proof after the stationary alternatives.

    Defer only the same-wall advisory prediction in the private transaction.
    All physical checks and subsequent-wall screening remain mandatory.
    """
    if (getattr(p,'_in_profiled_seam_trial',False) or getattr(p,'_in_edge_recovery',False)
            or getattr(p,'_verify_prefix',None) is not None or p.settings.intent!='auto'
            or p.settings.intent_regions or np.any(strategies)
            or not p.world.has_material_geometry() or p.world.material_geometry is not p.support
            or p.world.assumed_solids
            or not stationary_local_proof_eligible(path,mapped,points,normals,ends,p.settings)):
        return False
    thickness=path.thickness if path.thickness is not None else p.settings.layer_height
    scales=mapped.volume_scales
    expected=float(np.sum(np.linalg.norm(np.diff(mapped.source_points,axis=0),axis=1)*
                           (scales[:-1]*.5+scales[1:]*.5))*thickness*p.settings.line_width/material_area)
    if not np.isfinite(expected) or expected<=0:return False
    _,proof=whole_wall_allowances(p.settings)
    hard_allowance=whole_wall_hard_allowance(p.settings,len(points))
    try:
        with p.audit.optional_search_deadline(hard_allowance):
            hard=p.audit._deadline
            seconds=min(proof,max(0.,hard-time.monotonic()))
            if seconds<=0:return False
            trial=EdgeTrial(p);t=trial.planner
            t._context=dict(p._context);t._resume_path_boundary=None
            t._path_beads=[];trial.path_n=0
            t._in_profiled_seam_trial=True;t._in_edge_recovery=False
            t._defer_local_access_in_complete_trial=True
            t._complete_wall_progress=WallProofProgress(t.audit,hard,p.settings.segment_time_limit)
            with t.audit.deadline(seconds,operation='stationary_local_wall_proof'):
                with advisory_path_motion():
                    result=t._plan_path_impl(chunk,path,mapped,material_area,path_index)
                actual=sum(c.extrusion for c in t.plan.instructions[trial.n:] if c.kind=='extrude')
                endpoint=transform_points(chunk.to_part,mapped.points[-1:])[0]
                if (not result or len(t.support.beads)<=trial.b or not np.isfinite(actual)
                        or abs(actual-expected)>max(1e-12,.05*expected)
                        or np.linalg.norm(t.current_point-endpoint)>t.settings.position_tolerance+1e-9
                        or not t.world.check_pose(t.kinematics.forward(t.q),endpoint).clear
                        or not preserves_future_access(p,trial)):
                    return False
                t.audit.checkpoint()
            p.audit.checkpoint()
            p._path_beads=[];trial.commit()
            for name in ('_active_chunk','_context','_path_index','_supported_path','_field_active','_curve',
                         '_annular_spindle_axis','_annular_arrival_path','_prefer_bed_yaw'):
                if hasattr(t,name):setattr(p,name,getattr(t,name))
            p.plan.stats['stationary_local_wall_proofs']=p.plan.stats.get('stationary_local_wall_proofs',0)+1
            p.audit.emit('stationary_local_wall_proof_committed','Validated original-order stationary profiled wall',
                         data={'source_filament_mm':expected,'executed_filament_mm':actual,
                               'beads':len(p.support.beads)-trial.b,'spindle_hint_preserved':path.annular_axis is not None,
                               'proof_completed_edges':t._complete_wall_progress.completed_edges,
                               'proof_extensions':t._complete_wall_progress.extensions})
            return True
    except PlanningError as exc:
        if exc.code not in _RETRYABLE:raise
        p.audit.emit('stationary_local_wall_proof_declined','Private original-order wall proof declined',level='INFO',data={'code':exc.code})
        p.audit.checkpoint()
    return False
