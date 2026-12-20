"""Bounded, transactional source-edge re-arrival for obstructed microsteps.

Original planning logic, independent of any example geometry or machine axes.
The ordinary arrival, IK, swept-collision, support and deposition validators
are the only acceptance gates. A trial owns its new material and instructions.
"""
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
import time

import numpy as np

from .audit import PlanningError, _context
from .math3d import PATH_POSITION_EPSILON

_RETRYABLE = frozenset(('NO_ARRIVAL_ROUTE', 'BUILD_DIRECTION_UNREACHABLE',
    'NO_DEPOSITION_ROUTE', 'SEGMENT_TIME_LIMIT', 'SEGMENT_WORK_LIMIT',
    'UNSUPPORTED_MOTION', 'UNSUPPORTED_DEPOSITION', 'RECOVERY_TRIAL_LIMIT',
    'RECOVERY_SEAM_UNPROVED'))


class OverlayIndex:
    """Read the immutable prefix index; only the private suffix is inserted.

    Prefix IDs and the inclusive AABB intersection convention are unchanged.
    These trials contain few beads, so the suffix can be searched directly.
    """
    def __init__(self, base, count):
        self.base, self.count, self.tail = base, count, []

    def insert(self, index, bounds):
        if index != self.count+len(self.tail):
            raise ValueError('Nonchronological speculative material')
        self.tail.append(tuple(bounds))

    def intersection(self, bounds):
        yield from self.base.intersection(bounds)
        lo, hi = np.asarray(bounds)[:3], np.asarray(bounds)[3:]
        if self.tail:
            boxes = np.asarray(self.tail)
            for j in np.flatnonzero(np.all((boxes[:,:3]<=hi)&(boxes[:,3:]>=lo),axis=1)):
                yield self.count+int(j)

    def close(self):
        # Never close the live prefix index.
        pass


class TrialAudit:
    """Buffer chronological events until the *whole* candidate is accepted."""
    def __init__(self, owner):
        self.owner, self.records = owner, []

    def __getattr__(self, name):
        # Workers need pause, cancellation and profiling, not a second logger.
        if name in ('pause', 'cancel', 'performance', 'settings', 'run_id'):
            return getattr(self.owner, name)
        raise AttributeError(name)

    def checkpoint(self):
        self.owner.checkpoint()

    @property
    def _deadline(self):
        return getattr(self.owner,'_deadline',None)

    @_deadline.setter
    def _deadline(self,value):
        self.owner._deadline=value

    def _record(self, name, args, kwargs):
        if len(self.records)>=50000:
            raise PlanningError('RECOVERY_TRIAL_LIMIT','Speculative edge journal reached its bounded capacity')
        self.records.append((name, deepcopy(args), deepcopy(kwargs), deepcopy(_context.get())))

    def emit(self, *a, **k): self._record('emit', a, k)
    def set_state(self, *a, **k): self._record('set_state', a, k)
    def record_material(self, *a, **k): self._record('record_material', a, k)
    def record_segment_geometry(self, *a, **k): self._record('record_segment_geometry', a, k)
    def record_solver_evaluation(self, *a, **k): self._record('record_solver_evaluation', a, k)
    def record_solver_result(self, *a, **k): self._record('record_solver_result', a, k)

    def replay_seed_events(self, events):
        for i,(name,args,kwargs) in enumerate(events):
            if i%64==0:self.checkpoint()
            getattr(self,name)(*args,**kwargs)

    @contextmanager
    def scope(self, **context):
        token = _context.set({**_context.get(), **context})
        try:
            self.checkpoint()
            self.emit("evaluation", "Beginning "+str(context.get("evaluation", "evaluation")),
                      level="DEBUG", data={"status":"begin"})
            yield
        finally:
            _context.reset(token)

    def transaction(self): return nullcontext()
    def optional_search_deadline(self, seconds=2.): return self.owner.optional_search_deadline(seconds)
    def rotary_search_deadline(self): return self.owner.rotary_search_deadline()

    @contextmanager
    def deadline(self, seconds, **details):
        # Bound the *absolute* child deadline: time can elapse between
        # calculating a duration and the owner's second monotonic-clock read.
        # This also removes an intermittent parent-budget test failure.
        parent=getattr(self.owner,'_deadline',None)
        if parent is not None:seconds=min(seconds,max(0.,parent-time.monotonic()))
        with self.owner.deadline(seconds,**details):
            if parent is not None:self.owner._deadline=min(parent,self.owner._deadline)
            yield

    def publish(self):
        for name,args,kwargs,context in self.records:
            token = _context.set(context)
            try:getattr(self.owner,name)(*args,**kwargs)
            finally:_context.reset(token)

    def reject(self, exc):
        # Discarded instructions are diagnostics, NEVER replay commands or
        # material/state writes. Keep the actual rejected search event data.
        self.owner.emit('edge_recovery_trial_rejected','Discarded private source-edge trial',level='DEBUG',
                        data={'code':exc.code,'reason':str(exc),'details':exc.details,
                              'buffered_records':len(self.records)})
        if getattr(self.owner.settings,'record_state',False):
            for first in range(0,len(self.records),128):
                self.owner.emit('edge_recovery_trial_events','Uncommitted trial diagnostics',level='DEBUG',
                                data={'records':self.records[first:first+128]})


# Runtime fields modified by ordinary arrival and source-edge deposition.
_RUNTIME=('q','current_point','_retracted','_contour_fallback','_field_adjustment',
          '_fallback_anchor','_fallback_tangent','_last_source_tangent','_target_start_normal',
          '_source_heading_required','_layer_thickness','_source_calculation','_height_profile',
          'fallback_count','_fallback_reported','_quality_reported','_arrival_quick_route')


class EdgeTrial:
    """One isolated append-only suffix; never mutate the accepted prefix.

    Frozen path support continues to reference the owner's pre-path material.
    Collision queries see all hypothetical new beads, but they cannot become
    earlier substrate. Index blocks are immutable; mutable containers fork.
    """
    def __init__(self,p):
        self.owner=p
        self.n=len(p.plan.instructions); self.s=len(p.world.centers); self.b=len(p.support.beads)
        self.path_n=len(p._path_beads)
        t=self.planner=copy(p)
        t.audit=TrialAudit(p.audit)
        t.plan=copy(p.plan);t.plan.instructions=list(p.plan.instructions);t.plan.stats=deepcopy(p.plan.stats)
        for name in _RUNTIME:
            if hasattr(p,name):setattr(t,name,deepcopy(getattr(p,name)))
        t._path_beads=list(p._path_beads)
        self.parallel={}
        for name in ('_parallel_contours','_parallel_bead_records'):
            if hasattr(p,name):
                self.parallel[name]=len(getattr(p,name));setattr(t,name,list(getattr(p,name)))
        w=t.world=copy(p.world)
        w.centers=list(p.world.centers);w.radii=list(p.world.radii)
        w._index_blocks=dict(p.world._index_blocks);w._block_extrema=dict(p.world._block_extrema)
        w.material_bounds=None if p.world.material_bounds is None else p.world.material_bounds.copy()
        w._sweep_clear=OrderedDict();w._sweep_occupancy=(w.centers,w.radii);w.audit=t.audit
        m=t.support=copy(p.support);m.beads=list(p.support.beads)
        m.index=OverlayIndex(p.support.index,self.b)
        m.planar_layers={key:{**layer,'centerlines':list(layer['centerlines']),'radii':list(layer['radii'])}
                         for key,layer in p.support.planar_layers.items()}
        m._geometry_cache={'owner':id(m.beads),'count':0,'arrays':None}
        if hasattr(p.support,'geometry_arrays'):m._geometry_prefix=(p.support,self.b)
        if p.world.material_geometry is p.support:w.material_geometry=m
        # Never route the trial through an instance-level recovery wrapper.
        t._in_edge_recovery=True

    def commit(self):
        p,t=self.owner,self.planner
        if (len(p.plan.instructions),len(p.world.centers),len(p.support.beads))!=(self.n,self.s,self.b):
            raise RuntimeError('Live material changed during source-edge trial')
        p.audit.checkpoint()
        with p.audit.transaction():
            # Preserve the live list/index identities: frozen support views
            # refer to this same prefix, with their original numeric limits.
            for j,box in enumerate(t.support.index.tail,self.b):p.support.index.insert(j,box)
            p.support.beads.extend(t.support.beads[self.b:]);p.support.planar_layers=t.support.planar_layers
            p.world.centers.extend(t.world.centers[self.s:]);p.world.radii.extend(t.world.radii[self.s:])
            for name in ('_index_blocks','_block_extrema','_indexed','index_build_points','_deposit_index',
                         'material_bounds','maximum_bead_radius','material_geometry_sphere_count'):
                setattr(p.world,name,getattr(t.world,name))
            p.world._sweep_clear.clear()
            p.plan.instructions.extend(t.plan.instructions[self.n:]);p.plan.stats=t.plan.stats
            p._path_beads.extend(t._path_beads[self.path_n:])
            for name,n in self.parallel.items():getattr(p,name).extend(getattr(t,name)[n:])
            for name in _RUNTIME:
                if hasattr(t,name):setattr(p,name,getattr(t,name))
            t.audit.publish()


def seam_overlap(previous, following):
    """Sufficient positive-volume overlap of actual oriented capsule prisms.

    Each endpoint's mid-height inscribed ball lies entirely inside the
    modeled bead. Their strict intersection proves a connected seam, rather
    than assuming a tolerance-sized nozzle relocation preserves deposition.
    """
    c0,a0,h0=previous;c1,a1,h1=following
    end=c0+a0[:,0]*h0[0];start=c1-a1[:,0]*h1[0]
    r0, r1 = min(h0[1:]), min(h1[1:])
    if np.linalg.norm(end-start)+1e-9 < r0+r1:
        return True
    # Tall, narrow prisms can share their top-edge volume even when the
    # mid-height balls lie far apart. At depth r from each deposition
    # surface a radius-r ball fits inside both axial limits and the round
    # endpoint disk whenever r <= min(half_height, half_width).
    r = min(r0, r1)
    if not r > 0:
        return False
    end_cap = end + (h0[2]-r)*a0[:,2]
    start_cap = start + (h1[2]-r)*a1[:,2]
    return bool(np.linalg.norm(end_cap-start_cap)+1e-9 < 2*r)


def _held_endpoint_clear(p, start, target, tangent, rotary):
    """A cheap checked held-posture proposal, not a feasibility decision."""
    actual=p._actual_point();offset=actual-start
    kin=p.kinematics;pose=kin.forward(p.q)
    held=pose.frames[kin.machine.bed][:3,:3].T@pose.up
    candidate=kin.generic_ik.affine_continuation(target+offset,held,tangent,p.q,p.settings,
                                                rotary=rotary and not p.settings.allow_planar_fallback)
    return (candidate is not None and candidate.position_error<=1e-7
            and p.world.check_pose(candidate.pose,target).clear)


def _eligible(p,start,*,field_only=True):
    if ((field_only and (not getattr(p,'_field_active',False) or getattr(p,'_curve',None) is not None))
            or getattr(p,'_verify_prefix',None) is not None
            or not getattr(p,'_path_beads',None) or not p.support.beads
            or not p.plan.instructions or p.plan.instructions[-1].kind!='extrude'
            or p._retracted or not p.world.has_material_geometry()
            or p.world.material_geometry is not p.support):
        return False
    if not np.allclose(p.current_point,start,atol=1e-8,rtol=0):return False
    actual=p._actual_point();c,a,h=p.support.beads[-1]
    # Re-arrival is an intervention at a deposition seam, not an arrival at
    # some unrelated bead or an instruction with no deposited endpoint.
    return (np.linalg.norm(actual-start)<=p.settings.position_tolerance+1e-9
            and np.linalg.norm(c+a[:,0]*h[0]+a[:,2]*h[2]-actual)<=1e-7)


def needs_rearrival(p,start,first,normal,tangent,rotary,*,final=None):
    """Check the first and last held targets of a risky prepared interval.

    A large bounded offset can make exact-target interpolation impossible.
    A previously adjusted orientation can also run into earlier material
    later in a height profile, even with zero initial positional error.
    """
    if not _eligible(p,start):return False
    length=float(np.linalg.norm(first-start))
    if length<=PATH_POSITION_EPSILON:return False
    actual=p._actual_point();offset=actual-start
    from .position_budget import scaled_position_tolerance
    if (getattr(p.settings,'segment_position_tolerance_factor',0.) and
            np.linalg.norm(offset)>scaled_position_tolerance(p.settings,length)+1e-10):
        return True
    impossible=(np.linalg.norm(first-actual)>1.05*length+1e-10)
    adjusted=getattr(p,'_field_adjustment',None) is not None
    if not (impossible or adjusted):return False
    if not _held_endpoint_clear(p,start,first,tangent,rotary):return True
    return bool(final is not None and np.linalg.norm(final-first)>PATH_POSITION_EPSILON
                and not _held_endpoint_clear(p,start,final,tangent,rotary))


def _quick_ideal_seam(p,point,normal,tangent,rotary):
    from .quality import ideal_geometry
    from .routing import ArrivalSearch
    from .math3d import unit
    kin=p.kinematics
    if getattr(kin,'wrist_sequence',None) or getattr(kin,'analytic_cartesian',False):return False
    n=unit(normal);heading=np.asarray(tangent)-n*np.dot(n,tangent)
    if np.linalg.norm(heading)<1e-10:return False
    heading=unit(heading)
    search=ArrivalSearch(p,point,normal)
    for constrained in ((True,False) if rotary and p.settings.allow_planar_fallback else (rotary,)):
        candidate=kin.generic_ik.rotary_orientation_continuation(point,n,heading,p.q,p.settings,rotary=constrained,upright=True)
        if candidate is None or not ideal_geometry(candidate):continue
        if not p.world.check_pose(candidate.pose,p.world.travel_contact(candidate.pose,np.array([p.current_point,point]))).clear:continue
        mode='rotary' if constrained else 'planar_fallback' if rotary else 'conventional'
        route=search.quick(candidate,mode)
        if route is not None:
            p._commit_arrival(candidate,route,normal)
            p._target_start_normal=np.asarray(normal).copy()
            return True
    return False


def recovery_policies(p):
    """Proposal order only; never change parent/material collision geometry."""
    parent=getattr(getattr(p,'_active_chunk',None),'substrate',None)
    policies=[('blocked_pieces',True)]
    if parent is not None:policies.append(('blocked_pieces_guided',False))
    policies.extend((('ordinary',False),('all_pieces',True)))
    return policies


def direct_profile_probe_seconds(settings, count):
    """Budget a complete direct profile, not one scalar-height interval.

    Preserve the old small allowance for a single piece; scale by actual
    interval count, capped at the configured single-segment limit. The
    caller's TrialAudit also bounds this by any enclosing deadline.
    """
    segment=float(settings.segment_time_limit)
    return min(segment, min(3.,segment*.2)*max(1,int(count)))


def try_height_profile(p,start,end,start_normal,end_normal,tangent,rotary,extrusion,
                       heights,volume_scales,nominal_thickness,count,execute):
    first=start+(end-start)/count
    if not needs_rearrival(p,start,first,start_normal,tangent,rotary,final=end):return False
    p.audit.emit('edge_recovery_begin','Testing a complete source edge after checked re-arrival',
                 data={'start':start,'end':end,'pieces':count})
    # Parent-surface headings are a useful arrival heuristic, but can be
    # misleading at a seam embedded in the already deposited child. Try
    # the general heading family first, then retain the parent-guided and
    # ordinary policies as bounded alternatives. This is candidate order,
    # not an exemption of the real parent substrate or occupied material.
    # All scalar height pieces and subdivided descendants must finish.
    failure=None
    causes=[]
    # A blocked held-normal endpoint is not a proof that the ordinary
    # deposition search is blocked. Try the complete edge without a forced
    # non-extruding re-arrival, in a private, strictly bounded trial. An
    # actual source-position mismatch still requires seam reacquisition.
    from .position_budget import scaled_position_tolerance
    length=float(np.linalg.norm(first-start))
    can_continue=np.linalg.norm(p._actual_point()-start)<=scaled_position_tolerance(p.settings,length)+1e-10
    policies=recovery_policies(p)
    if can_continue:policies=[('direct_probe',False),*policies]
    for policy,unguided in policies:
        trial=EdgeTrial(p);t=trial.planner
        t._recovery_unguided_arrival=unguided
        seams=[]
        def before_piece(start_point,end_point,n0,n1,tangent,rotary):
            if policy in ('ordinary','direct_probe'):return
            if policy.startswith('blocked_pieces') and not needs_rearrival(t,start_point,end_point,n0,tangent,rotary):return
            if not _eligible(t,start_point):return
            old=len(t.support.beads)-1
            from .position_budget import position_budget
            with position_budget(t,float(np.linalg.norm(end_point-start_point))) as local_cap:
                # First try the topology-derived local upright family; only
                # accept the geometric lower bound and a fully checked route.
                # If unavailable, retain the ordinary unrestricted arrival.
                if not _quick_ideal_seam(t,start_point,n0,tangent,rotary):
                    t.travel_to(start_point,n0,tangent,rotary,local_retry=False)
            if np.linalg.norm(t._actual_point()-start_point)>local_cap+1e-9:
                raise PlanningError('RECOVERY_SEAM_UNPROVED','Re-arrival left source-position tolerance')
            t.current_point=np.asarray(start_point).copy()
            seams.append((old,old+1))
        try:
            with t.audit.deadline(direct_profile_probe_seconds(p.settings,count) if policy=='direct_probe' else p.settings.segment_time_limit,point=end,operation='whole_source_edge_recovery'):
                execute(t,start,end,start_normal,end_normal,tangent,rotary,extrusion,
                        heights,volume_scales,nominal_thickness,_before_piece=before_piece)
                if len(t.support.beads)<=trial.b or not np.allclose(t.current_point,end,atol=1e-8,rtol=0):
                    raise PlanningError('RECOVERY_SEAM_UNPROVED','Incomplete speculative deposition')
                for old,new in seams:
                    if new>=len(t.support.beads) or not seam_overlap(t.support.beads[old],t.support.beads[new]):
                        raise PlanningError('RECOVERY_SEAM_UNPROVED','Actual old and new beads lack a certified overlapping seam')
                t.audit.checkpoint()
        except PlanningError as exc:
            if exc.code not in _RETRYABLE:raise
            t.audit.reject(exc);failure=exc;causes.append(exc.as_reason());continue
        trial.commit()
        p.plan.stats['whole_edge_recoveries']=p.plan.stats.get('whole_edge_recoveries',0)+1
        p.audit.emit('edge_recovery_committed','Published a fully checked source edge',
                     data={'policy':policy,'rearrivals':len(seams),'pieces':count,
                           'instructions':len(p.plan.instructions)-trial.n,'beads':len(p.support.beads)-trial.b})
        return True
    # Exhausted candidates: leave the accepted prefix exactly intact.
    if failure is not None:
        failure.details['causes'] = causes
        raise failure
    return False


def try_scaled_segment(p,point,normal,tangent,rotary,extrusion,depth):
    """Reacquire a shared source vertex when a shorter move has a tighter cap.

    This is a generic seam transaction, not permission to move the previous
    deposited bead. The new bead must overlap it; no trial suffix is published
    unless the ordinary move validators accept the full command.
    """
    from .position_budget import position_budget, scaled_position_tolerance
    from .circle_path import circle_length
    if (not getattr(p.settings,'segment_position_tolerance_factor',0.)
            or getattr(p,'_in_edge_recovery',False) or not p._path_beads):
        return False
    start=np.asarray(p.current_point).copy()
    length=(circle_length(start,point,p._curve) if p._curve is not None
            else float(np.linalg.norm(np.asarray(point)-start)))
    if length<=PATH_POSITION_EPSILON:return False
    cap=scaled_position_tolerance(p.settings,length)
    if np.linalg.norm(p._actual_point()-start)<=cap+1e-10:return False
    if not _eligible(p,start,field_only=False):return False
    n0=p._target_start_normal if p._target_start_normal is not None else normal
    tangent0=tangent
    if p._curve is not None:
        from .math3d import unit
        tangent0=unit(np.cross(p._curve['normal'],start-p._curve['center']))*p._curve['direction']
    failure=None
    causes=[]
    for unguided in ([True,False] if getattr(getattr(p,'_active_chunk',None),'substrate',None) is not None else [True]):
        trial=EdgeTrial(p);t=trial.planner;t._recovery_unguided_arrival=unguided
        try:
            with t.audit.deadline(p.settings.segment_time_limit,point=point,operation='scaled_seam_recovery'):
                with position_budget(t,length):
                    t.travel_to(start,n0,tangent0,rotary,local_retry=False)
                if np.linalg.norm(t._actual_point()-start)>cap+1e-10:
                    raise PlanningError('RECOVERY_SEAM_UNPROVED','Re-arrival exceeds length-relative start tolerance')
                t.current_point=start.copy()
                t.print_segment(point,normal,tangent,rotary,extrusion,depth)
                if (len(t.support.beads)<=trial.b or not np.allclose(t.current_point,point,atol=1e-8,rtol=0)
                        or not seam_overlap(t.support.beads[trial.b-1],t.support.beads[trial.b])):
                    raise PlanningError('RECOVERY_SEAM_UNPROVED','No certified continuous material seam for shorter move')
                t.audit.checkpoint()
        except PlanningError as exc:
            if exc.code not in _RETRYABLE:raise
            t.audit.reject(exc);failure=exc;causes.append(exc.as_reason());continue
        trial.commit()
        p.plan.stats['scaled_seam_recoveries']=p.plan.stats.get('scaled_seam_recoveries',0)+1
        p.audit.emit('scaled_seam_recovery','Reacquired a shared vertex for a shorter deposition move',data={'point':start,'position_tolerance_mm':cap})
        return True
    if failure is not None:
        failure.details['causes'] = causes
        raise failure
    return False


def try_upright_segment(p,point,normal,tangent,rotary,extrusion,depth):
    """Retry a tilted accepted relative posture by moving the bed instead.

    The current bead's relative tool frame may be valid even when nominal
    field-normal alignment is obstructed. Change world posture at a checked
    seam, then validate the complete next extrusion in a private transaction.
    No failure of this optional quality probe prohibits ordinary fallback.
    """
    if (depth or getattr(p,'_in_edge_recovery',False) or not getattr(p,'_field_active',False)
            or getattr(p,'_curve',None) is not None or not getattr(p,'_path_beads',None)
            or getattr(p,'_verify_prefix',None) is not None):return False
    from .math3d import angle
    from .position_budget import scaled_position_tolerance,position_budget
    from .upright_reframe import upright_equivalents
    from .routing import ArrivalSearch
    kin=p.kinematics;start=np.asarray(p.current_point).copy()
    pose=kin.forward(p.q)
    old_angle=angle(pose.up,[0.,0.,1.])
    if old_angle<=1e-5:return False
    length=float(np.linalg.norm(np.asarray(point)-start))
    if length<=PATH_POSITION_EPSILON or not _eligible(p,start):return False
    cap=scaled_position_tolerance(p.settings,length)
    if np.linalg.norm(p._actual_point()-start)>cap+1e-10:return False
    # At most one probe per bead width of displacement within a source path.
    # Failed probes neither prohibit the posture nor consume every micro-edge.
    context=getattr(p,'_context',{})
    key=(context.get('chunk'),context.get('layer'),getattr(p,'_path_index',None))
    anchor=getattr(p,'_upright_probe_anchor',None)
    if anchor is not None and anchor[0]==key and np.linalg.norm(start-anchor[1])<p.settings.line_width:return False
    p._upright_probe_anchor=(key,start.copy())
    n0=p._target_start_normal if p._target_start_normal is not None else normal
    try:
        with p.audit.optional_search_deadline(min(5.,p.settings.segment_time_limit*.2)):
            # If heading is optional, an adjusted but collision-equivalent
            # posture may be re-expressed without claiming rotary intent.
            strict=rotary and not p.settings.allow_planar_fallback
            for c in upright_equivalents(kin,start,pose,n0,tangent,p.q,p.settings,p.audit,rotary=strict):
                if not p.world.check_pose(c.pose,p.world.travel_contact(c.pose,np.array([start,start]))).clear:continue
                trial=EdgeTrial(p);t=trial.planner
                search=ArrivalSearch(t,start,n0)
                try:
                    with position_budget(t,length):
                        route=search.quick(c,'quality_fallback')
                        if route is None:route=t._travel_routes(c.pose.q,start,n0)
                        if route is None:continue
                        t._commit_arrival(c,route,n0)
                    if np.linalg.norm(t._actual_point()-start)>cap+1e-10:continue
                    t.current_point=start.copy()
                    t._target_start_normal=np.asarray(n0).copy()
                    t._contour_fallback=False
                    t.print_segment(point,normal,tangent,rotary,extrusion,depth)
                    if (len(t.support.beads)<=trial.b or not np.allclose(t.current_point,point,atol=1e-8,rtol=0)
                            or not seam_overlap(t.support.beads[trial.b-1],t.support.beads[trial.b])):continue
                    # Never commit a quality probe that immediately tilts the
                    # tool back during any of the newly accepted depositions.
                    q=np.asarray(p.q)
                    for instruction in t.plan.instructions[trial.n:]:
                        dest=np.asarray(instruction.joints)
                        if instruction.kind=='extrude' and any(angle(kin.forward(q+u*(dest-q)).up,[0.,0.,1.])>1e-5 for u in (0.,.25,.5,.75,1.)):
                            break
                        q=dest
                    else:
                        trial.commit()
                        p.plan.stats['upright_seam_recoveries']=p.plan.stats.get('upright_seam_recoveries',0)+1
                        p.audit.emit('upright_seam_recovered','Re-expressed the accepted relative tool frame using the bed and validated the next bead',data={'previous_angle_degrees':old_angle,'point':start,'joints':p.q})
                        return True
                except PlanningError as exc:
                    if exc.code not in _RETRYABLE:raise
                    t.audit.reject(exc)
    except PlanningError as exc:
        if exc.code!='SEGMENT_TIME_LIMIT':raise
        p.audit.checkpoint()
    return False


def prospective_bead_rejection(p,q,point,trace,normals,height,width,affine):
    """Check the exact post-command material union without mutating the owner.

    The ordinary sweep still checks the complete incoming motion. This gate
    evaluates the identical executed bead geometry (including volume-derived
    width and adjusted height) at the endpoint, with the ordinary contact and
    collision predicates. No future bead is admitted as support.
    """
    trial=EdgeTrial(p);t=trial.planner
    t.world.record_deposits=False
    t._deposit_trace(trace,normals,height,width,affine)
    if not t.world.check_pose(t.kinematics.forward(q),point).clear:
        return 'POST_DEPOSITION_COLLISION'
    # Use the same exact private geometry to reject a trapping candidate
    # while alternative postures for this source edge remain available.
    from .future_access import preserves_future_access, preserves_local_access
    if not preserves_local_access(p,trial):
        return 'LOCAL_FUTURE_ACCESS_BLOCKED'
    if not preserves_future_access(p,trial):
        return 'FUTURE_ACCESS_BLOCKED'
    return None


def prospective_bead_exit_clear(p,q,point,trace,normals,height,width,affine):
    """Compatibility predicate for the full prospective material gate."""
    return prospective_bead_rejection(p,q,point,trace,normals,height,width,affine) is None


def try_arc_subdivision(p, split, point, normal, tangent, rotary, extrusion, budget):
    """Try both arc halves on private material before expanding clearance search."""
    from .future_access import preserves_future_access, preserves_local_access

    if (p._curve is None or p._field_active or p._verify_prefix is not None
            or p.world.assumed_solids or p.world.material_geometry is not p.support
            or not p.world.has_material_geometry() or p._retracted
            or not np.isfinite(extrusion) or extrusion <= 0):
        return False
    allowance = min(32, budget['remaining'] // 2)
    if allowance < 2:
        return False
    work = dict(remaining=allowance, arc_proof=True, aligned=True, preferred_tried=True)
    midpoint, middle_normal, middle_tangent, _ = split
    trial = EdgeTrial(p)
    t = trial.planner
    try:
        with p.audit.optional_search_deadline(min(3., p.settings.segment_time_limit * .15)):
            for target, up, heading in ((midpoint, middle_normal, middle_tangent),
                                        (point, normal, tangent)):
                start = len(t.plan.instructions)
                beads = len(t.support.beads)
                t._print_segment(target, up, heading, rotary, extrusion / 2, 1, work)
                amount = sum(c.extrusion for c in t.plan.instructions[start:] if c.kind == 'extrude')
                if (not np.isfinite(amount) or amount <= 0 or len(t.support.beads) <= beads
                        or abs(amount - extrusion / 2) > .05 * extrusion / 2 + 1e-12
                        or not np.allclose(t.current_point, target, atol=1e-8, rtol=0)):
                    raise PlanningError('NO_DEPOSITION_ROUTE', 'Private arc missed material or endpoint',
                                        target=target, expected=extrusion / 2, actual=amount)
            if not preserves_future_access(p, trial) or not preserves_local_access(p, trial):
                raise PlanningError('NO_DEPOSITION_ROUTE', 'Private arc obstructed a later target')
            t.audit.checkpoint()
    except PlanningError as exc:
        if exc.code not in _RETRYABLE:
            raise
        p.audit.checkpoint()
        t.audit.reject(exc)
        return False
    finally:
        budget['remaining'] -= allowance - max(0, work['remaining'])
    t.audit.emit('arc_subdivision_verified', 'Validated both halves of the source arc',
                 data={'commands': len(t.plan.instructions) - trial.n,
                       'work': allowance - work['remaining']})
    trial.commit()
    return True


def _profile_access_guides(p, start, point, start_normal, normal, extrusion):
    """Rank bounded orientation probes using an ideal straight, held bead.

    These approximate prisms are proposal filters only. The actual swept
    trace and deposited material still need their own independent proof.
    """
    from .future_access import _contains_ball
    from .math3d import angle
    from .quality import deposition_height

    chord = point - start
    length = np.linalg.norm(chord)
    if length <= PATH_POSITION_EPSILON:
        return
    axis = chord / length
    side = np.cross(axis, start_normal)
    if np.linalg.norm(side) < 1e-8:
        return
    side /= np.linalg.norm(side)
    base = np.cross(side, axis)
    initial_pitch = np.arcsin(np.clip(start_normal @ axis, -1., 1.))
    area = extrusion * np.pi * (p.machine.filament_diameter / 2)**2 / length
    proposals = []
    for roll in range(-90, 91, 3):
        p.audit.checkpoint()
        theta = np.deg2rad(roll)
        up = base*np.cos(theta) + side*np.sin(theta)
        axes = np.column_stack((axis, np.cross(up, axis), up))
        for pitch in (0, -10, 10, -20, 20, -30, 30, -45, 45, -60, 60):
            beta = initial_pitch + np.deg2rad(pitch)
            if abs(beta) >= np.pi/2:
                continue
            guide = up*np.cos(beta) + axis*np.sin(beta)
            error = max(angle(guide, start_normal), angle(guide, normal))
            height = p._layer_thickness
            if error > p.settings.orientation_tolerance:
                height = deposition_height(height, error)
            bead = ((start+point-height*up)/2, axes,
                    np.array([length, area/height, height])/2)
            if not any(_contains_ball(bead, x, r) for _, x, r in p._future_access_targets):
                proposals.append((error, roll, pitch, guide))
    # Nearer source orientations get the first search slots. Rank actual
    # machine candidates from each group by the ordinary golden objectives.
    proposals.sort(key=lambda item: item[0])
    for i in range(0, min(45, len(proposals)), 3):
        yield [(roll, pitch, guide) for _, roll, pitch, guide in proposals[i:i+3]]


def _transverse_guides(parallel, transverse, side):
    for degrees in (3., 6., 12.):
        theta = np.deg2rad(degrees)
        group = []
        for sign in (-1, 1):
            guide = parallel + np.cos(theta)*transverse + sign*np.sin(theta)*side
            group.append((sign*degrees, 0., guide/np.linalg.norm(guide)))
        yield group


def try_access_reframe(p, point, normal, tangent, rotary, extrusion, start_normal,
                       quality_limit, budget):
    """Try a private stroke from a checked nonextruding reorientation.

    Rotate the arrival guide about the source chord, leaving both source
    normals and all TCP targets intact. A different endpoint alone can leave
    the first deposited samples obstructing the following contour. Reorient
    at the previous TCP before testing the entire stroke on private material.
    """
    from .math3d import angle
    from .kinematics import Candidate
    from .quality import candidate_quality
    from .future_access import preserves_future_access, preserves_local_access

    profiled = (getattr(p, '_height_profile', None) is not None
                and not getattr(p, '_defer_local_access_in_complete_trial', False))
    if (not (profiled or isinstance(p.audit, TrialAudit)) or not p.support.beads
            or not getattr(p, '_future_access_targets', ())
            or p._verify_prefix is not None or p.world.material_geometry is not p.support
            or p.world.assumed_solids or not p.world.has_material_geometry()):
        return False
    start = p.current_point.copy()
    chord = point - start
    length = np.linalg.norm(chord)
    if length <= PATH_POSITION_EPSILON:
        return False
    axis = chord / length
    parallel = axis * np.dot(axis, start_normal)
    transverse = start_normal - parallel
    side = np.cross(axis, start_normal)
    if np.linalg.norm(side) < 1e-8:
        return False

    # Take only a bounded share of the enclosing source-edge deadline.
    try:
        with p.audit.optional_search_deadline(min(6., .2*p.settings.segment_time_limit)):
            groups = (_profile_access_guides(p, start, point, start_normal, normal, extrusion)
                      if profiled else _transverse_guides(parallel, transverse, side))
            for guides in groups:
                options = []
                for roll, pitch, guide in guides:
                    for c in p._candidates(point, guide, tangent, rotary, expand=False):
                        bed = c.pose.frames[p.machine.bed][:3,:3]
                        error = angle(c.pose.up, bed @ normal)
                        if error <= quality_limit and p.world.check_pose(c.pose, point).clear:
                            options.append((Candidate(c.pose, c.score, c.position_error, error,
                                c.tangent_error, c.rotary, True, error > p.settings.orientation_tolerance,
                                c.endpoint_key), roll, pitch))
                for c, roll, pitch in sorted(options, key=lambda row: candidate_quality(row[0]))[:4]:
                    if budget['remaining'] <= 1:
                        return False
                    budget['remaining'] -= 1
                    trial = EdgeTrial(p)
                    t = trial.planner
                    try:
                        with t.audit.deadline(2., operation='access_reframe'):
                            if not t._align_clearance_pose(c, start, start_normal, quality_limit, point, normal):
                                continue
                            work = dict(remaining=1, fixed_contour_only=True, forced_options=[c],
                                        forced_mode='rotary' if rotary else 'quality_fallback')
                            t._print_segment(point, normal, tangent, rotary, extrusion, 0, work)
                            if (len(t.support.beads) <= trial.b
                                    or not seam_overlap(t.support.beads[trial.b-1], t.support.beads[trial.b])
                                    or not preserves_local_access(p, trial)
                                    or not preserves_future_access(p, trial)):
                                continue
                            t.audit.checkpoint()
                    except PlanningError as exc:
                        if exc.code not in _RETRYABLE:
                            raise
                        p.audit.emit('access_reframe_declined', 'Private access reorientation declined',
                                     data={'degrees': abs(roll), 'roll': roll, 'pitch': pitch, 'reason': exc.as_reason()})
                        p.audit.checkpoint()
                        continue
                    p.audit.checkpoint()
                    break
                else:
                    continue
                break
            else:
                return False
    except PlanningError as exc:
        if exc.code != 'SEGMENT_TIME_LIMIT':
            raise
        p.audit.checkpoint()
        return False
    # Publish outside the retry handler. A commit failure must propagate.
    trial.commit()
    p.audit.emit('access_reframe_committed', 'Reoriented at the prior TCP and verified the stroke',
                 data={'degrees': abs(roll), 'roll': roll, 'pitch': pitch, 'normal_error': c.orientation_error, 'point': point})
    return True
