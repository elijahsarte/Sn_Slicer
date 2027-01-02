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
from .math3d import PATH_POSITION_EPSILON, unit
from .performance import timed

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


def _fast_record_copy(value, depth=0):
    if depth > 12:
        return deepcopy(value)
    kind = type(value)
    if kind in (type(None), bool, int, float, str, bytes):
        return value
    if isinstance(value, np.generic):
        return value
    if kind is dict:
        return {k: _fast_record_copy(v, depth+1) for k, v in value.items()}
    if kind is list:
        return [_fast_record_copy(v, depth+1) for v in value]
    if kind is tuple:
        return tuple(_fast_record_copy(v, depth+1) for v in value)
    if kind is np.ndarray:
        return value.copy()
    return deepcopy(value)


class TrialAudit:
    """Buffer chronological events until the *whole* candidate is accepted."""
    def __init__(self, owner):
        self.owner, self.records = owner, []
        self.records_limit = 50000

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
        if len(self.records)>=self.records_limit:
            raise PlanningError('RECOVERY_TRIAL_LIMIT','Speculative edge journal reached its bounded capacity',
                                records_limit=self.records_limit)
        self.records.append((name, _fast_record_copy(args), _fast_record_copy(kwargs),
                             _fast_record_copy(_context.get())))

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
    def split_deadline(self, fraction=.5, *, reserve=0.): return self.owner.split_deadline(fraction, reserve=reserve)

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
    if can_continue and p.kinematics.wrist_sequence:
        policies=[('whole_posture',False),*policies]
    elif can_continue:policies=[('direct_probe',False),*policies]
    for policy,unguided in policies:
        trial=EdgeTrial(p);t=trial.planner
        t._recovery_unguided_arrival=unguided
        t._whole_posture_q=None;t._height_piece_endpoint=None
        seams=[]
        piece_index=[0]
        def before_piece(start_point,end_point,n0,n1,tangent,rotary):
            index=piece_index[0];piece_index[0]+=1
            if policy=='whole_posture':
                t._height_piece_endpoint=None
                posture=getattr(t,'_whole_posture_q',None)
                if posture is None:
                    if index==0:t._whole_posture_q=t.q.copy()
                    posture=t._whole_posture_q
                if posture is None or not t.kinematics.wrist_sequence:return
                from .kinematics import Candidate
                from .math3d import angle,unit,transform_points
                from .quality import pose_quality
                pose0=t.kinematics.forward(posture)
                bed=pose0.frames[t.machine.bed]
                head=pose0.frames[t.machine.tool][:3,:3]
                n1=unit(n1);unit_tangent=unit(tangent)
                length=float(np.linalg.norm(end_point-start_point))
                if getattr(t.settings,'segment_position_tolerance_factor',0.):
                    from .position_budget import scaled_position_tolerance
                    cap=min(scaled_position_tolerance(t.settings,length),length*.04)
                else:
                    cap=min(t.settings.position_tolerance*.95,length*.25)
                offsets=[(0.,None)]
                offsets.extend((fraction*cap,direction) for fraction in (.05,.1,.15,.2,.25,.3,.4,.5,.65,.8,1.)
                               for direction in (-unit_tangent,n1))
                for offset,direction in offsets:
                    target=end_point if direction is None else end_point+offset*direction
                    if np.linalg.norm(target-start_point)>1.05*length+1e-9:continue
                    q=posture.copy()
                    q[:3]=transform_points(bed,target)-head@np.asarray(t.machine.tcp)
                    if np.any(q<t.kinematics.minimum) or np.any(q>t.kinematics.maximum):continue
                    pose=t.kinematics.forward(q)
                    if not t._endpoint_clear(pose,end_point).clear:continue
                    nominal=transform_points(pose.frames[t.machine.bed],target)
                    error=angle(pose.up,pose.frames[t.machine.bed][:3,:3]@n1)
                    distance=float(np.linalg.norm(target-end_point))
                    t._height_piece_endpoint=Candidate(pose,pose_quality(t.kinematics,pose,nominal,t.q),
                                                       distance,error,0.,False,True,
                                                       error>t.settings.orientation_tolerance)
                    break
                return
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
                if policy=='whole_posture' and t.kinematics.wrist_sequence:
                    from scipy.spatial.transform import Rotation
                    from .math3d import unit,transform_points
                    from .wrist import euler_states
                    fractions=[(i+1)/count for i in range(count)]
                    targets=[start+fr*(end-start) for fr in fractions]
                    normals=[unit((1-fr)*start_normal+fr*end_normal) for fr in fractions]
                    def evaluate(qbase,rotation,bed):
                        # Translate the fixed tool orientation to every exact
                        # scalar-height piece endpoint.  Each returned joint
                        # state passed limits and its endpoint clearance proof.
                        states=[];cleared=0
                        for target in targets:
                            q=qbase.copy();q[:3]=transform_points(bed,target)-rotation@np.asarray(t.machine.tcp)
                            if np.any(q<t.kinematics.minimum) or np.any(q>t.kinematics.maximum):continue
                            pose=t.kinematics.forward(q)
                            if t._endpoint_clear(pose,target).clear:
                                states.append(q);cleared+=1
                        return cleared,states
                    # Precompute one checked wrist posture that stays clear for
                    # every exact scalar height piece endpoint.  A bounded roll
                    # around the tool axis can clear a marginal arm/body graze
                    # without changing the source normal error or TCP position.
                    # Each piece still runs its own independent endpoint, trace,
                    # support and flow validation; only the search repeats
                    # nothing.
                    roll_limit=min(2.,max(.05,float(t.settings.orientation_tolerance)))
                    roll_degrees=[sign*roll_limit*fraction for fraction in (.05,.1,.25,.5,1.)
                                  for sign in (1.,-1.)]
                    postures=[]
                    for options,_mode in t._deposition_candidate_groups(targets[0],normals[0],tangent,rotary):
                        t.audit.checkpoint()
                        for cand in options:
                            pose0=cand.pose;bed=pose0.frames[t.machine.bed]
                            head=pose0.frames[t.machine.tool][:3,:3]
                            postures.append((pose0.q.copy(),head.copy(),bed.copy()))
                            cleared,states=evaluate(pose0.q,head,bed)
                            if cleared>=count-1 and cleared<count:
                                axis=head[:,2]
                                for degrees in roll_degrees:
                                    t.audit.checkpoint()
                                    rotated=Rotation.from_rotvec(axis*np.deg2rad(degrees)).as_matrix()@head
                                    wrist=list(euler_states(rotated,t.kinematics.wrist_sequence,
                                                            t.kinematics.minimum[6:9],t.kinematics.maximum[6:9],
                                                            pose0.q[6:9]))
                                    if not wrist:continue
                                    orientation=pose0.q.copy()
                                    orientation[6:9]=min(wrist,key=lambda v:float(np.abs(v-pose0.q[6:9]).sum()))
                                    cleared,states=evaluate(orientation,rotated,bed)
                                    if cleared==count:break
                            if cleared==count:
                                t._whole_posture_q=states[0].copy();break
                        if t._whole_posture_q is not None:break
                    if t._whole_posture_q is None and postures:
                        # The ordinary candidate set can have every posture
                        # blocked at an exact endpoint while a small tilt of
                        # the tool axis (with a changed roll) clears both.
                        # Search a bounded local orientation neighborhood around
                        # the already ranked candidate postures only after all
                        # ordinary candidates failed. Near the accepted pose
                        # first, then original candidate order. Each accepted
                        # orientation still needs the exact full endpoint proof.
                        current=t.kinematics.forward(t.q)
                        current_bed_frame=current.frames[t.machine.bed]
                        current_bed=current_bed_frame[:3,:3]
                        current_head=current.frames[t.machine.tool][:3,:3]
                        def rotation_gap(a,b):
                            cosine=float(np.clip((np.trace(a.T@b)-1.)*.5,-1.,1.))
                            return float(np.arccos(cosine))
                        ordered=sorted(postures,key=lambda item:(
                            rotation_gap(item[2][:3,:3],current_bed)+rotation_gap(item[1],current_head)))
                        if postures and not any(
                                rotation_gap(item[1],current_head)<1e-9 and
                                rotation_gap(item[2][:3,:3],current_bed[:3,:3])<1e-9
                                for item in ordered):
                            ordered.insert(0,(t.q.copy(),current_head.copy(),current_bed_frame.copy()))
                        tilt_limit=min(15.,max(.5,float(t.settings.orientation_tolerance)))
                        tilt_radii=[tilt_limit*f for f in (1/6,1/3,1/2,2/3,1.)]
                        roll_offsets=[0.]+[sign*15.*k for k in range(1,12)
                                            for sign in (1.,-1.)]+[180.]
                        azimuths=[k*45. for k in range(8)]
                        alignment_point=np.asarray(t._actual_point(),dtype=float)
                        check_points=[alignment_point]+list(targets)
                        def local_clear(qbase,rotation,bed):
                            checked=[]
                            for point in check_points:
                                q=qbase.copy()
                                q[:3]=transform_points(bed,point)-rotation@np.asarray(t.machine.tcp)
                                if (np.any(q<t.kinematics.minimum)
                                        or np.any(q>t.kinematics.maximum)):
                                    return None
                                pose=t.kinematics.forward(q)
                                checked.append((q,pose,point))
                            if not all(t._endpoint_clear(pose,point).clear
                                       for _,pose,point in checked):
                                return None
                            return [state for state,_,_ in checked[1:]]
                        def local_wrist(qbase,rotation):
                            wrist=list(euler_states(rotation,t.kinematics.wrist_sequence,
                                                    t.kinematics.minimum[6:9],t.kinematics.maximum[6:9],
                                                    qbase[6:9]))
                            if not wrist:return None
                            orientation=qbase.copy()
                            orientation[6:9]=min(wrist,key=lambda v:float(np.abs(v-qbase[6:9]).sum()))
                            return orientation
                        def point_margin(qbase,rotation,bed,points,contexts=None):
                            if not hasattr(t.world,'endpoint_clearance_margin'):return None
                            values=[]
                            for index,point in enumerate(points):
                                q=qbase.copy()
                                q[:3]=transform_points(bed,point)-rotation@np.asarray(t.machine.tcp)
                                if (np.any(q<t.kinematics.minimum)
                                        or np.any(q>t.kinematics.maximum)):
                                    return None
                                context=None if contexts is None else contexts[index]
                                try:
                                    value=t.world.endpoint_clearance_margin(
                                        t.kinematics.forward(q),point,1.0,context=context)
                                except TypeError:
                                    value=t.world.endpoint_clearance_margin(
                                        t.kinematics.forward(q),point,1.0)
                                values.append(float(value))
                            return min(values) if values else None
                        def local_margin(qbase,rotation,bed,contexts=None):
                            return point_margin(qbase,rotation,bed,targets,contexts)
                        def margin_search():
                            # A feasible posture can be a very narrow sliver where
                            # arm and tool-body clearance margins nearly touch.
                            # Use the advisory signed margin only to choose seeds
                            # and directions; every returned state still passes
                            # local_clear and all unchanged downstream checks.
                            if not hasattr(t.world,'endpoint_clearance_margin'):return None
                            from scipy.optimize import minimize
                            import time as _time
                            target_contexts=None
                            check_contexts=None
                            if hasattr(t.world,'endpoint_margin_context'):
                                try:
                                    target_contexts=[t.world.endpoint_margin_context(target)
                                                     for target in targets]
                                    check_contexts=[t.world.endpoint_margin_context(alignment_point)]+target_contexts
                                except (AttributeError,TypeError,ValueError):
                                    target_contexts=None
                                    check_contexts=None
                            started=_time.monotonic()
                            budget=min(2.,max(1.,float(t.settings.segment_time_limit)*.07))
                            evaluations=0
                            def combined_refine(seed_rotation):
                                # Endpoint-clear orientations can still graze at
                                # the alignment start point; refine the minimum
                                # margin over start and every piece endpoint.
                                base_qbase=t.q.copy()
                                def objective(delta):
                                    nonlocal evaluations
                                    rotation=(Rotation.from_rotvec(delta).as_matrix()
                                              @ seed_rotation)
                                    qstate=local_wrist(base_qbase,rotation)
                                    if qstate is None:return 1e6
                                    value=point_margin(qstate,rotation,current_bed_frame,
                                                       check_points,check_contexts)
                                    evaluations+=1
                                    return 1e6 if value is None else -float(value)
                                result=minimize(objective,np.zeros(3),method='Nelder-Mead',
                                                options={'maxiter':350,'xatol':1e-5,'fatol':1e-6})
                                rotation=(Rotation.from_rotvec(result.x).as_matrix()
                                          @ seed_rotation)
                                qstate=local_wrist(base_qbase,rotation)
                                if qstate is None:return None,rotation,float(-result.fun)
                                states=local_clear(qstate,rotation,current_bed_frame)
                                return states,rotation,float(-result.fun)
                            seed_tilts=sorted({max(.05,min(tilt_limit,x))
                                               for x in (tilt_limit/3.,2.*tilt_limit/3.)})
                            for qbase,base_head,bed in ordered[:4]:
                                t.audit.checkpoint()
                                if _time.monotonic()-started>=budget:break
                                e1=base_head[:,0];e2=base_head[:,1];u0=base_head[:,2]
                                seeds=[(0.,0.,0.,base_head)]
                                for tilt in seed_tilts:
                                    for azimuth in azimuths:
                                        axis=(np.cos(np.deg2rad(azimuth))*e1
                                              +np.sin(np.deg2rad(azimuth))*e2)
                                        u=Rotation.from_rotvec(axis*np.deg2rad(tilt)).apply(u0)
                                        projected=e1-u*(e1@u)
                                        if np.linalg.norm(projected)<1e-8:
                                            projected=e2-u*(e2@u)
                                        if np.linalg.norm(projected)<1e-8:continue
                                        projected=unit(projected)
                                        frame=np.column_stack((projected,np.cross(u,projected),u))
                                        seeds.append((tilt,azimuth,0.,frame))
                                ranked=[]
                                for tilt,azimuth,roll,rotation in seeds:
                                    t.audit.checkpoint()
                                    qstate=local_wrist(qbase,rotation)
                                    if qstate is None:continue
                                    margin=local_margin(qstate,rotation,bed,target_contexts)
                                    evaluations+=1
                                    if margin is None:continue
                                    if margin>0.:
                                        states=local_clear(qstate,rotation,bed)
                                        if states is not None:
                                            t.audit.emit('whole_posture_tilt',
                                                'Found a clear bounded clearance-margin posture for the whole edge',
                                                level='DEBUG',data={'method':'bounded_clearance_margin_refinement',
                                                'tilt_degrees':float(tilt),'azimuth_degrees':float(azimuth),
                                                'roll_degrees':float(roll),'evaluations':int(evaluations),
                                                'margin':float(margin),'pieces':int(count)})
                                            return states
                                        refined,_,refined_margin=combined_refine(rotation)
                                        if refined is not None:
                                            t.audit.emit('whole_posture_tilt',
                                                'Found a clear bounded start/end clearance-margin posture for the whole edge',
                                                level='DEBUG',data={'method':'bounded_clearance_margin_start_end_refinement',
                                                'tilt_degrees':float(tilt),'azimuth_degrees':float(azimuth),
                                                'roll_degrees':float(roll),'evaluations':int(evaluations),
                                                'margin':float(refined_margin),'pieces':int(count)})
                                            return refined
                                    ranked.append((margin,tilt,azimuth,roll,rotation))
                                ranked.sort(key=lambda item:-item[0])
                                for margin,tilt,azimuth,roll,seed_rotation in ranked[:2]:
                                    if _time.monotonic()-started>=budget:break
                                    t.audit.checkpoint()
                                    def objective(delta):
                                        nonlocal evaluations
                                        rotation=(Rotation.from_rotvec(delta).as_matrix()
                                                  @ seed_rotation)
                                        qstate=local_wrist(qbase,rotation)
                                        if qstate is None:return 1e6
                                        value=local_margin(qstate,rotation,bed,target_contexts)
                                        evaluations+=1
                                        return 1e6 if value is None else -float(value)
                                    result=minimize(objective,np.zeros(3),method='Nelder-Mead',
                                                    options={'maxiter':90,'xatol':2e-4,'fatol':1e-5})
                                    rotation=(Rotation.from_rotvec(result.x).as_matrix()
                                              @ seed_rotation)
                                    qstate=local_wrist(qbase,rotation)
                                    if qstate is None:continue
                                    states=local_clear(qstate,rotation,bed)
                                    if states is not None:
                                        t.audit.emit('whole_posture_tilt',
                                            'Found a clear bounded clearance-margin posture for the whole edge',
                                            level='DEBUG',data={'method':'bounded_clearance_margin_refinement',
                                            'seed_tilt_degrees':float(tilt),'seed_azimuth_degrees':float(azimuth),
                                            'seed_roll_degrees':float(roll),'evaluations':int(evaluations),
                                            'margin':float(-result.fun),'pieces':int(count)})
                                        return states
                                    if -result.fun>0.:
                                        refined,_,refined_margin=combined_refine(rotation)
                                        if refined is not None:
                                            t.audit.emit('whole_posture_tilt',
                                                'Found a clear bounded start/end clearance-margin posture for the whole edge',
                                                level='DEBUG',data={'method':'bounded_clearance_margin_start_end_refinement',
                                                'seed_tilt_degrees':float(tilt),'seed_azimuth_degrees':float(azimuth),
                                                'seed_roll_degrees':float(roll),'evaluations':int(evaluations),
                                                'margin':float(refined_margin),'pieces':int(count)})
                                            return refined
                            # The local seeds can all sit in the wrong clearance
                            # basin when the nearest clear orientation is far
                            # from every ranked candidate. Sample a bounded
                            # deterministic Fibonacci tool-up grid with roll
                            # offsets, then refine only the best advisory margin
                            # seeds; exact local_clear still decides acceptance.
                            global_started=_time.monotonic()
                            global_budget=min(9.,max(3.5,float(t.settings.segment_time_limit)*.30))
                            def global_left():
                                return global_budget-(_time.monotonic()-global_started)
                            base_qbase=t.q.copy()
                            golden_angle=np.pi*(3.-np.sqrt(5.))
                            rolls=[k*45. for k in range(8)]
                            sampled=[]
                            n_up=120
                            for up_index in range(n_up):
                                if global_left()<=0:break
                                t.audit.checkpoint()
                                z=1.-2.*(up_index+.5)/n_up
                                radius=max(0.,1.-z*z)**.5
                                phi=up_index*golden_angle
                                up=np.array([radius*np.cos(phi),radius*np.sin(phi),z])
                                reference=(np.array([1.,0.,0.]) if abs(up[0])<.9
                                           else np.array([0.,1.,0.]))
                                e1=unit(reference-up*(reference@up))
                                base_frame=np.column_stack((e1,np.cross(up,e1),up))
                                for roll in rolls:
                                    if global_left()<=0:break
                                    rotation=(Rotation.from_rotvec(up*np.deg2rad(roll)).as_matrix()
                                              @ base_frame)
                                    qstate=local_wrist(base_qbase,rotation)
                                    if qstate is None:continue
                                    margin=local_margin(qstate,rotation,current_bed_frame,target_contexts)
                                    evaluations+=1
                                    if margin is None:continue
                                    if margin>0.:
                                        states=local_clear(qstate,rotation,current_bed_frame)
                                        if states is not None:
                                            t.audit.emit('whole_posture_tilt',
                                                'Found a clear bounded global clearance-margin posture for the whole edge',
                                                level='DEBUG',data={'method':'bounded_clearance_margin_global_refinement',
                                                'up_index':int(up_index),'roll_degrees':float(roll),
                                                'evaluations':int(evaluations),'margin':float(margin),
                                                'pieces':int(count)})
                                            return states
                                        refined,_,refined_margin=combined_refine(rotation)
                                        if refined is not None:
                                            t.audit.emit('whole_posture_tilt',
                                                'Found a clear bounded global start/end clearance-margin posture for the whole edge',
                                                level='DEBUG',data={'method':'bounded_clearance_margin_global_start_end_refinement',
                                                'up_index':int(up_index),'roll_degrees':float(roll),
                                                'evaluations':int(evaluations),'margin':float(refined_margin),
                                                'pieces':int(count)})
                                            return refined
                                    sampled.append((margin,up_index,roll,rotation))
                            sampled.sort(key=lambda item:-item[0])
                            combined_reserve=min(2.5,global_budget*.30)
                            combined_attempted=set()
                            for margin,up_index,roll,seed_rotation in sampled[:5]:
                                if global_left()<=combined_reserve+0.08:break
                                t.audit.checkpoint()
                                def objective(delta):
                                    nonlocal evaluations
                                    rotation=(Rotation.from_rotvec(delta).as_matrix()
                                              @ seed_rotation)
                                    qstate=local_wrist(base_qbase,rotation)
                                    if qstate is None:return 1e6
                                    value=local_margin(qstate,rotation,current_bed_frame,target_contexts)
                                    evaluations+=1
                                    return 1e6 if value is None else -float(value)
                                result=minimize(objective,np.zeros(3),method='Nelder-Mead',
                                                options={'maxiter':100,'xatol':2e-4,'fatol':1e-5})
                                rotation=(Rotation.from_rotvec(result.x).as_matrix()
                                          @ seed_rotation)
                                qstate=local_wrist(base_qbase,rotation)
                                if qstate is None:continue
                                states=local_clear(qstate,rotation,current_bed_frame)
                                if states is not None:
                                    t.audit.emit('whole_posture_tilt',
                                        'Found a clear bounded global clearance-margin posture for the whole edge',
                                        level='DEBUG',data={'method':'bounded_clearance_margin_global_refinement',
                                        'seed_up_index':int(up_index),'seed_roll_degrees':float(roll),
                                        'evaluations':int(evaluations),'margin':float(-result.fun),
                                        'pieces':int(count)})
                                    return states
                                if -result.fun>0.:
                                    combined_attempted.add((up_index,roll))
                                    refined,_,refined_margin=combined_refine(rotation)
                                    if refined is not None:
                                        t.audit.emit('whole_posture_tilt',
                                            'Found a clear bounded global start/end clearance-margin posture for the whole edge',
                                            level='DEBUG',data={'method':'bounded_clearance_margin_global_start_end_refinement',
                                            'seed_up_index':int(up_index),'seed_roll_degrees':float(roll),
                                            'evaluations':int(evaluations),'margin':float(refined_margin),
                                            'pieces':int(count)})
                                        return refined
                            # A forced whole-edge posture needs both the alignment
                            # start point and every piece endpoint to clear. If
                            # endpoint-margin seeds did not produce a positive
                            # endpoint, directly refine the combined start/end
                            # margin from the best bounded global seeds within
                            # the remaining budget; exact local_clear still checks.
                            for margin,up_index,roll,seed_rotation in sampled[:6]:
                                if global_left()<=0.08:break
                                if (up_index,roll) in combined_attempted:continue
                                t.audit.checkpoint()
                                refined,_,refined_margin=combined_refine(seed_rotation)
                                if refined is not None:
                                    t.audit.emit('whole_posture_tilt',
                                        'Found a clear bounded global combined start/end clearance-margin posture for the whole edge',
                                        level='DEBUG',data={'method':'bounded_clearance_margin_global_start_end_refinement',
                                        'seed_up_index':int(up_index),'seed_roll_degrees':float(roll),
                                        'evaluations':int(evaluations),'margin':float(refined_margin),
                                        'pieces':int(count)})
                                    return refined
                            return None
                        def local_search():
                            trials=0
                            for qbase,base_head,bed in ordered:
                                e1=base_head[:,0];e2=base_head[:,1];u0=base_head[:,2]
                                for tilt in tilt_radii:
                                    for azimuth in azimuths:
                                        if trials>=1024:return None
                                        axis=(np.cos(np.deg2rad(azimuth))*e1
                                              +np.sin(np.deg2rad(azimuth))*e2)
                                        u=Rotation.from_rotvec(axis*np.deg2rad(tilt)).apply(u0)
                                        projected=e1-u*(e1@u)
                                        if np.linalg.norm(projected)<1e-8:
                                            projected=e2-u*(e2@u)
                                        if np.linalg.norm(projected)<1e-8:continue
                                        projected=unit(projected)
                                        base_frame=np.column_stack((projected,np.cross(u,projected),u))
                                        for roll in roll_offsets:
                                            if trials>=1024:return None
                                            trials+=1
                                            t.audit.checkpoint()
                                            rotation=(Rotation.from_rotvec(u*np.deg2rad(roll)).as_matrix()
                                                      @ base_frame)
                                            orientation=local_wrist(qbase,rotation)
                                            if orientation is None:continue
                                            states=local_clear(orientation,rotation,bed)
                                            if states is not None:
                                                t.audit.emit('whole_posture_tilt',
                                                    'Found a clear bounded tool-axis tilt and roll posture for the whole edge',
                                                    level='DEBUG',data={'tilt_degrees':float(tilt),
                                                    'azimuth_degrees':float(azimuth),'roll_degrees':float(roll),
                                                    'trials':int(trials),'pieces':int(count)})
                                                return states
                            return None
                        states=margin_search()
                        if states is None:states=local_search()
                        if states is not None:
                            t._whole_posture_q=states[0].copy()
                    if t._whole_posture_q is not None:
                        from .kinematics import Candidate
                        from .math3d import angle
                        from .quality import pose_quality
                        pose=t.kinematics.forward(t._whole_posture_q)
                        bed=pose.frames[t.machine.bed]
                        error=angle(pose.up,bed[:3,:3]@normals[0])
                        nominal=transform_points(bed,targets[0])
                        cand=Candidate(pose,pose_quality(t.kinematics,pose,nominal,t.q),
                                       0.,error,0.,False,True,
                                       error>t.settings.orientation_tolerance)
                        try:
                            t._align_clearance_pose(cand,start,start_normal,180.,
                                                    targets[0],normals[0])
                        except PlanningError as exc:
                            if exc.code=='SEGMENT_TIME_LIMIT':raise
                execute(t,start,end,start_normal,end_normal,tangent,rotary,extrusion,
                        heights,volume_scales,nominal_thickness,_before_piece=before_piece)
                final_limit=(p.settings.position_tolerance if policy=='whole_posture' else 1e-8)
                if (len(t.support.beads)<=trial.b
                        or float(np.linalg.norm(t.current_point-end))>final_limit+1e-9):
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


class _FreshMaterial:
    """Minimal material container for the exact freshly deposited beads."""
    __slots__ = ('centers', 'axes', 'halves', 'index')

    def __init__(self, centers, axes, halves):
        self.centers, self.axes, self.halves = centers, axes, halves
        self.index = self

    def intersection(self, bounds):
        return range(len(self.halves))

    def geometry_arrays(self, ids):
        return self.centers[ids], self.axes[ids], self.halves[ids]


@timed('deposition.post_collision')
def post_deposition_pose_collision(p,q,point,trace,normals,height,width,affine):
    """Check the endpoint pose against only the bead just deposited.

    The incoming sweep already certified structural pairs and all earlier
    occupancy at this pose.  Only freshly created capsules can introduce a
    new collision, so the exact ordinary separating-plane predicate is
    applied directly to those beads for nearby machine components.  The
    broad phase uses the same component box and clearance as bead_separated.
    """
    from .audit import PlanningError
    from .collision import (CollisionResult, _shape_collisions, _within_bounds,
                            cone_contact_cut)
    from .material_collision import bead_separated
    from .math3d import transform_points, unit
    points = np.asarray(trace)
    normals = np.asarray(normals)
    edges = np.diff(points, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    valid = lengths > PATH_POSITION_EPSILON
    all_valid = bool(valid.all())
    if (affine and not all_valid and len(points) > 1
            and np.any(edges[~valid] != 0.)
            and np.array_equal(normals, np.broadcast_to(normals[0], normals.shape))
            and np.linalg.norm(points[-1]-points[0]) > PATH_POSITION_EPSILON):
        points = points[[0, -1]]
        normals = normals[[0, -1]]
        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        all_valid = True
    if affine:
        affine = bool(all_valid and np.array_equal(
            normals, np.broadcast_to(normals[0], normals.shape)))
    centers, axes_list, halves = [], [], []

    def add(start, end, normal):
        direction = np.asarray(end) - start
        length = np.linalg.norm(direction)
        if length < 1e-8:
            return
        tangent = direction/length
        up = np.asarray(normal) - tangent*np.dot(normal, tangent)
        if np.linalg.norm(up) < 1e-8 or not np.isfinite(up).all():
            raise PlanningError('SUPPORT_BUILD_NORMAL',
                                'A deposition move has no resolved transverse bead direction.')
        up = unit(up)
        sideways = np.cross(up, tangent)
        axes = np.empty((3, 3))
        axes[:, 0], axes[:, 1], axes[:, 2] = tangent, sideways, up
        half = np.array([length/2, np.asarray(width).item()/2, height/2])
        centers.append((np.asarray(start)+end)/2-up*height/2)
        axes_list.append(axes)
        halves.append(half)

    if affine:
        add(points[0], points[-1], normals[0])
    else:
        starts, ends = ((points[:-1], points[1:]) if all_valid
                        else (points[:-1][valid], points[1:][valid]))
        selected_normals = normals[1:] if all_valid else normals[1:][valid]
        for start, end, normal in zip(starts, ends, selected_normals):
            add(start, end, normal)
    if not centers:
        return CollisionResult(True)
    material = _FreshMaterial(np.asarray(centers), np.asarray(axes_list), np.asarray(halves))
    # Build the exact same conservative sphere occupancy as the collision
    # world would add for this trace, then run the ordinary sphere predicate
    # and the same tool-contact exemption before the real-bead fallback.
    selected_edges = edges if all_valid else edges[valid]
    selected_lengths = lengths if all_valid else lengths[valid]
    spacing = min(p.settings.line_width, p.settings.layer_height)
    if not len(selected_lengths):
        sphere_centers = np.empty((0, 3)); sphere_radii = np.empty(0)
    else:
        counts = (None if selected_lengths.max() <= spacing
                  else np.maximum(1, np.ceil(selected_lengths/spacing).astype(int)))
        selected_starts = points[:-1] if all_valid else points[:-1][valid]
        if counts is None or counts.max() == 1:
            sphere_centers = selected_starts + selected_edges*.5
            ds = selected_lengths
            sites = slice(None)
        else:
            sites = np.repeat(np.arange(len(counts)), counts)
            bases = np.repeat(np.r_[0, np.cumsum(counts[:-1])], counts)
            fractions = (np.arange(len(sites))-bases+.5)/counts[sites]
            sphere_centers = selected_starts[sites] + selected_edges[sites]*fractions[:, None]
            ds = selected_lengths/counts
        sphere_radii = np.sqrt((max(p.settings.line_width, width)/2)**2
                               + (max(p.settings.layer_height, height)/2)**2
                               + (ds/2)**2)[sites]
    pose = p.kinematics.forward(q)
    frames = pose.frames
    inverse_bed = np.linalg.inv(frames[p.machine.bed])
    for component in p.world.components:
        if component.name == p.machine.bed:
            continue
        part_frame = inverse_bed@frames[component.name]
        bounds = p.world.bounds[component.name]
        strict_cone = (getattr(p.settings, 'strict_cone_tip_clearance', False)
                       and component.name == p.machine.tool
                       and component.geometry.kind == 'cone')
        if strict_cone and p.world.has_material_geometry():
            local_contact = transform_points(np.linalg.inv(part_frame), point)
            cut = cone_contact_cut(p.machine, component.geometry, local_contact)
            if (not bead_separated(p.world, component, pose, material,
                                   matrix=part_frame, tip_cut=cut)
                    or (cut and not bead_separated(p.world, component, pose, material,
                                                   matrix=part_frame, allow_touch=True))):
                return CollisionResult(
                    False, 'Continuous cone body clearance or outlet nonpenetration is not certified',
                    (component.name, 'printed_material'))
            continue
        if not len(sphere_centers):
            continue
        local = transform_points(np.linalg.inv(part_frame), sphere_centers)
        near_radii = sphere_radii + p.machine.clearance
        eligible = _within_bounds(local, bounds, near_radii)
        if not eligible.any():
            continue
        local = local[eligible]
        close_centers = sphere_centers[eligible]
        close_radii = sphere_radii[eligible]
        collided = _shape_collisions(local, component.geometry, bounds,
                                     close_radii + p.machine.clearance)
        if point is not None and component.name == p.machine.tool and not strict_cone:
            near_contact = (np.linalg.norm(close_centers-point, axis=1)
                            <= p.machine.contact_allowance+close_radii)
            axial = (local-np.asarray(p.machine.tcp))@unit(p.machine.tool_up)
            collided &= ~(near_contact & (axial < p.machine.contact_allowance))
        if not collided.any():
            continue
        if p.world.has_material_geometry():
            cut = 0.
            if (component.name == p.machine.tool and component.geometry.kind == 'cone'
                    and point is not None and not strict_cone):
                local_contact = transform_points(np.linalg.inv(part_frame), point)
                cut = cone_contact_cut(p.machine, component.geometry, local_contact)
            if cut:
                exemption = (
                    point, p.machine.contact_allowance,
                    transform_points(part_frame, np.asarray(p.machine.tcp)),
                    part_frame[:3, :3] @ unit(p.machine.tool_up))
                certified = (
                    bead_separated(p.world, component, pose, material,
                                   matrix=part_frame, tip_cut=cut)
                    and bead_separated(p.world, component, pose, material,
                                       matrix=part_frame, allow_touch=True,
                                       contact_exemption=exemption))
            else:
                certified = bead_separated(p.world, component, pose, material,
                                           matrix=part_frame)
            if certified:
                continue
        return CollisionResult(False, 'Tool or machine intersects freshly deposited material',
                               (component.name, 'printed_material'))
    return CollisionResult(True)


def fresh_bead_records(trace,normals,height,width,affine):
    """Build the exact ordered capsule records deposited by a trace."""
    points,normals=np.asarray(trace),np.asarray(normals)
    edges=np.diff(points,axis=0);lengths=np.linalg.norm(edges,axis=1)
    valid=lengths>PATH_POSITION_EPSILON;all_valid=bool(valid.all())
    if (affine and not all_valid and len(points)>1
            and np.any(edges[~valid]!=0.)
            and np.array_equal(normals,np.broadcast_to(normals[0],normals.shape))
            and np.linalg.norm(points[-1]-points[0])>PATH_POSITION_EPSILON):
        points=points[[0,-1]];normals=normals[[0,-1]]
        edges=np.diff(points,axis=0);lengths=np.linalg.norm(edges,axis=1)
        all_valid=True
    if affine:
        affine=bool(all_valid and np.array_equal(
            normals,np.broadcast_to(normals[0],normals.shape)))
    records=[]
    def add(start,end,normal):
        direction=np.asarray(end)-start;length=np.linalg.norm(direction)
        if length<1e-8:return
        tangent=direction/length
        up=np.asarray(normal)-tangent*np.dot(normal,tangent)
        if np.linalg.norm(up)<1e-8 or not np.isfinite(up).all():
            raise PlanningError('SUPPORT_BUILD_NORMAL',
                                'A deposition move has no resolved transverse bead direction.')
        up=unit(up)
        if tangent.shape==(3,) and tangent.dtype==np.float64:
            x,y,z=up;a,b,c=tangent
            sideways=np.array((y*c-z*b,z*a-x*c,x*b-y*a))
        else:
            sideways=np.cross(up,tangent)
        axes=np.empty((3,3));axes[:,0]=tangent;axes[:,1]=sideways;axes[:,2]=up
        half=np.array([length/2,np.asarray(width).item()/2,height/2])
        records.append((((np.asarray(start)+end)/2-up*height/2),axes,half))
    if affine:
        add(points[0],points[-1],normals[0])
    else:
        starts,ends=((points[:-1],points[1:]) if all_valid
                     else (points[:-1][valid],points[1:][valid]))
        selected_normals=normals[1:] if all_valid else normals[1:][valid]
        for start,end,normal in zip(starts,ends,selected_normals):add(start,end,normal)
    return records


@timed('deposition.prospective_gate')
def prospective_bead_rejection(p,q,point,trace,normals,height,width,affine):
    """Check the exact post-command material union without mutating the owner.

    The ordinary sweep still checks the complete incoming motion. This gate
    evaluates the identical executed bead geometry (including volume-derived
    width and adjusted height) at the endpoint, with the ordinary contact and
    collision predicates. No future bead is admitted as support.
    """
    collision=post_deposition_pose_collision(p,q,point,trace,normals,height,width,affine)
    if not collision.clear:
        return 'POST_DEPOSITION_COLLISION'
    # Use the same exact fresh capsule geometry to reject a trapping candidate
    # while alternative postures for this source edge remain available. The
    # old endpoint certificate already covers the unchanged prefix material.
    from .future_access import preserves_beads
    fresh=fresh_bead_records(trace,normals,height,width,affine)
    if not preserves_beads(p,fresh,getattr(p,'_local_future_access_targets',()),
                           'local_future_access_declined'):
        return 'LOCAL_FUTURE_ACCESS_BLOCKED'
    if not preserves_beads(p,fresh,getattr(p,'_future_access_targets',()),
                           'future_access_declined'):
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
    # Recursive arc subdivision can legitimately need more than a fixed
    # 3-second probe.  If the probe expires, its partial work is discarded and
    # the ordinary search repeats the same tree until the enclosing segment
    # deadline expires.  Let the private proof use the full enclosing segment
    # deadline (never more than the configured segment limit).  The private
    # proof repeats the exact same checked search tree when it expires, so an
    # artificial share only discards progress and repeats that tree until the
    # enclosing timeout.  If the proof fails early, its unused allowance is
    # returned and the ordinary fallback keeps the same enclosing deadline.
    limit = float(p.settings.segment_time_limit)
    remaining = p.audit.remaining_deadline() if hasattr(p.audit, 'remaining_deadline') else None
    seconds = limit if remaining is None else min(limit, remaining)
    if seconds <= .02:
        return False
    try:
        with p.audit.deadline(seconds, point=point, chunk=p._context.get('chunk'),
                              layer=p._context.get('layer'), operation='arc_subdivision_probe'):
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
