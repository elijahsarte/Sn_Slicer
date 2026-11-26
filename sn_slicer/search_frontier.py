"""Lazy geometric-lower-bound frontier for optional IK proposal families.

The frontier orders work, never certifies collisions, support or motion. The
caller may stop only after its ordinary physical acceptance checks succeed.
"""
import time
import hashlib
from .audit import PlanningError
from .quality import candidate_quality,ideal_geometry
from .performance import timed


def exact_nominal_lower_bound(candidate):
    return (ideal_geometry(candidate) and not candidate.degraded
            and candidate.orientation_error<=1e-5 and candidate.tangent_error<=1e-5)


@timed('kinematics.seed_frontier')
def prioritized_affine_frontier(candidates, audit, accept_proposal=lambda c:True, *, seconds=1., lower_bound_only=False):
    """Yield exact lower-bound candidates immediately, rank remaining ones.

    Budget charges generation and geometric prechecks, not consumer motion
    planning. No optional deadline remains active across a yield. Lower-bound
    only callers must retain their ordinary full numerical fallback.
    """
    proposals=iter(candidates);remaining=float(seconds);deferred=[];seen=set()
    while remaining>0:
        started=time.monotonic()
        try:
            with audit.optional_search_deadline(remaining):
                candidate=next(proposals)
                key=candidate.pose.q.tobytes()
                if key in seen:continue
                seen.add(key)
                suitable=accept_proposal(candidate)
        except StopIteration:break
        except PlanningError as exc:
            if exc.code!='SEGMENT_TIME_LIMIT':raise
            audit.checkpoint();break
        finally:remaining-=time.monotonic()-started
        if not suitable:continue
        if exact_nominal_lower_bound(candidate):yield candidate
        elif not lower_bound_only:deferred.append(candidate)
    yield from sorted(deferred,key=candidate_quality)


class DirectionSectorFrontier:
    """Ordered hierarchical search over a finite list of orientation proposals.

    Each pending item is a half-open range of proposal indices. A certificate
    may discard a range only if it excludes its entire elevation interval.
    Inconclusive ranges are bisected until individual candidates remain. The
    cursor is serializable (no generator or Python stack state required).
    """
    def __init__(self, elevations, certificate, state=None):
        import numpy as np
        self.elevations=np.asarray(elevations,dtype=float)
        self.certificate=certificate
        self.signature=hashlib.sha256(self.elevations.astype('<f8',copy=False).tobytes()).hexdigest()
        if state is not None and state.get('signature')!=self.signature:raise ValueError('Direction frontier inputs changed')
        self.pending=[(0,len(self.elevations))] if state is None and len(self.elevations) else ([] if state is None else [tuple(x) for x in state['pending']])
        self.pruned=0 if state is None else int(state['pruned'])
        self.bounds=0 if state is None else int(state['bounds'])
        self._length=len(self.elevations)
        if any(not 0<=a<b<=self._length for a,b in self.pending):raise ValueError('Invalid direction frontier range')
    def snapshot(self):
        return {'signature':self.signature,'pending':[list(x) for x in self.pending],'pruned':self.pruned,'bounds':self.bounds}
    def __iter__(self):return self
    def __next__(self):
        while self.pending:
            a,b=self.pending.pop()
            values=self.elevations[a:b]
            self.bounds+=1
            if self.certificate(float(values.min()),float(values.max())):
                self.pruned+=b-a
                return a,b,False
            if b-a==1 or float(values.min())==float(values.max()):return a,b,True
            mid=(a+b)//2
            self.pending.extend(((mid,b),(a,mid)))
        raise StopIteration


def certified_direction_stream(frames, kin, world, point, tolerance, audit, stats=None):
    """Keep original interleaving: pruned positions yield None, not a new order."""
    from itertools import islice
    import numpy as np
    from .normal_clearance import rigid_tool_boxes,rigid_tool_elevation_obstruction
    if not hasattr(world,'bounds') or not hasattr(world,'components') or not hasattr(kin,'generic_ik') or not rigid_tool_boxes(kin,world):
        yield from frames;return
    def cert(lo,hi):return rigid_tool_elevation_obstruction(kin,world,point,lo,hi,tolerance)
    iterator=iter(frames)
    while True:
        batch=list(islice(iterator,16))
        if not batch:return
        elevations=np.arcsin(np.clip([np.asarray(f[0])[2]/np.linalg.norm(f[0]) for f in batch],-1.,1.))
        frontier=DirectionSectorFrontier(elevations,cert)
        for a,b,available in frontier:
            audit.checkpoint()
            if available:yield from batch[a:b]
            else:
                if stats is not None:stats['certified_direction_proposals_skipped']=stats.get('certified_direction_proposals_skipped',0)+b-a
                yield from (None for _ in range(a,b))


class JointSectorFrontier:
    """Optional best-first angular search, with conservative joint-box bounds.

    Nonlinear/unproved rates make a box inconclusive. This frontier does not
    replace the ordinary multistart search: its seeds may leave their boxes
    in local optimization, and unvisited boxes remain represented in state.
    """
    def __init__(self, kin, current, normal, tangent, tolerance, rotary=False, world=False, state=None):
        import numpy as np
        self.kin=kin;self.current=np.asarray(current,dtype=float).copy()
        self.normal=np.asarray(normal,dtype=float);self.tangent=np.asarray(tangent,dtype=float)
        self.tolerance=float(tolerance);self.rotary=rotary;self.world=world
        self.axes=tuple(dict.fromkeys(kin.generic_ik._angular_paths[bool(world)]))
        self.rates=np.asarray([kin.generic_ik._angular_rates[i] for i in self.axes])
        self.pending=[];self.sequence=0;self.examined=0;self.pruned=0;self._split_pending=None
        digest=hashlib.sha256(kin.machine.model_dump_json().encode())
        for v in (self.current,self.normal,self.tangent,[self.tolerance,float(rotary),float(world)]):
            digest.update(np.asarray(v,dtype='<f8').tobytes())
        self.signature=digest.hexdigest()
        if state is None:
            if self.axes:self._add(kin.minimum[list(self.axes)],kin.maximum[list(self.axes)])
        else:
            if tuple(state['axes'])!=self.axes or state.get('signature')!=self.signature:raise ValueError('Joint sector inputs changed')
            self.sequence=int(state['sequence']);self.examined=int(state['examined']);self.pruned=int(state['pruned'])
            self.pending=[(float(r[0]),float(r[1]),int(r[2]),np.asarray(r[3]),np.asarray(r[4])) for r in state['pending']]
            if state.get('split_pending') is not None:self._split_pending=tuple(np.asarray(v,dtype=float) for v in state['split_pending'])
            import heapq;heapq.heapify(self.pending)
    def _add(self,lo,hi):
        import heapq
        import numpy as np
        from .math3d import angle
        q=self.current.copy();q[list(self.axes)]=(lo+hi)/2
        p=self.kin.forward(q);bed=np.eye(3) if self.world else p.frames[self.kin.machine.bed][:3,:3]
        error=angle(p.up,bed@self.normal)
        if self.rotary:error=max(error,angle(p.frames[self.kin.machine.tool][:3,:3]@self.kin.tool_tangent,bed@self.tangent))
        radius=180. if not np.isfinite(self.rates).all() else min(180.,float(self.rates@((hi-lo)/2)))
        lower=max(0.,error-radius-1e-6);self.examined+=1
        if lower>self.tolerance:self.pruned+=1;return
        self.sequence+=1
        heapq.heappush(self.pending,(lower,error,self.sequence,lo.copy(),hi.copy()))
    def snapshot(self):
        return {'signature':self.signature,'axes':list(self.axes),'sequence':self.sequence,'examined':self.examined,'pruned':self.pruned,
                'pending':[[float(e),float(mid_error),i,lo.tolist(),hi.tolist()] for e,mid_error,i,lo,hi in self.pending],
                'split_pending':None if self._split_pending is None else [v.tolist() for v in self._split_pending]}
    def next_seed(self):
        import heapq
        import numpy as np
        # Do not even create children until the owner asks for another seed.
        if self._split_pending is not None:
            lo,hi=self._split_pending;self._split_pending=None
            widths=hi-lo
            weights=np.where(np.isfinite(self.rates),self.rates,1.)*widths
            j=int(np.argmax(weights))
            if widths[j]>1e-6 and weights[j]>1e-12:
                mid=(lo[j]+hi[j])/2
                left=hi.copy();left[j]=mid
                right=lo.copy();right[j]=mid
                self._add(lo,left);self._add(right,hi)
        if not self.pending:return None
        _,_,_,lo,hi=heapq.heappop(self.pending)
        q=self.current.copy();q[list(self.axes)]=(lo+hi)/2
        self._split_pending=(lo,hi)
        return q


def extrapolated_branch(instructions,current,point,minimum,maximum):
    """A secant predictor from two consecutive accepted deposition states.

    No physical decision is reused; this is only a warm start. The caller
    must establish a current contour and revalidate every proposed motion.
    """
    import numpy as np
    if len(instructions)<2:return None
    a,b=instructions[-2:]
    if a.kind!='extrude' or b.kind!='extrude' or (a.chunk,a.layer,a.role,a.mode)!=(b.chunk,b.layer,b.role,b.mode):return None
    qa,qb=np.asarray(a.joints),np.asarray(b.joints)
    if not np.array_equal(qb,current):return None
    ab=np.asarray(b.point)-a.point;bc=np.asarray(point)-b.point
    length=float(np.linalg.norm(ab));next_length=float(np.linalg.norm(bc))
    if length<=1e-9 or next_length<=1e-9 or next_length>2*length or ab@bc<.5*length*next_length:return None
    factor=float(np.clip(ab@bc/(length*length),0.,2.))
    prediction=np.clip(qb+factor*(qb-qa),minimum,maximum)
    return prediction if not np.array_equal(prediction,qb) else None
