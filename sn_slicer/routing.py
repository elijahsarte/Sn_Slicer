"""Deterministic, bounded bidirectional configuration-space travel search."""

from .performance import timed
import numpy as np


@timed('arrival.graph_search')
def find_route(kinematics, world, start, goal, contact, budget, audit):
    """RRT-Connect fallback after direct/lifted/parked routes fail.

    Every accepted edge uses the same sampled collision checker as all other
    motion. This is a feasible-route search, not a global optimality proof.
    """
    if budget <= 0:
        return None
    start, goal = np.asarray(start,dtype=float), np.asarray(goal,dtype=float)
    rng = np.random.default_rng(713)
    scale = np.where(kinematics.rotary, 18., 20.)
    trees = [([np.array(start, copy=True)], [-1]), ([np.array(goal, copy=True)], [-1])]
    audit.emit("route_search", "Searching alternate joint-space travel routes", data={"sample_budget": budget})

    def extend(tree, target):
        nodes, parents = tree
        distance = np.linalg.norm((np.asarray(nodes)-target)/scale, axis=1)
        near = int(np.argmin(distance))
        if distance[near] < 1e-8:
            return near, True
        q = nodes[near]+(target-nodes[near])/max(1., distance[near])
        if not world.sweep(nodes[near], q, contact, travel=True).clear:
            return None, False
        nodes.append(q); parents.append(near)
        return len(nodes)-1, distance[near] <= 1

    def branch(tree, index):
        result = []
        while index >= 0:
            result.append(tree[0][index]); index = tree[1][index]
        return result[::-1]

    for iteration in range(budget):
        audit.checkpoint()
        a, b = iteration % 2, 1-iteration % 2
        selector = rng.random()
        if selector < .25:
            target = trees[b][0][0]
        elif selector < .75:
            # Local corridor around the actual joint endpoints, with increasing
            # spread as search progresses. Global samples still explore every
            # allowed axis range, including alternate windings.
            fraction = rng.random()
            spread = scale*(.5 + 2.*iteration/max(1,budget-1))
            target = np.clip((1-fraction)*start+fraction*goal + rng.normal(size=len(scale))*spread,
                             kinematics.minimum,kinematics.maximum)
        else:
            target = rng.uniform(kinematics.minimum, kinematics.maximum)
        index_a, _ = extend(trees[a], target)
        if index_a is None:
            continue
        meeting = trees[a][0][index_a]
        for _ in range(8):
            index_b, reached = extend(trees[b], meeting)
            if index_b is None:
                break
            if reached:
                left, right = branch(trees[a], index_a), branch(trees[b], index_b)
                route = left+right[-2::-1] if a == 0 else right+left[-2::-1]
                # Deterministic collision-checked shortcuts reduce transform
                # count and traversal time without changing endpoint quality.
                compact = [route[0]]; i = 0
                while i < len(route)-1:
                    j = len(route)-1
                    while j > i+1 and not world.sweep(route[i], route[j], contact, travel=True).clear:
                        j -= 1
                    compact.append(route[j]); i = j
                audit.emit("route_search", "Found collision-checked alternate travel route", data={"samples": iteration+1, "waypoints": len(compact)-1}, math={"joint_waypoints": compact})
                return compact[1:]
            if sum(len(t[0]) for t in trees) >= budget*2:
                break
        if sum(len(t[0]) for t in trees) >= budget*2:
            break
    audit.emit("route_search", "Alternate travel search exhausted its sample budget", level="WARNING", data={"samples": budget, "nodes": sum(len(t[0]) for t in trees)})
    return None


class ArrivalSearch:
    """Fair, exact-endpoint arrival search. No motion is committed here.

    A timed-out route is not proof that its endpoint is impossible. Preserve
    alternative endpoints and spend only part of the parent deadline on each
    speculative detour. Every accepted path still uses the original sweeps.
    """
    def __init__(self, planner, point, normal):
        from collections import deque
        self.planner = planner
        from .failure_reasons import ReasonCounts
        self.failure_reasons = ReasonCounts()
        self.point, self.normal = point, normal
        self.pending = deque()
        self.seen = set()
        self.timed_out = []
        self._retrying = False
        self._last_timeout = False
        self._preferred_attempted = set()
        self._deep_attempted = set()

    def prefer_ideal_before(self, alternative):
        """Check a queued golden-lower-bound endpoint before a worse arrival.

        Quick travel exhaustion says nothing about a remote reorientation.
        Failed deeper probes retain their normal place in the pending queue.
        """
        from .quality import ideal_geometry, candidate_quality
        if ideal_geometry(alternative):return None
        proposals=sorted(((c,m) for c,m in self.pending if ideal_geometry(c)),
                         key=lambda pair:candidate_quality(pair[0]))
        for candidate,mode in proposals[:2]:
            key=np.asarray(candidate.pose.q,dtype=float).tobytes()
            if key in self._preferred_attempted or key in self._deep_attempted:continue
            self._preferred_attempted.add(key)
            seconds=min(8.,max(2.,float(self.planner.settings.arrival_time_limit)*.2))
            route=self._try(candidate,False,seconds)
            if route is not None:
                self.planner.audit.emit('upright_arrival_recovered',
                    'Validated a deeper route to the preferred geometric endpoint before a worse quick arrival',
                    data={'preferred_score':candidate.score,'alternative_score':alternative.score,'legs':len(route)})
                return candidate,route,mode
        return None

    def _try(self, candidate, quick, seconds=None):
        from .audit import PlanningError
        p = self.planner
        self._last_timeout = False
        previous = getattr(p, '_arrival_quick_route', False)
        p._arrival_quick_route = quick
        try:
            if seconds is None:
                return p._travel_routes(candidate.pose.q, self.point, self.normal)
            with p.audit.optional_search_deadline(seconds):
                return p._travel_routes(candidate.pose.q, self.point, self.normal)
        except PlanningError as exc:
            if exc.code != 'SEGMENT_TIME_LIMIT':
                raise
            p.audit.checkpoint()  # propagate real cancellation/parent timeout
            self._last_timeout = True
            return None
        finally:
            p._arrival_quick_route = previous

    def _outcome(self, stage, candidate, mode, route, elapsed, extra=None):
        data = {'clear': route is not None, 'seconds': round(float(elapsed), 4),
                'pending': len(self.pending), 'mode': mode,
                'score': getattr(candidate, 'score', None),
                'orientation_error_deg': float(getattr(candidate, 'orientation_error', 0.)),
                'timed_out': bool(self._last_timeout)}
        if extra:
            data.update(extra)
        self.planner.audit.emit(stage, 'Checked an arrival endpoint and route family',
                                level='DEBUG', data=data)

    def quick(self, candidate, mode):
        import time
        key = np.asarray(candidate.pose.q, dtype=np.float64).tobytes()
        if key in self.seen:
            return None
        self.seen.add(key)
        started = time.monotonic()
        route = self._try(candidate, True, 2.)
        if route is None:
            self.pending.append((candidate, mode))
        self._outcome('arrival_quick_checked', candidate, mode, route,
                      time.monotonic()-started, {'seen': len(self.seen)})
        return route

    def _pop_pending(self):
        """Choose the best golden-ranked pending endpoint, then FIFO aliases.

        A later candidate family can contain a posture with a strictly better
        golden quality than an earlier family. Deep route probes must not let
        discovery order bypass that ranking. Incomplete candidate metadata
        keeps the original FIFO order for compatibility with simple callers.
        """
        from .quality import ideal_geometry, candidate_quality
        best_index = best_rank = None
        for index, (candidate, mode) in enumerate(self.pending):
            try:
                score = tuple(float(value) for value in candidate_quality(candidate))
                if len(score) < 3 or not all(np.isfinite(score)):
                    continue
                key = np.asarray(candidate.pose.q, dtype=np.float64).tobytes()
                rank = (1 if key in self._deep_attempted else 0,
                        0 if ideal_geometry(candidate) else 1, score)
            except (AttributeError, TypeError, ValueError):
                continue
            if best_rank is None or rank < best_rank:
                best_index, best_rank = index, rank
        if best_index is None:
            return self.pending.popleft()
        item = self.pending[best_index]
        del self.pending[best_index]
        return item

    def deep_next(self, final=False):
        if not self.pending:
            return None
        import time
        candidate, mode = self._pop_pending()
        self._deep_attempted.add(np.asarray(candidate.pose.q,dtype=np.float64).tobytes())
        # When other candidates remain, never let one stochastic detour
        # exhaust the segment. The last candidate gets the ordinary search.
        seconds = (None if final and not self.pending else
                   max(2., float(self.planner.settings.arrival_time_limit) /
                       max(8., 2.*(len(self.pending)+1))))
        started = time.monotonic()
        route = self._try(candidate, False, seconds)
        if self._last_timeout and not self._retrying:
            self.timed_out.append((candidate, mode))
        self._outcome('arrival_deep_checked', candidate, mode, route,
                      time.monotonic()-started,
                      {'final': bool(final), 'allowance': seconds})
        return None if route is None else (candidate, route, mode)

    def retry_timed_out(self):
        # Only one final round, not an unbounded retry loop. A timeout in a
        # speculative child budget must not permanently exclude an endpoint.
        if self.timed_out and not self._retrying:
            self.pending.extend(self.timed_out)
            self.timed_out.clear()
            self._retrying = True
            return True
        return False


def affine_transit(planner, start, goal, sweep):
    """Topology-certified withdrawal/approach with independently chosen sides.

    The position solve holds all non-affine joints; arbitrary declared linear
    chains are supported. A remote bridge can then change orientation safely.
    Candidate endpoints, transitions and contact exceptions are all tested by
    the caller's ordinary sweep. No guessed free space or collision exemption.
    """
    from .math3d import transform_points, unit
    p = planner
    kin = p.kinematics
    ik = kin.generic_ik
    lift = float(p.settings.travel_lift)
    if lift <= 0 or not ik.affine_translation_axes:
        return None
    poses = [kin.forward(q) for q in (start, goal)]
    bed = [pose.frames[p.machine.bed] for pose in poses]
    tips = [transform_points(np.linalg.inv(b), pose.tip) for b,pose in zip(bed,poses)]
    ups = [b[:3,:3].T @ pose.up for b,pose in zip(bed,poses)]
    headings = [b[:3,:3].T @ pose.frames[p.machine.tool][:3,:3] @ kin.tool_tangent
                for b,pose in zip(bed,poses)]
    directions = [*np.eye(3), *-np.eye(3)]
    center = np.asarray(p.document.mesh.bounds).mean(axis=0)
    outward = [tip-center for tip in tips]
    def state(i, target, world=False):
        q = (start, goal)[i]
        up = poses[i].up if world else ups[i]
        heading = bed[i][:3,:3] @ headings[i] if world else headings[i]
        c = ik.affine_continuation(target, up, heading, q, p.settings, world=world)
        return None if c is None else c.pose.q
    def clear(a,b):
        p.audit.checkpoint()
        return sweep(a,b).clear
    # First prefer short, local retreats. Test the two endpoint sides
    # independently, so asymmetric branch/fixture clearance is not lost.
    departures, arrivals = [], []
    seen = [set(),set()]
    for distance in (lift, 2*lift, 4*lift):
        added = [[],[]]
        for i in (0,1):
            choices = [ups[i]]
            if np.linalg.norm(outward[i]) > 1e-9:
                choices.append(unit(outward[i]))
            choices.extend(directions)
            for direction in choices:
                p.audit.checkpoint()
                q = state(i, tips[i]+direction*distance)
                if q is None or q.tobytes() in seen[i]:
                    continue
                seen[i].add(q.tobytes())
                if (clear(start,q) if i == 0 else clear(q,goal)):
                    added[i].append(q)
        # New pairs only; exact repeated edge checks also share caller cache.
        pairs = [(a,b) for a in added[0] for b in [*arrivals,*added[1]]]
        pairs += [(a,b) for a in departures for b in added[1]]
        pairs.sort(key=lambda pair: kin.time_score(start,pair[0]) +
                   kin.time_score(*pair) + kin.time_score(pair[1],goal))
        for a,b in pairs:
            if clear(a,b):
                return [a,b,goal]
        departures.extend(added[0]); arrivals.extend(added[1])
    return None


def affine_remote_park(planner,start,goal,sweep):
    """Withdraw, change the bed/tool orientation remotely, and approach.

    World-space park proposals come from the actual geometry extents; they
    are not clearance certificates. Both independent translations and the
    entire interpolated reorientation must pass the ordinary swept checker.
    Applies to any declared chain with certified affine translation axes.
    """
    p=planner;kin=p.kinematics;ik=kin.generic_ik
    if not ik.affine_translation_axes:return None
    poses=[kin.forward(q) for q in (start,goal)]
    from .math3d import unit
    lift=float(p.settings.travel_lift)
    if lift<=0:return None
    radius=float(np.linalg.norm(p.document.mesh.vertices,axis=1).max())
    bed_mesh=p.world.meshes.get(p.machine.bed)
    if bed_mesh is not None:radius=max(radius,float(np.linalg.norm(bed_mesh.vertices,axis=1).max()))
    body=max((float(np.linalg.norm(mesh.vertices,axis=1).max()) for name,mesh in p.world.meshes.items() if name!=p.machine.bed),default=0.)
    z=max(radius+body+p.machine.clearance+lift,*(float(v.tip[2])+lift for v in poses))
    def at(i,point):
        pose=poses[i];heading=pose.frames[p.machine.tool][:3,:3]@kin.tool_tangent
        c=ik.affine_continuation(np.asarray(point),pose.up,heading,(start,goal)[i],p.settings,world=True)
        return None if c is None or c.position_error>1e-7 else c.pose.q
    # Independent local approach/retraction along each actual tool direction.
    raised=[at(i,pose.tip+pose.up*lift) for i,pose in enumerate(poses)]
    if any(q is None for q in raised):return None
    if not (sweep(start,raised[0]).clear and sweep(raised[1],goal).clear):return None
    # Preserve the actual world TCP while changing rotary joints at a remote
    # station. Different translation directions are explored, not a fixed ABC
    # order or a hardcoded model orientation.
    locations=[np.array([*poses[0].tip[:2],z]),np.array([*poses[1].tip[:2],z]),np.array([0.,0.,z])]
    for station in locations:
        p.audit.checkpoint()
        a,b=at(0,station),at(1,station)
        if a is None or b is None:continue
        if not sweep(raised[0],a).clear or not sweep(a,b).clear or not sweep(b,raised[1]).clear:continue
        return [raised[0],a,b,raised[1],goal]
    return None
