from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import itertools
from struct import pack, unpack
from types import SimpleNamespace
import warnings
from collections import OrderedDict

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .audit import PlanningError
from .math3d import angle, expression, rotation, transform_points, translation, unit
from .quality import QUALITY_ORDER, pose_quality


class _GeometricConvergence(Exception):
    def __init__(self, joints):
        self.joints = joints


@dataclass
class Pose:
    q: np.ndarray
    frames: dict[str, np.ndarray]
    tip: np.ndarray
    up: np.ndarray


class DeferredPose:
    """Exact recognized-topology endpoint; materialize component frames on use."""
    __slots__ = ('q','tip','up','_kinematics')

    def __init__(self,kinematics,q,tip,up):
        self._kinematics=kinematics
        self.q,self.tip,self.up=q.copy(),tip.copy(),up.copy()
        for value in (self.q,self.tip,self.up):value.flags.writeable=False

    @property
    def frames(self):
        return self._kinematics.forward(self.q).frames


@dataclass
class Candidate:
    pose: Pose
    score: tuple
    position_error: float
    orientation_error: float
    tangent_error: float
    rotary: bool
    clearance: bool = False
    degraded: bool = False
    endpoint_key: object | None = None
    orientation_preference: float | None = None


class Kinematics:
    def __init__(self, machine):
        self.machine = machine
        self.components = {c.name: c for c in machine.components}
        self.minimum = np.array([a.minimum for a in machine.axes])
        self.maximum = np.array([a.maximum for a in machine.axes])
        self.home = np.array([a.home for a in machine.axes])
        self.rotary = np.array([a.unit == "deg" for a in machine.axes])
        self._axis_names = [a.name for a in machine.axes]
        self._axis_limits = np.column_stack((self.minimum, self.maximum))
        tool_up = unit(machine.tool_up)
        helper = [1., 0, 0] if abs(tool_up[0]) < .8 else [0., 1, 0]
        self.tool_tangent = unit(np.cross(tool_up, helper))
        self.compiled = []
        self._forward_cache = OrderedDict()
        self._wrist_cache = OrderedDict()
        self._solve_cache = OrderedDict()  # Exact-input memoization; machine-local.
        self._narrow_seed_cache = OrderedDict()
        self.numeric_worker_capacity = None
        self._numeric_pool = None
        for axis in machine.axes:
            operations = [(t, [expression(v) for v in t.vector], expression(t.amount)) for t in axis.transforms]
            self.compiled.append(operations)
        self._cached_operations = lru_cache(maxsize=2048)(self._evaluate_operations)
        # Validate expression domains across limits, rather than just at q=0.
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            self.forward(self.minimum+(self.maximum-self.minimum)*fraction)
        self.analytic_cartesian = self._is_cartesian_bed()
        from .wrist import detect_wrist
        self.wrist_sequence=detect_wrist(machine)
        # General-purpose acceleration is available for *every* component
        # hierarchy / transform-expression topology, including arrangements
        # for which no exact analytic inverse was proved.
        from .generic_ik import GenericIK
        self.generic_ik = GenericIK(self)

    def _is_cartesian_bed(self):
        """Prove the exact stock XYZ + bed Rx Ry Rz transform topology.

        Custom expressions/chains stay on the general numerical solver.
        Component geometry and joint limits may still be customized.
        """
        from .config import default_machine
        reference = default_machine()
        if len(self.machine.axes) != 6 or self.machine.bed != reference.bed or self.machine.tool != reference.tool:
            return False
        if not np.array_equal(self.machine.tool_up, [0, 0, 1]): return False
        for name in ("bed", "carriage_x", "carriage_y", "carriage_z", "nozzle"):
            actual = self.components.get(name)
            expected = next(c for c in reference.components if c.name == name)
            if actual is None or actual.parent != expected.parent or any(actual.origin): return False
        return all(a.component == b.component and a.unit == b.unit and
                   [t.model_dump() for t in a.transforms] == [t.model_dump() for t in b.transforms]
                   for a, b in zip(self.machine.axes, reference.axes))

    def _analytic_solve(self, point, normal, tangent, current, settings, audit, rotary, broad, world):
        seeds = self.seed_states(current, settings.ik_seeds if broad else 1)
        candidates = []
        for seed in seeds:
            audit.checkpoint()
            if world:
                if angle(normal, [0, 0, 1]) > settings.orientation_tolerance: continue
                if rotary and angle(tangent, self.tool_tangent) > settings.orientation_tolerance: continue
                matrices = [(None, seed[3:])]
            else:
                if rotary:
                    # R maps part tangent to world Y, part normal to world Z.
                    rotation_matrix = np.column_stack((np.cross(tangent, normal), tangent, normal)).T
                else:
                    # Shortest world rotation aligning the current normal;
                    # yaw remains a free, quality-equivalent degree of freedom.
                    initial = Rotation.from_euler("XYZ", seed[3:], degrees=True).as_matrix()
                    a = initial @ normal; cross = np.cross(a, [0., 0, 1.]); sine = np.linalg.norm(cross)
                    if sine < 1e-10:
                        correction = np.eye(3) if a[2] > 0 else Rotation.from_rotvec([np.pi, 0, 0]).as_matrix()
                    else:
                        correction = Rotation.from_rotvec(cross/sine*np.arctan2(sine, a[2])).as_matrix()
                    rotation_matrix = correction @ initial
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    euler = Rotation.from_matrix(rotation_matrix).as_euler("XYZ", degrees=True)
                # Both Euler branches and all legal full-turn windings.
                branches = [euler, np.array([euler[0]+180, 180-euler[1], euler[2]+180])]
                matrices = []
                for branch in branches:
                    windings = [range(int(np.ceil((lo-v)/360-1e-9)), int(np.floor((hi-v)/360+1e-9))+1)
                                for v, lo, hi in zip(branch, self.minimum[3:], self.maximum[3:])]
                    for winding in itertools.product(*windings):
                        matrices.append((rotation_matrix, branch+360*np.array(winding)))
            for matrix, angles in matrices:
                q = np.r_[(point if world else matrix @ point)-np.asarray(self.machine.tcp), angles]
                if np.any(q < self.minimum-1e-7) or np.any(q > self.maximum+1e-7): continue
                q = np.clip(q, self.minimum, self.maximum)
                if not broad and np.any(np.abs(q[3:]-np.asarray(current)[3:]) > 180+1e-6):
                    # A wrapped equivalent endpoint is not a continuous local
                    # continuation. Let contour lookahead choose its starting
                    # winding before deposition, or request an explicit route.
                    continue
                if any(np.linalg.norm(q-c.pose.q) < 1e-5 for c in candidates): continue
                pose = self.forward(q)
                bed = np.eye(4) if world else pose.frames[self.machine.bed]
                error = float(np.linalg.norm(pose.tip-transform_points(bed, point)))
                normal_error = angle(pose.up, bed[:3, :3] @ normal)
                tangent_error = angle(self.tool_tangent, bed[:3, :3] @ tangent) if rotary else 0.
                if error > settings.position_tolerance or max(normal_error, tangent_error) > settings.orientation_tolerance: continue
                score = pose_quality(self, pose, transform_points(bed, point), current)
                candidates.append(Candidate(pose, score, error, normal_error, tangent_error, rotary))
                audit.emit("ik_candidate", "Exact Cartesian/rotary-bed pose", level="DEBUG",
                           data={"feasible": True, "solver": "analytic", "position_error": error, "orientation_error": normal_error, "tangent_error": tangent_error, "rotary": rotary, "score": score},
                           math={"q": q, "R_bed": bed[:3, :3], "target": point, "TCP": pose.tip,
                                 "equations": "R*n=Z; rotary: R*t=Y; XYZ=R*p-TCP; enumerate both XYZ Euler branches and legal 360-degree windings"})
        return sorted(candidates, key=lambda c: c.score)

    def part_poses(self, joints):
        """Batched rigid FK in the bed frame; custom chains use forward()."""
        joints = np.asarray(joints, dtype=float)
        if joints.ndim != 2 or joints.shape[1] != len(self.home) or not np.isfinite(joints).all():
            raise ValueError("Invalid joint vectors")
        if getattr(self,'wrist_sequence',None):
            head=Rotation.from_euler(self.wrist_sequence,joints[:,6:9],degrees=True)
            tips=joints[:,:3]+head.apply(np.broadcast_to(self.machine.tcp,(len(joints),3)))
            ups=head.apply(np.broadcast_to([0.,0.,1.],(len(joints),3)))
            bed=Rotation.from_euler('XYZ',joints[:,3:6],degrees=True).inv()
            points, normals = bed.apply(tips), bed.apply(ups)
            # Pure yaw mathematically preserves Z. Quaternion roundoff must
            # not turn a flat bead into a microscopically tilted one.
            head_tilts = [6+i for i, axis in enumerate(self.wrist_sequence) if axis != "Z"]
            upright = np.all(joints[:, [3, 4, *head_tilts]] == 0, axis=1)
            points[upright, 2] = joints[upright, 2]+self.machine.tcp[2]
            normals[upright] = [0., 0., 1.]
            return points, normals
        if not self.analytic_cartesian:
            return self.generic_ik.part_poses(joints)
        tips = joints[:, :3]+self.machine.tcp
        a, b, c = np.deg2rad(joints[:, 3:]).T
        ca, cb, cc = np.cos(a), np.cos(b), np.cos(c)
        sa, sb, sc = np.sin(a), np.sin(b), np.sin(c)
        # R_bed = Rx(A) Ry(B) Rz(C). Its transpose preserves Z exactly
        # under pure yaw, which also preserves horizontal support certificates.
        x0 = tips[:, 0]
        y0 = ca*tips[:, 1]+sa*tips[:, 2]
        z0 = -sa*tips[:, 1]+ca*tips[:, 2]
        x1 = cb*x0-sb*z0
        z1 = sb*x0+cb*z0
        points = np.column_stack((cc*x1+sc*y0, -sc*x1+cc*y0, z1))
        normals = np.column_stack((-cc*sb*ca+sc*sa, sc*sb*ca+cc*sa, cb*ca))
        return points, normals

    def forward(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != self.home.shape or not np.isfinite(q).all():
            raise ValueError("Invalid joint vector")
        key = q.tobytes()
        cached = self._forward_cache.get(key)
        if cached is not None:
            self._forward_cache.move_to_end(key)
            return cached
        if getattr(self,'analytic_cartesian',False) or getattr(self,'wrist_sequence',None):
            # This topology was proven by _is_cartesian_bed(). Evaluate its
            # rigid transforms directly, including additional static children.
            a,b,c=np.deg2rad(q[3:6]);ca,cb,cc=np.cos([a,b,c]);sa,sb,sc=np.sin([a,b,c])
            bed=np.eye(4)
            bed[:3,:3]=[[cb*cc,-cb*sc,sb],
                        [ca*sc+sa*sb*cc,ca*cc-sa*sb*sc,-sa*cb],
                        [sa*sc-ca*sb*cc,sa*cc+ca*sb*sc,ca*cb]]
            frames={'world':np.eye(4),'bed':bed,'carriage_x':translation([q[0],0,0]),
                    'carriage_y':translation([q[0],q[1],0]),'carriage_z':translation(q[:3]),
                    'nozzle':translation(q[:3])}
            if getattr(self,'wrist_sequence',None):
                head=translation(q[:3]);head[:3,:3]=Rotation.from_euler(self.wrist_sequence,q[6:9],degrees=True).as_matrix()
                frames['arm']=head;frames['nozzle']=head
            def resolve_static(name):
                if name not in frames:
                    component=self.components[name]
                    frames[name]=resolve_static(component.parent)@translation(component.origin)
                return frames[name]
            for name in self.components:resolve_static(name)
            tool=frames['nozzle']
            pose=Pose(q.copy(),frames,tool[:3,3]+tool[:3,:3]@self.machine.tcp,tool[:3,2].copy())
            for array in [pose.q,pose.tip,pose.up,*frames.values()]:array.flags.writeable=False
            self._forward_cache[key]=pose
            if len(self._forward_cache)>128:self._forward_cache.popitem(last=False)
            return pose
        local = {c.name: translation(c.origin) for c in self.machine.components}
        for index, (value, axis) in enumerate(zip(q, self.machine.axes)):
            matrix = local[axis.component]
            for piece in self.operations_at(index, value):
                matrix = matrix @ piece
            local[axis.component] = matrix
        frames = {"world": np.eye(4)}
        def resolve(name):
            if name not in frames:
                frames[name] = resolve(self.components[name].parent) @ local[name]
            return frames[name]
        for name in local:
            resolve(name)
        tool = frames[self.machine.tool]
        pose = Pose(q.copy(), frames, transform_points(tool, self.machine.tcp), unit(tool[:3, :3] @ self.machine.tool_up))
        # Poses are immutable snapshots inside the planner. Reuse endpoints
        # between IK, interpolation and sweeps instead of recomputing frames.
        for array in [pose.q, pose.tip, pose.up, *frames.values()]: array.flags.writeable = False
        self._forward_cache[key] = pose
        if len(self._forward_cache) > 128: self._forward_cache.popitem(last=False)
        return pose

    def operations_at(self, index, value):
        return self._cached_operations(index, pack('=d', value))

    def _evaluate_operations(self, index, bits):
        """Evaluate immutable primitive transforms at a bit-identical joint coordinate."""
        axis = self.machine.axes[index]
        value, = unpack('=d', bits)
        pieces = []
        for j, (transform, vectors, amount) in enumerate(self.compiled[index]):
            try:
                vector = [f(value) for f in vectors]
                if transform.kind == 'rotate' and not any(vector):
                    raise PlanningError('ROTATION_AXIS_ZERO',
                        f'Axis {axis.name}, operation {j+1}: rotation around nothing is not permitted. Set a nonzero rotation direction (X, Y or Z).',
                        axis=axis.name, operation=j+1, q=value)
                piece = translation(vector) if transform.kind == 'translate' else rotation(vector, amount(value), transform.origin)
            except (ValueError, OverflowError, ZeroDivisionError) as exc:
                raise PlanningError('TRANSFORM_DOMAIN', f'Axis {axis.name}, operation {j+1}, q={value:g}: {exc}',
                                    axis=axis.name, component=axis.component, operation=transform.model_dump(), q=value) from exc
            piece.flags.writeable = False
            pieces.append(piece)
        return tuple(pieces)

    def joint_durations(self, before, after, fallback_speed=40):
        # Simultaneous joints finish when the slowest does; independent staged
        # transforms sum at the route level. Missing time data uses move count
        # for ranking, and a documented conservative default for G93 timing.
        times = []
        for old, new, axis in zip(before, after, self.machine.axes):
            distance = abs(new-old)
            if distance < 1e-7:
                times.append(0.0)
                continue
            velocity = axis.speed or fallback_speed
            duration = distance/velocity
            if axis.acceleration:
                a = axis.acceleration
                duration = 2*np.sqrt(distance/a) if distance < velocity*velocity/a else distance/velocity+velocity/a
            times.append(float(duration+axis.setup_seconds))
        return times

    def duration(self, before, after, fallback_speed=40):
        return max(self.joint_durations(before, after, fallback_speed), default=0.0)

    def time_score(self, before, after):
        changed = abs(np.asarray(after)-before) > 1e-4
        if all(axis.speed is not None for axis, active in zip(self.machine.axes, changed) if active):
            return self.duration(before, after)
        return float(np.count_nonzero(changed))

    def seed_states(self, current, count):
        seeds = [np.clip(current, self.minimum+1e-8, self.maximum-1e-8)]
        # Unwinding alternatives must be considered before spending the seed
        # budget on the first rotary axis. This matters on successive loops.
        for i in np.flatnonzero(self.rotary):
            for target in (current[i]-360, current[i]+360):
                if self.minimum[i]+1e-6 < target < self.maximum[i]-1e-6:
                    q = np.array(current, copy=True); q[i] = target; seeds.append(q)
        seeds.append(self.home.copy())
        # Put the head translation seed near its current state, varying rotary
        # alternatives first. This covers ±90° side-build routes explicitly.
        for target in (0, -90, 90, -180, 180):
            for i in np.flatnonzero(self.rotary):
                if self.minimum[i] < target < self.maximum[i] and abs(target-current[i]) > 1:
                    q = np.array(current, copy=True); q[i] = target
                    seeds.append(q)
        # Fixed seed guarantees reproducible bounded multistart search.
        random = np.random.default_rng(307)
        while len(seeds) < count:
            q = np.array(current, copy=True)
            q[self.rotary] = random.uniform(self.minimum[self.rotary], self.maximum[self.rotary])
            seeds.append(q)
        return seeds[:count]

    def affine_seed_candidates(self, point, normal, tangent, current, settings, audit, rotary):
        """Propose nominal poses from declared axes before full nonlinear IK."""
        normal = unit(normal)
        tangent = np.asarray(tangent)-normal*np.dot(tangent, normal)
        if np.linalg.norm(tangent) <= 1e-10:
            return
        tangent = unit(tangent)
        for seed in self.seed_states(current, settings.ik_seeds):
            audit.checkpoint()
            candidate = self.generic_ik.rotary_orientation_continuation(
                point, normal, tangent, seed, settings, rotary=rotary)
            if candidate is None or candidate.position_error > 1e-7:
                continue
            if rotary and not np.any(np.abs(candidate.pose.q-current)[self.rotary] > 1e-7):
                continue
            target = transform_points(candidate.pose.frames[self.machine.bed], point)
            candidate.score = pose_quality(self, candidate.pose, target, current)
            yield candidate

    def solve(self, point, normal, tangent, current, settings, audit, rotary=False, broad=False, world=False, force_numeric=False):
        point, normal = np.asarray(point), unit(normal)
        tangent = np.asarray(tangent)-normal*np.dot(tangent, normal)
        if np.linalg.norm(tangent) < 1e-10:
            helper = [1., 0, 0] if abs(normal[0]) < .8 else [0., 1, 0]
            tangent = np.cross(normal, helper)
        tangent = unit(tangent)
        stop_at_geometric_solution = settings.fast_slicing and not force_numeric
        # An identical inverse problem has the same feasible endpoints and
        # physical quality score. Cache only bit-identical inputs, *never*
        # proximity-quantized poses, and clone mutable Candidate wrappers so
        # later collision / clearance decisions cannot poison the cache.
        problem_key = (np.asarray(point,dtype=np.float64).tobytes(),
                       np.asarray(normal,dtype=np.float64).tobytes(),
                       np.asarray(tangent,dtype=np.float64).tobytes(),
                       np.asarray(current,dtype=np.float64).tobytes(),
                       bool(rotary), bool(world), bool(stop_at_geometric_solution),
                       int(settings.ik_evaluations), float(settings.position_tolerance),
                       float(settings.orientation_tolerance))
        cache_key = (problem_key, bool(broad), bool(force_numeric), int(settings.ik_seeds))
        audit.checkpoint()
        cached = self._solve_cache.get(cache_key)
        if cached is not None:
            self._solve_cache.move_to_end(cache_key)
            return [replace(c) for c in cached]

        def remember(found):
            self._solve_cache[cache_key] = [replace(c) for c in found]
            if len(self._solve_cache) > 128:
                self._solve_cache.popitem(last=False)
            return found

        if getattr(self,'wrist_sequence',None) and not force_numeric:
            from .wrist import solve_wrist
            exact=solve_wrist(self,point,normal,tangent,current,settings,audit,rotary,broad,world)
            if exact:return remember(exact)
        if self.analytic_cartesian and not force_numeric:
            return remember(self._analytic_solve(point, normal, tangent, current, settings, audit, rotary, broad, world))
        # Derive exact affine-translation continuation from the declared
        # transforms; do not require a stock XYZ or a specific wrist layout.
        # Broader searches intentionally stay available when a local endpoint
        # is obstructed, insufficiently supported, or not optimal for routing.
        if not force_numeric and not broad:
            # Curved contour intent is a machine-motion preference, not merely
            # an endpoint orientation tolerance. An affine-only early return
            # can satisfy a *single* endpoint while freezing the rotary axes
            # over the entire wall (observed when short chords each turn by
            # less than the permitted angular error). Prefer a locally solved
            # rotary continuation, using the declared transform graph, before
            # considering the held-posture translation. This does not forbid
            # the latter: it remains available if a rotating route is absent
            # or is subsequently rejected by the planner's physical checks.
            rotated = None
            if rotary:
                if angle(self.forward(current).up, [0.,0.,1.]) <= 1e-5:
                    rotated = self.generic_ik.rotary_orientation_continuation(
                        point, normal, tangent, current, settings, world,
                        rotary=True, upright=True)
                    if rotated is not None and np.any(
                            np.abs(rotated.pose.q-current)[self.rotary] > 1e-7):
                        return remember([rotated])
                rotated = self.generic_ik.rotary_orientation_continuation(
                    point, normal, tangent, current, settings, world, rotary=True)
                if rotated is not None and np.any(
                        np.abs(rotated.pose.q-current)[self.rotary] > 1e-7):
                    return remember([rotated])
            affine = self.generic_ik.affine_continuation(
                point, normal, tangent, current, settings, rotary, world)
            if affine is not None:
                return remember([affine])
            if rotated is not None:
                return remember([rotated])
            # Conventional contours still benefit from the general local
            # orientation continuation when the held translation is invalid.
            if not rotary:
                aligned = self.generic_ik.rotary_orientation_continuation(
                    point, normal, tangent, current, settings, world, rotary=False)
                if aligned is not None:
                    return remember([aligned])
        candidates = []
        count = settings.ik_seeds if broad else 1
        # Derive variable influence from the actual tool/bed ancestry rather
        # than a fixed XYZ/ABC/wrist axis index.  Joints outside this ancestry
        # retain their seed value (they can still affect collision clearance).
        influencing = self.generic_ik.active_indices(world)
        target = (point, normal, tangent, current, rotary, world, stop_at_geometric_solution)
        seeds = list(enumerate(self.seed_states(current, count)))
        if broad and problem_key in self._narrow_seed_cache:
            prior = self._narrow_seed_cache[problem_key]
            self._narrow_seed_cache.move_to_end(problem_key)
            if prior is not None:
                candidates.append(replace(prior))
            # The broad search starts from the same clipped current state.
            # Its remaining seeds and physical checks still run normally.
            seeds = seeds[1:]
            audit.emit("ik_seed_reuse", "Reused the identical completed narrow numerical seed",
                       level="DEBUG", data={"seed": 0, "feasible": prior is not None})
        solved = self._solve_parallel(seeds, influencing, target, settings, audit) if len(seeds) > 1 else None
        if solved is None:
            solved = (self._solve_seed(i, q, influencing, target, settings, audit) for i, q in seeds)
        for candidate in solved:
            if not broad:
                self._narrow_seed_cache[problem_key] = replace(candidate) if candidate is not None else None
                self._narrow_seed_cache.move_to_end(problem_key)
                if len(self._narrow_seed_cache) > 128:
                    self._narrow_seed_cache.popitem(last=False)
            if candidate is not None and not any(
                    np.linalg.norm(candidate.pose.q-c.pose.q) < 1e-3 for c in candidates):
                candidates.append(candidate)
        return remember(sorted(candidates, key=lambda c: c.score))

    def _solve_parallel(self, seeds, influencing, target, settings, audit):
        if self.numeric_worker_capacity is None or not hasattr(audit, "pause"):
            return None
        workers = min(len(seeds), self.numeric_worker_capacity())
        if workers < 2 or len(influencing) == 0:
            return None
        if self._numeric_pool is None:
            from .parallel_ik import SeedPool
            try:
                self._numeric_pool = SeedPool(self.machine, workers)
            except (OSError, RuntimeError) as exc:
                self.numeric_worker_capacity = None
                audit.emit("parallel_ik_fallback", "Numerical seed workers could not start; continuing on the owner",
                           level="DEBUG", data={"error": type(exc).__name__})
            # Warm the spawn workers without charging this solve's deadline
            # for their imports. The first request takes the serial path.
            return None
        candidates = self._numeric_pool.solve(seeds, influencing, target, settings, audit)
        if candidates is not None:
            for candidate in candidates:
                if candidate is not None:
                    candidate.pose = self.forward(candidate.pose.q)
        return candidates

    def close_numeric_workers(self):
        if self._numeric_pool is not None:
            self._numeric_pool.close()
            self._numeric_pool = None
        self.numeric_worker_capacity = None

    def _solve_seed(self, seed_index, seed, influencing, target, settings, audit):
        point, normal, tangent, current, rotary, world, stop_at_geometric_solution = target
        audit.checkpoint()
        evaluations = 0
        last_numeric = {"x": None, "result": None}

        def full_joints(x):
            q = np.array(seed, copy=True)
            q[influencing] = x
            return q

        def fast_evaluation(x):
            key = np.asarray(x, dtype=float).tobytes()
            if last_numeric["x"] != key:
                last_numeric["x"] = key
                last_numeric["result"] = self.generic_ik.calculate(
                    full_joints(x), point, normal, tangent, current,
                    rotary=rotary, world=world, derivatives=True)
            return last_numeric["result"]

        def jacobian(x):
            return fast_evaluation(x)[1][:, influencing]

        def residual(x):
            q = full_joints(x)
            nonlocal evaluations
            if evaluations % 10 == 0:
                audit.checkpoint()
            result, _, geometry = fast_evaluation(x)
            target = geometry["target_world"]
            up = geometry["normal_world"]
            tip = geometry["tcp_world"]
            actual_up = geometry["tool_up_world"]
            bed = geometry["bed_part_to_world"]
            evaluations += 1
            diagnostic = {"q": q, "residual": result, "target_world": target,
                          "tcp_world": tip, "tool_up_world": actual_up,
                          "normal_world": up, "position_error_world": tip-target,
                          "point_part": point if not world else None,
                          "normal_part": normal if not world else None,
                          "tangent_part": tangent if not world else None,
                          "bed_part_to_world": bed if not world else None,
                          "seed_index": seed_index, "iteration": evaluations,
                          "rotary": bool(rotary),
                          "axis_names": self._axis_names,
                          "current_q": current,
                          "axis_limits": self._axis_limits,
                          "tangent_world": geometry["tangent_world"],
                          "tool_tangent_world": geometry["tool_tangent_world"],
                          "weighted_position_residual": result[:3],
                          "weighted_normal_residual": result[3:6],
                          "weighted_tangent_residual": result[6:9] if rotary else None,
                          "weighted_joint_regularizer": result[9:] if rotary else result[6:],
                          "sum_of_squared_residuals": float(np.dot(result,result)),
                          "scipy_half_squared_cost": float(np.dot(result,result))*.5}
            if hasattr(audit, 'record_solver_evaluation'):
                audit.record_solver_evaluation(diagnostic)
            if settings.log_solver_iterations or (settings.record_state and settings.state_solver_iterations):
                values = {**diagnostic, "target": target, "TCP": tip,
                          "tool_up": actual_up, "target_up": up}
                if settings.log_solver_iterations:
                    values["frames"] = self.forward(q).frames
                audit.emit("ik_iteration", "Inverse kinematics residual", level="DEBUG", math=values)
            if (stop_at_geometric_solution and len(influencing)
                    and np.max(np.abs(result[:9 if rotary else 6])) <= 4e-8):
                # Position residuals are scaled by 10, normal components
                # by 10 and tangent components by 4. This first solution
                # already resolves the geometry to numerical precision.
                # Let the full optimizer remain available if subsequent
                # checks need a different point along the joint nullspace.
                raise _GeometricConvergence(q)
            return result
        if len(influencing):
            initial = np.clip(seed[influencing], self.minimum[influencing]+1e-8,
                              self.maximum[influencing]-1e-8)
            # Supply the machine-derived Jacobian directly. Its columns
            # account for the full ordered transforms and parent chains.
            try:
                result = least_squares(residual, initial,
                                       jac=jacobian,
                                       bounds=(self.minimum[influencing], self.maximum[influencing]),
                                       max_nfev=settings.ik_evaluations, x_scale="jac",
                                       ftol=1e-8, xtol=1e-8, gtol=1e-8)
                q_solution = full_joints(result.x)
            except _GeometricConvergence as converged:
                q_solution = converged.joints
                x = q_solution[influencing]
                result = SimpleNamespace(x=x, fun=fast_evaluation(x)[0], success=True,
                                         message="Geometric residual converged")
            jacobian_full = fast_evaluation(result.x)[1]
        else:
            # No joint affects the geometric target. Keep all seed joints
            # as-is and assess physical feasibility without an optimizer.
            q_solution = np.array(seed, copy=True)
            residual(q_solution[:0])
            result = SimpleNamespace(x=np.empty(0), fun=last_numeric["result"][0],
                                     success=True, message="No influencing joints")
            jacobian_full = last_numeric["result"][1]
        pose = self.forward(q_solution)
        bed = np.eye(4) if world else pose.frames[self.machine.bed]
        target = transform_points(bed, point)
        if hasattr(audit, 'record_solver_result'):
            audit.record_solver_result({"q": q_solution, "jacobian": jacobian_full,
                                    "residual": result.fun, "target_world": target,
                                    "tcp_world": pose.tip, "tool_up_world": pose.up,
                                    "normal_world": bed[:3, :3] @ normal,
                                    "seed_index": seed_index,
                                    "point_part": point if not world else None,
                                    "normal_part": normal if not world else None,
                                    "solver_success": bool(result.success),
                                    "solver_message": str(result.message)})
        position_error = float(np.linalg.norm(pose.tip-target))
        orientation_error = angle(pose.up, bed[:3, :3] @ normal)
        tangent_error = angle(pose.frames[self.machine.tool][:3, :3] @ self.tool_tangent, bed[:3, :3] @ tangent) if rotary else 0.0
        score = pose_quality(self, pose, target, current)
        feasible = position_error <= settings.position_tolerance and orientation_error <= settings.orientation_tolerance and (not rotary or tangent_error <= settings.orientation_tolerance)
        audit.emit("ik_candidate", "Reachable pose" if feasible else "Pose rejected by geometric constraints", level="DEBUG", data={"feasible": feasible, "seed": seed_index, "position_error": position_error, "orientation_error": orientation_error, "tangent_error": tangent_error, "score": score, "rotary": rotary}, math={"q": q_solution, "target": target, "TCP": pose.tip, "frames": pose.frames, "quality_order": QUALITY_ORDER, "fidelity_is_feasibility_constraint": True})
        if feasible:
            return Candidate(pose, score, position_error, orientation_error, tangent_error, rotary)
        return None

    def check_limits(self, q):
        if np.any(q < self.minimum-1e-7) or np.any(q > self.maximum+1e-7):
            raise PlanningError("JOINT_LIMIT", "Motion violates configured joint limits", joints=q)
