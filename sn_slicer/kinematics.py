from __future__ import annotations

from .performance import timed

from dataclasses import dataclass, replace
from functools import lru_cache
import itertools
import ast
import math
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


def _rotate_vec_axis(axis, c, s, vx, vy, vz):
    if axis == 'X':
        return vx, c*vy - s*vz, s*vy + c*vz
    if axis == 'Y':
        return c*vx + s*vz, vy, -s*vx + c*vz
    return c*vx - s*vy, s*vx + c*vy, vz


def _make_euler_pair_applier(sequence, inverse=False):
    """Build a direct trig applier for any 3-axis scipy Euler sequence.

    Uppercase sequences follow scipy's intrinsic convention (R = R0 R1 R2);
    lowercase sequences follow its extrinsic convention (R = R2 R1 R0).
    """
    intrinsic = sequence.isupper()
    axes = sequence.upper()
    order = (0, 1, 2) if intrinsic else (2, 1, 0)
    seq_idx = order if inverse else tuple(reversed(order))
    steps = tuple((axes[i], i) for i in seq_idx)
    sign = -1.0 if inverse else 1.0

    def apply_pair(cs, ss, ax, ay, az, bx, by, bz):
        for axis, idx in steps:
            c = cs[idx]
            s = ss[idx] * sign
            ax, ay, az = _rotate_vec_axis(axis, c, s, ax, ay, az)
            bx, by, bz = _rotate_vec_axis(axis, c, s, bx, by, bz)
        return ax, ay, az, bx, by, bz

    return apply_pair


def _make_euler_matrix_fn(sequence):
    """Build a direct trig 3x3 rotation matrix builder for any 3-axis scipy Euler sequence."""
    intrinsic = sequence.isupper()
    axes = tuple(ord(c) - ord('x') for c in sequence.lower())
    deg2rad = math.pi / 180.0

    def rot_mat(a, b, c):
        out = None
        for ax, ang in zip(axes, (a, b, c)):
            r = ang * deg2rad
            co, si = math.cos(r), math.sin(r)
            if ax == 0:
                m00, m01, m02, m10, m11, m12, m20, m21, m22 = 1., 0., 0., 0., co, -si, 0., si, co
            elif ax == 1:
                m00, m01, m02, m10, m11, m12, m20, m21, m22 = co, 0., si, 0., 1., 0., -si, 0., co
            else:
                m00, m01, m02, m10, m11, m12, m20, m21, m22 = co, -si, 0., si, co, 0., 0., 0., 1.
            if out is None:
                out = (m00, m01, m02, m10, m11, m12, m20, m21, m22)
            elif intrinsic:
                a00, a01, a02, a10, a11, a12, a20, a21, a22 = out
                out = (
                    a00*m00+a01*m10+a02*m20, a00*m01+a01*m11+a02*m21, a00*m02+a01*m12+a02*m22,
                    a10*m00+a11*m10+a12*m20, a10*m01+a11*m11+a12*m21, a10*m02+a11*m12+a12*m22,
                    a20*m00+a21*m10+a22*m20, a20*m01+a21*m11+a22*m21, a20*m02+a21*m12+a22*m22,
                )
            else:
                b00, b01, b02, b10, b11, b12, b20, b21, b22 = out
                out = (
                    m00*b00+m01*b10+m02*b20, m00*b01+m01*b11+m02*b21, m00*b02+m01*b12+m02*b22,
                    m10*b00+m11*b10+m12*b20, m10*b01+m11*b11+m12*b21, m10*b02+m11*b12+m12*b22,
                    m20*b00+m21*b10+m22*b20, m20*b01+m21*b11+m22*b21, m20*b02+m21*b12+m22*b22,
                )
        arr = np.array(((out[0], out[1], out[2]), (out[3], out[4], out[5]), (out[6], out[7], out[8])), dtype=float)
        arr.flags.writeable = False
        return arr

    return rot_mat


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
        # Compile the actual component DAG and invariant local origins once.
        # Axis operation order remains exactly the order declared by the user.
        self._origins = {c.name: translation(c.origin) for c in machine.components}
        self._component_axes = {c.name: [] for c in machine.components}
        for i, axis in enumerate(machine.axes):
            self._component_axes[axis.component].append(i)
        order, visited = [], set()
        def visit(name):
            if name == 'world' or name in visited:
                return
            visit(self.components[name].parent)
            visited.add(name)
            order.append(name)
        for c in machine.components:
            visit(c.name)
        self._frame_plan = tuple((name, self.components[name].parent,
                                  self._origins[name], tuple(self._component_axes[name]),
                                  not any(self.components[name].origin)) for name in order)
        self._tcp = np.asarray(machine.tcp, dtype=float)
        self._tool_up = np.asarray(machine.tool_up, dtype=float)
        self._world = np.eye(4)
        self._world.flags.writeable = False
        for origin in self._origins.values(): origin.flags.writeable = False
        self._cached_bed_frame = lru_cache(maxsize=16384)(self._bed_frame)
        self._cached_head_rotation = lru_cache(maxsize=8192)(self._head_rotation)
        self._cached_cartesian_windings = lru_cache(maxsize=1024)(self._cartesian_windings)
        self._axis_limits = np.column_stack((self.minimum, self.maximum))
        self._lower_tol = self.minimum-1e-7
        self._upper_tol = self.maximum+1e-7
        self._seed_lower = self.minimum+1e-8
        self._seed_upper = self.maximum-1e-8
        self._unwind_lower = self.minimum+1e-6
        self._unwind_upper = self.maximum-1e-6
        self._rotary_indices = tuple(np.flatnonzero(self.rotary))
        self._rotary_lower = self.minimum[self.rotary]
        self._rotary_upper = self.maximum[self.rotary]
        self._standard_seed_targets=tuple((i,target) for target in (0,-90,90,-180,180)
                                          for i in self._rotary_indices
                                          if self.minimum[i]<target<self.maximum[i])
        tool_up = unit(machine.tool_up)
        helper = [1., 0, 0] if abs(tool_up[0]) < .8 else [0., 1, 0]
        self.tool_tangent = unit(np.cross(tool_up, helper))
        self.compiled = []
        self._forward_cache = OrderedDict()
        self._wrist_cache = OrderedDict()
        self._solve_cache = OrderedDict()  # Exact-input memoization; machine-local.
        self._narrow_seed_cache = OrderedDict()
        self._numeric_seed_cache = OrderedDict()
        self.numeric_search_counts = {'requested_seeds':0,'reused_seeds':0,'worker_seeds':0,'owner_seeds':0}
        self.numeric_worker_capacity = None
        self._numeric_pool = None
        for axis in machine.axes:
            operations = [(t, [expression(v) for v in t.vector], expression(t.amount)) for t in axis.transforms]
            self.compiled.append(operations)
        # Recognize direct translation joints by their actual expressions,
        # independently of joint letters and machine topology.
        self._direct_translation = {}
        self._single_rotation = {}
        self._fused_pairs = {}
        for i,axis in enumerate(machine.axes):
            if len(axis.transforms)!=2:continue
            first,second=axis.transforms
            if {first.kind,second.kind}!={'translate','rotate'}:continue
            r,t=(first,second) if first.kind=='rotate' else (second,first)
            if any(any(isinstance(n,ast.Name) and n.id=='q' for n in ast.walk(ast.parse(v,mode='eval'))) for v in r.vector):continue
            try:direction=tuple(expression(v)(0.) for v in r.vector)
            except (ValueError,OverflowError,ZeroDivisionError):continue
            if any(direction):self._fused_pairs[i]=(direction,expression(r.amount),r.origin,tuple(expression(v) for v in t.vector),first.kind=='translate')
        for i,axis in enumerate(machine.axes):
            if len(axis.transforms)!=1 or axis.transforms[0].kind!='rotate':continue
            op=axis.transforms[0]
            if any(any(isinstance(n,ast.Name) and n.id=='q' for n in ast.walk(ast.parse(v,mode='eval'))) for v in op.vector):continue
            try:direction=tuple(expression(v)(0.) for v in op.vector)
            except (ValueError,OverflowError,ZeroDivisionError):continue
            if any(direction):self._single_rotation[i]=(direction,expression(op.amount),op.origin)
        for i,axis in enumerate(machine.axes):
            if len(axis.transforms)!=1 or axis.transforms[0].kind!='translate':continue
            try: spec=tuple(None if v.strip()=='q' else float(v) for v in axis.transforms[0].vector)
            except ValueError:continue
            if all(v is None or math.isfinite(v) and abs(v)<=1e9 for v in spec):self._direct_translation[i]=spec
        self._coordinate_translation={i:spec.index(None) for i,spec in self._direct_translation.items() if spec.count(None)==1 and all(v is None or v==0. for v in spec)}
        self._cached_operations = lru_cache(maxsize=2048)(self._evaluate_operations)
        self._cached_axis_product = lru_cache(maxsize=2048)(self._axis_product)
        self._cached_local_frame = lru_cache(maxsize=4096)(self._local_frame)
        # Validate expression domains across limits, rather than just at q=0.
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            self.forward(self.minimum+(self.maximum-self.minimum)*fraction)
        self.analytic_cartesian = self._is_cartesian_bed()
        self._stock_extra_frames = tuple(step for step in self._frame_plan if step[0] not in {'bed','carriage_x','carriage_y','carriage_z','nozzle'})
        self._stock_tcp_up = np.array([0.,0.,1.]);self._stock_tcp_up.flags.writeable=False
        from .wrist import detect_wrist
        self.wrist_sequence=detect_wrist(machine)
        self._head_euler_apply = None
        self._head_euler_matrix = None
        self._bed_inv_euler_apply = None
        self._wrist_head_tilts = ()
        self._tcp_tuple = (float(self._tcp[0]), float(self._tcp[1]), float(self._tcp[2]))
        if self.wrist_sequence and len(self.wrist_sequence) == 3:
            self._head_euler_apply = _make_euler_pair_applier(self.wrist_sequence, inverse=False)
            self._head_euler_matrix = _make_euler_matrix_fn(self.wrist_sequence)
            self._bed_inv_euler_apply = _make_euler_pair_applier('XYZ', inverse=True)
            self._wrist_head_tilts = tuple(6+i for i, axis in enumerate(self.wrist_sequence) if axis.upper() != "Z")
            self._wrist_upright_cols = (3, 4, *self._wrist_head_tilts)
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

    @timed('kinematics.analytic_inverse')
    def _analytic_solve(self, point, normal, tangent, current, settings, audit, rotary, broad, world):
        seeds = self.seed_states(current, settings.ik_seeds if broad else 1)
        candidates = []
        for seed_index, seed in enumerate(seeds):
            audit.checkpoint()
            # Rotary alignment in this proven topology does not depend on
            # the seed. The first iteration already checks every winding.
            if rotary and not world and seed_index: continue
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
                matrices = [(rotation_matrix, angles) for angles in self._cached_cartesian_windings(rotation_matrix.tobytes())]
            for matrix, angles in matrices:
                q = np.empty(6); q[:3] = (point if world else matrix @ point)-self._tcp; q[3:] = angles
                if np.any(q < self._lower_tol) or np.any(q > self._upper_tol): continue
                q = np.clip(q, self.minimum, self.maximum)
                if not broad and np.any(np.abs(q[3:]-np.asarray(current)[3:]) > 180+1e-6):
                    # A wrapped equivalent endpoint is not a continuous local
                    # continuation. Let contour lookahead choose its starting
                    # winding before deposition, or request an explicit route.
                    continue
                if any(np.linalg.norm(q-c.pose.q) < 1e-5 for c in candidates): continue
                pose = self.forward(q)
                bed = self._world if world else pose.frames[self.machine.bed]
                target = transform_points(bed, point)
                error = float(np.linalg.norm(pose.tip-target))
                normal_error = angle(pose.up, bed[:3, :3] @ normal)
                tangent_error = angle(self.tool_tangent, bed[:3, :3] @ tangent) if rotary else 0.
                if error > settings.position_tolerance or max(normal_error, tangent_error) > settings.orientation_tolerance: continue
                score = pose_quality(self, pose, target, current)
                candidates.append(Candidate(pose, score, error, normal_error, tangent_error, rotary))
                audit.emit("ik_candidate", "Exact Cartesian/rotary-bed pose", level="DEBUG",
                           data={"feasible": True, "solver": "analytic", "position_error": error, "orientation_error": normal_error, "tangent_error": tangent_error, "rotary": rotary, "score": score},
                           math={"q": q, "R_bed": bed[:3, :3], "target": point, "TCP": pose.tip,
                                 "equations": "R*n=Z; rotary: R*t=Y; XYZ=R*p-TCP; enumerate both XYZ Euler branches and legal 360-degree windings"})
        return sorted(candidates, key=lambda c: c.score)

    def _cartesian_windings(self,bits):
        from .wrist import _euler_base
        euler=np.asarray(_euler_base(bits,'XYZ'))
        result=[]
        for branch in (euler,np.array([euler[0]+180,180-euler[1],euler[2]+180])):
            windings=[range(math.ceil((lo-v)/360-1e-9),math.floor((hi-v)/360+1e-9)+1)
                      for v,lo,hi in zip(branch,self.minimum[3:],self.maximum[3:])]
            for winding in itertools.product(*windings):
                angles=branch+360*np.array(winding)
                angles.flags.writeable=False;result.append(angles)
        return tuple(result)

    def part_point_scalar(self, q):
        """Scalar part-space TCP position for a compiled 3-axis wrist chain."""
        d2r = 0.017453292519943295
        h0, h1, h2 = q[6]*d2r, q[7]*d2r, q[8]*d2r
        b0, b1, b2 = q[3]*d2r, q[4]*d2r, q[5]*d2r
        tx0, ty0, tz0 = self._tcp_tuple
        tx, ty, tz, _, _, _ = self._head_euler_apply(
            (math.cos(h0), math.cos(h1), math.cos(h2)),
            (math.sin(h0), math.sin(h1), math.sin(h2)),
            tx0, ty0, tz0, 0., 0., 0.)
        px, py, pz, _, _, _ = self._bed_inv_euler_apply(
            (math.cos(b0), math.cos(b1), math.cos(b2)),
            (math.sin(b0), math.sin(b1), math.sin(b2)),
            q[0]+tx, q[1]+ty, q[2]+tz, 0., 0., 0.)
        ucols = self._wrist_upright_cols
        upright = True
        for col in ucols:
            if q[col] != 0.:
                upright = False
                break
        if upright:
            pz = q[2] + tz0
        return px, py, pz

    @timed('kinematics.part_poses')
    def part_poses(self, joints):
        """Batched rigid FK in the bed frame; custom chains use forward()."""
        joints = np.asarray(joints, dtype=float)
        if joints.ndim != 2 or joints.shape[1] != len(self.home) or not np.isfinite(joints).all():
            raise ValueError("Invalid joint vectors")
        if getattr(self,'wrist_sequence',None):
            if getattr(self, '_head_euler_apply', None) is not None:
                head_apply = self._head_euler_apply
                bed_inv_apply = self._bed_inv_euler_apply
                tx0, ty0, tz0 = self._tcp_tuple
                if joints.shape[0] == 1:
                    q0, q1, q2, q3, q4, q5, q6, q7, q8 = joints[0].tolist()
                    d2r = math.pi / 180.0
                    h0, h1, h2 = q6*d2r, q7*d2r, q8*d2r
                    b0, b1, b2 = q3*d2r, q4*d2r, q5*d2r
                    tx, ty, tz, ux, uy, uz = head_apply(
                        (math.cos(h0), math.cos(h1), math.cos(h2)),
                        (math.sin(h0), math.sin(h1), math.sin(h2)),
                        tx0, ty0, tz0, 0., 0., 1.)
                    tx += q0; ty += q1; tz += q2
                    px, py, pz, nx, ny, nz = bed_inv_apply(
                        (math.cos(b0), math.cos(b1), math.cos(b2)),
                        (math.sin(b0), math.sin(b1), math.sin(b2)),
                        tx, ty, tz, ux, uy, uz)
                    q_row = (q0, q1, q2, q3, q4, q5, q6, q7, q8)
                    if all(q_row[col] == 0. for col in self._wrist_upright_cols):
                        pz = q2 + tz0
                        nx = ny = 0.; nz = 1.
                    return np.array([[px, py, pz]], dtype=float), np.array([[nx, ny, nz]], dtype=float)
                n_rows = joints.shape[0]
                hr = np.deg2rad(joints[:, 6:9])
                br = np.deg2rad(joints[:, 3:6])
                hc, hs = np.cos(hr), np.sin(hr)
                bc, bs = np.cos(br), np.sin(br)
                tx, ty, tz, ux, uy, uz = head_apply(
                    (hc[:, 0], hc[:, 1], hc[:, 2]),
                    (hs[:, 0], hs[:, 1], hs[:, 2]),
                    tx0, ty0, tz0, 0., 0., 1.)
                tx = joints[:, 0] + tx; ty = joints[:, 1] + ty; tz = joints[:, 2] + tz
                px, py, pz, nx, ny, nz = bed_inv_apply(
                    (bc[:, 0], bc[:, 1], bc[:, 2]),
                    (bs[:, 0], bs[:, 1], bs[:, 2]),
                    tx, ty, tz, ux, uy, uz)
                if np.ndim(nx) == 0:
                    nx = np.full(n_rows, nx)
                    ny = np.full(n_rows, ny)
                    nz = np.full(n_rows, nz)
                points = np.column_stack((px, py, pz))
                normals = np.column_stack((nx, ny, nz))
                upright = np.all(joints[:, self._wrist_upright_cols] == 0, axis=1)
                if upright.any():
                    points[upright, 2] = joints[upright, 2] + tz0
                    normals[upright] = (0., 0., 1.)
                return points, normals
            head=Rotation.from_euler(self.wrist_sequence,joints[:,6:9],degrees=True)
            tips=joints[:,:3]+head.apply(self._tcp)
            ups=head.apply(np.array([0.,0.,1.]))
            bed=Rotation.from_euler('XYZ',joints[:,3:6],degrees=True).inv()
            points, normals = bed.apply(tips), bed.apply(ups)
            # Pure yaw mathematically preserves Z. Quaternion roundoff must
            # not turn a flat bead into a microscopically tilted one.
            head_tilts = [6+i for i, axis in enumerate(self.wrist_sequence) if axis != "Z"]
            upright = np.all(joints[:, [3, 4, *head_tilts]] == 0, axis=1)
            points[upright, 2] = joints[upright, 2]+self._tcp[2]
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

    @timed('kinematics.forward')
    def forward(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != self.home.shape:
            raise ValueError("Invalid joint vector")
        key = q.tobytes()
        cached = self._forward_cache.get(key)
        if cached is not None:
            self._forward_cache.move_to_end(key)
            return cached
        if not np.isfinite(q).all():
            raise ValueError("Invalid joint vector")
        if getattr(self,'analytic_cartesian',False) or getattr(self,'wrist_sequence',None):
            # This topology was proven by _is_cartesian_bed(). Evaluate its
            # rigid transforms directly, including additional static children.
            bed=self._cached_bed_frame(key[24:48])
            x,y,z=q[:3]
            cx=self._world.copy();cx[0,3]=x
            cy=cx.copy();cy[1,3]=y
            cz=cy.copy();cz[2,3]=z
            frames={'world':self._world,'bed':bed,'carriage_x':cx,
                    'carriage_y':cy,'carriage_z':cz,'nozzle':cz}
            if getattr(self,'wrist_sequence',None):
                head=cz.copy();head[:3,:3]=self._cached_head_rotation(key[48:72])
                frames['arm']=head;frames['nozzle']=head
            extras=self._stock_extra_frames
            # Stock Cartesian machines may also have a static component named arm.
            for name,parent,origin,axes,zero_origin in extras:
                if name not in frames:
                    frames[name]=frames[parent] if zero_origin else frames[parent]@origin
            tool=frames['nozzle']
            if getattr(self,'wrist_sequence',None):
                tip=tool[:3,3]+tool[:3,:3]@self._tcp;up=tool[:3,2].copy()
            else:
                tip=q[:3]+self._tcp;up=self._stock_tcp_up
            pose=Pose(q.copy(),frames,tip,up)
            for array in [pose.q,pose.tip,pose.up,*frames.values()]:array.flags.writeable=False
            self._forward_cache[key]=pose
            if len(self._forward_cache)>1024:self._forward_cache.popitem(last=False)
            return pose
        frames = {"world": self._world}
        for name,parent,origin,axes,zero_origin in self._frame_plan:
            matrix = frames[parent]
            if axes and matrix is self._world:
                matrix = self._cached_local_frame(name, tuple(pack('=d',q[i]) for i in axes))
            elif axes:
                if not zero_origin: matrix=matrix@origin
                for index in axes:
                    column=self._coordinate_translation.get(index);value=q[index]
                    if column is not None and abs(value)<=1e9:
                        # T'=T+[R e_j] q, R'=R. No translation matrix
                        # allocation or 4x4 matrix multiplication is needed.
                        next_matrix=matrix.copy()
                        next_matrix[:3,3]+=matrix[:3,column]*value
                        matrix=next_matrix
                    else:matrix=matrix@self._cached_axis_product(index,pack('=d',value))
            elif not zero_origin:
                matrix = origin if matrix is self._world else matrix @ origin
            frames[name] = matrix
        tool = frames[self.machine.tool]
        pose = Pose(q.copy(), frames, transform_points(tool, self._tcp), unit(tool[:3, :3] @ self._tool_up))
        # Poses are immutable snapshots inside the planner. Reuse endpoints
        # between IK, interpolation and sweeps instead of recomputing frames.
        for array in [pose.q, pose.tip, pose.up, *frames.values()]: array.flags.writeable = False
        self._forward_cache[key] = pose
        if len(self._forward_cache) > 1024: self._forward_cache.popitem(last=False)
        return pose

    def _bed_frame(self, bits):
        a,b,c=map(math.radians,unpack('=3d',bits))
        ca,cb,cc=math.cos(a),math.cos(b),math.cos(c)
        sa,sb,sc=math.sin(a),math.sin(b),math.sin(c)
        bed=self._world.copy()
        bed[:3,:3]=[[cb*cc,-cb*sc,sb],
                    [ca*sc+sa*sb*cc,ca*cc-sa*sb*sc,-sa*cb],
                    [sa*sc-ca*sb*cc,sa*cc+ca*sb*sc,ca*cb]]
        bed.flags.writeable=False
        return bed

    def _head_rotation(self,bits):
        angles=unpack('=3d',bits)
        fn=getattr(self,'_head_euler_matrix',None)
        if fn is not None:
            return fn(angles[0],angles[1],angles[2])
        result=Rotation.from_euler(self.wrist_sequence,angles,degrees=True).as_matrix()
        result.flags.writeable=False
        return result

    def _local_frame(self,name,bits):
        local=self._world if not any(self.components[name].origin) else self._origins[name]
        for index,value in zip(self._component_axes[name],bits):
            piece=self._cached_axis_product(index,value)
            local=piece if local is self._world else local@piece
        local.flags.writeable=False
        return local

    def _axis_product(self, index, bits):
        spec=self._direct_translation.get(index)
        if spec is not None:
            value,=unpack('=d',bits)
            if math.isfinite(value) and abs(value)<=1e9:
                result=translation([value if x is None else x for x in spec]);result.flags.writeable=False;return result
        spec=self._single_rotation.get(index)
        if spec is not None:
            direction,amount,origin=spec;value,=unpack('=d',bits)
            try:
                result=rotation(direction,amount(value),origin)
            except (ValueError,OverflowError,ZeroDivisionError):
                # Use the full evaluator to retain domain error diagnostics.
                pass
            else:result.flags.writeable=False;return result
        spec=self._fused_pairs.get(index)
        if spec is not None:
            direction,amount,origin,vector,translation_first=spec;value,=unpack('=d',bits)
            try:
                if translation_first:
                    displacement=np.array([f(value) for f in vector]);result=rotation(direction,amount(value),origin)
                    result[:3,3]+=displacement
                else:
                    result=rotation(direction,amount(value),origin);displacement=np.array([f(value) for f in vector])
                    result[:3,3]+=result[:3,:3]@displacement
            except (ValueError,OverflowError,ZeroDivisionError):pass
            else:result.flags.writeable=False;return result
        pieces = self._cached_operations(index, bits)
        if not pieces:
            return self._world
        result = pieces[0]
        for piece in pieces[1:]:
            result = result @ piece
        result.flags.writeable = False
        return result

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
        seeds = [np.clip(current, self._seed_lower, self._seed_upper)]
        if count <= 1: return seeds[:count]
        # Unwinding alternatives must be considered before spending the seed
        # budget on the first rotary axis. This matters on successive loops.
        rotary_indices = self._rotary_indices
        for i in rotary_indices:
            for target in (current[i]-360, current[i]+360):
                if self._unwind_lower[i] < target < self._unwind_upper[i]:
                    q = np.array(current, copy=True); q[i] = target; seeds.append(q)
                    if len(seeds) >= count: return seeds
        seeds.append(self.home.copy())
        if len(seeds) >= count: return seeds
        # Put the head translation seed near its current state, varying rotary
        # alternatives first. This covers ±90° side-build routes explicitly.
        for i,target in self._standard_seed_targets:
            if abs(target-current[i]) > 1:
                q = np.array(current, copy=True); q[i] = target
                seeds.append(q)
                if len(seeds) >= count: return seeds
        # Fixed seed guarantees reproducible bounded multistart search.
        random = np.random.default_rng(307)
        lower, upper = self._rotary_lower, self._rotary_upper
        remaining=count-len(seeds)
        # Generator's contiguous row order is the same as sequential uniform
        # draws. Keep exact seed order and full inactive coordinates.
        for values in random.uniform(lower,upper,size=(remaining,len(lower))):
            q = np.array(current, copy=True)
            q[self.rotary] = values
            seeds.append(q)
        return seeds[:count]

    def _distinct_numeric_seeds(self, seeds, influencing):
        """Partition the multistart budget by actual optimizer initial state.

        Active coordinates are clipped exactly as in _solve_seed; inactive
        coordinates remain part of the key because attachments may collide.
        Preserve original seed index/order and never merge periodic windings.
        """
        seen=set()
        for index, seed in seeds:
            start=np.asarray(seed,dtype=float).copy()
            start[influencing]=np.clip(start[influencing],self.minimum[influencing]+1e-8,
                                      self.maximum[influencing]-1e-8)
            key=start.tobytes()
            if key in seen:continue
            seen.add(key)
            yield index,seed

    @timed('kinematics.search_sector_bound')
    def _orientation_sector_impossible(self, normal, tangent, current, settings, rotary, world):
        """Conservative angular reach bound over the full joint-limit box.

        Each certified constant-axis rotation can change a unit direction by
        at most its absolute angular travel. Triangle inequality across the
        declared chains supplies an upper bound; unproved expressions disable
        this test. No sector is discarded based on a sampled Jacobian.
        """
        reach=self.generic_ik.orientation_reach_bound(current,world)
        if reach>=180.:return False
        pose=self.forward(current)
        bed=np.eye(3) if world else pose.frames[self.machine.bed][:3,:3]
        threshold=reach+settings.orientation_tolerance+1e-6
        if angle(pose.up,bed@normal)>threshold:return True
        return bool(rotary and angle(pose.frames[self.machine.tool][:3,:3]@self.tool_tangent,
                                     bed@tangent)>threshold)

    def affine_seed_candidates(self, point, normal, tangent, current, settings, audit, rotary):
        """Propose nominal poses from declared axes before full nonlinear IK."""
        normal = unit(normal)
        tangent = np.asarray(tangent)-normal*np.dot(tangent, normal)
        if np.linalg.norm(tangent) <= 1e-10:
            return
        tangent = unit(tangent)
        if self._orientation_sector_impossible(normal,tangent,current,settings,rotary,False):
            return
        # Identical sector starting points produce identical proposals.
        seen=set()
        for seed in self.seed_states(current, settings.ik_seeds):
            key=np.asarray(seed,dtype=float).tobytes()
            if key in seen:continue
            seen.add(key)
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

    @timed('kinematics.adaptive_seed_frontier')
    def prioritized_numeric_probes(self,point,normal,tangent,current,settings,audit,rotary=False,branch=None):
        """Short, optional probes; never replace the complete fallback budget.

        Allocate one modest tranche to each of a few structurally selected
        seeds. Only exact geometric lower bounds can preempt the full pool,
        and only the planner may accept the actual motion. Every failed or
        partial probe leaves the original search available.
        """
        from .search_frontier import JointSectorFrontier,exact_nominal_lower_bound
        normal=unit(normal);tangent=np.asarray(tangent)-normal*np.dot(tangent,normal)
        if np.linalg.norm(tangent)<1e-10:return
        tangent=unit(tangent)
        if not settings.fast_slicing or settings.ik_seeds<3 or settings.ik_evaluations<20:return
        active=self.generic_ik.active_indices(False)
        # Progressive allocation: spend at most ten evaluations on the
        # first numerical attempt; reserve the balance for the next sector.
        # A successful exact affine or early checked candidate consumes no
        # later sector budget. Full search retains its original allocation.
        remaining=min(32,max(20,settings.ik_evaluations//2))
        attempts=0
        target=(np.asarray(point),normal,tangent,np.asarray(current),rotary,False,True)
        def seeds():
            if branch is not None:yield branch
            frontier=JointSectorFrontier(self,current,normal,tangent,settings.orientation_tolerance,rotary)
            if frontier.axes and np.isfinite(frontier.rates).all():
                for _ in range(2-int(branch is not None)):
                    seed=frontier.next_seed()
                    if seed is not None:yield seed
        for i,seed in self._distinct_numeric_seeds(enumerate(seeds(),settings.ik_seeds),active):
            audit.checkpoint()
            if np.array_equal(seed,current):continue
            candidate=self.generic_ik.affine_continuation(point,normal,tangent,seed,settings,rotary=rotary)
            if candidate is not None:
                goal=transform_points(candidate.pose.frames[self.machine.bed],point)
                candidate.score=pose_quality(self,candidate.pose,goal,current)
            if candidate is None or not exact_nominal_lower_bound(candidate):
                if remaining<10:break
                allocation=min(10 if attempts==0 else 22,remaining,settings.ik_evaluations)
                remaining-=allocation;attempts+=1
                probe_settings=settings.model_copy(update={'ik_evaluations':allocation})
                candidate=self._solve_seed(i,seed,active,target,probe_settings,audit)
                # Regularization can leave a tiny TCP error after reaching an
                # upright orientation. Exact affine projection may resolve it
                # without spending the remaining full nonlinear budget.
                if (candidate is not None and not exact_nominal_lower_bound(candidate)
                        and candidate.score[0]<=1e-9 and candidate.score[1]<=1e-8):
                    polished=self.generic_ik.affine_continuation(point,normal,tangent,candidate.pose.q,settings,rotary=rotary)
                    if polished is not None:
                        goal=transform_points(polished.pose.frames[self.machine.bed],point)
                        polished.score=pose_quality(self,polished.pose,goal,current)
                        if exact_nominal_lower_bound(polished):candidate=polished
            if candidate is not None and exact_nominal_lower_bound(candidate):
                if not rotary or np.any(np.abs(candidate.pose.q-current)[self.rotary]>1e-7):yield candidate

    @timed('kinematics.inverse')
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
            preferred = None
            def with_preferred(option):
                # A remote upright endpoint might require a checked travel
                # rather than one joint-linear bead. Preserve the ordinary
                # continuation for the planner's independent motion gates.
                if preferred is None:return [option]
                if np.array_equal(preferred.pose.q,option.pose.q):return [preferred]
                from .quality import candidate_quality
                return sorted([preferred,option],key=candidate_quality)
            if rotary:
                already_upright=angle(self.forward(current).up,[0.,0.,1.])<=1e-5
                if already_upright or not world:
                    upright = self.generic_ik.rotary_orientation_continuation(
                        point, normal, tangent, current, settings, world,
                        rotary=True, upright=True)
                    if upright is not None and np.any(
                            np.abs(upright.pose.q-current)[self.rotary] > 1e-7):
                        if already_upright:return remember([upright])
                        from .quality import ideal_geometry
                        if ideal_geometry(upright):preferred=upright
                rotated = self.generic_ik.rotary_orientation_continuation(
                    point, normal, tangent, current, settings, world, rotary=True)
                if rotated is not None and np.any(
                        np.abs(rotated.pose.q-current)[self.rotary] > 1e-7):
                    return remember(with_preferred(rotated))
            affine = self.generic_ik.affine_continuation(
                point, normal, tangent, current, settings, rotary, world)
            if affine is not None:
                return remember(with_preferred(affine))
            if rotated is not None:
                return remember(with_preferred(rotated))
            if preferred is not None:
                return remember([preferred])
            # Conventional contours still benefit from the general local
            # orientation continuation when the held translation is invalid.
            if not rotary:
                aligned = self.generic_ik.rotary_orientation_continuation(
                    point, normal, tangent, current, settings, world, rotary=False)
                if aligned is not None:
                    return remember([aligned])
        if self._orientation_sector_impossible(normal,tangent,current,settings,rotary,world):
            audit.emit("ik_sector_rejected", "Joint-limit angular reach bound excludes the requested orientation", level="DEBUG", data={"rotary":bool(rotary),"world":bool(world)})
            return remember([])
        candidates = []
        count = settings.ik_seeds if broad else 1
        # Derive variable influence from the actual tool/bed ancestry rather
        # than a fixed XYZ/ABC/wrist axis index.  Joints outside this ancestry
        # retain their seed value (they can still affect collision clearance).
        influencing = self.generic_ik.active_indices(world)
        target = (point, normal, tangent, current, rotary, world, stop_at_geometric_solution)
        seeds = list(self._distinct_numeric_seeds(enumerate(self.seed_states(current, count)), influencing))
        if len(seeds)<count:
            audit.emit("ik_duplicate_seeds", "Skipped identical clipped multistart initial states", level="DEBUG", data={"requested":count,"distinct":len(seeds)})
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
        # Nonrotary residuals and endpoint scoring are independent of tangent.
        # Different requested headings therefore share exactly the same seed
        # problem, but rotary solves must preserve their separate constraints.
        # Include full seed, original index, target, current, budget and mode;
        # do not merge periodic joint windings or distinct inactive attachments.
        numeric_key=(*problem_key[:2], problem_key[2] if rotary else None, *problem_key[3:])
        keys=[(numeric_key,i,np.asarray(q,dtype=float).tobytes()) for i,q in seeds]
        remaining=[];reused={}
        self.numeric_search_counts['requested_seeds']+=len(seeds)
        for (i,q),key in zip(seeds,keys):
            if not rotary and key in self._numeric_seed_cache:
                prior=self._numeric_seed_cache[key]
                reused[i]=replace(prior) if prior is not None else None
                self._numeric_seed_cache.move_to_end(key)
            else:remaining.append((i,q))
        self.numeric_search_counts['reused_seeds']+=len(reused)
        if reused:
            audit.emit('ik_exact_seed_reuse','Reused identical completed numerical seed problems',level='DEBUG',data={'seeds':len(reused)})
        solved = self._solve_parallel(remaining, influencing, target, settings, audit) if len(remaining)>1 else None
        if solved is None:
            self.numeric_search_counts['owner_seeds']+=len(remaining)
            solved = (self._solve_seed(i, q, influencing, target, settings, audit) for i, q in remaining)
        results=dict(reused)
        results.update((i,candidate) for (i,_),candidate in zip(remaining,solved))
        for (i,_),key in zip(seeds,keys):
            candidate=results[i]
            if not rotary:
                self._numeric_seed_cache[key]=replace(candidate) if candidate is not None else None
                self._numeric_seed_cache.move_to_end(key)
                if len(self._numeric_seed_cache)>512:self._numeric_seed_cache.popitem(last=False)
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
        candidates = self._numeric_pool.solve(seeds, influencing, target, settings, audit, max_inflight=workers, owner_solve=self._solve_seed)
        if candidates is not None:
            self.numeric_search_counts['worker_seeds']+=len(seeds)-1
            self.numeric_search_counts['owner_seeds']+=1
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

    @timed('kinematics.numeric_seed')
    def _solve_seed(self, seed_index, seed, influencing, target, settings, audit):
        point, normal, tangent, current, rotary, world, stop_at_geometric_solution = target
        audit.checkpoint()
        evaluations = 0
        last_numeric = {"x": None, "result": None, "q": None}
        endpoint_vectors=self.generic_ik.endpoint_vectors(point,normal,tangent,rotary)

        def full_joints(x):
            q = np.array(seed, copy=True)
            q[influencing] = x
            return q

        def fast_evaluation(x):
            key = np.asarray(x, dtype=float).tobytes()
            if last_numeric["x"] != key:
                last_numeric["x"] = key
                last_numeric["q"] = full_joints(x)
                last_numeric["result"] = self.generic_ik.calculate(
                    last_numeric["q"], point, normal, tangent, current,
                    rotary=rotary, world=world, derivatives=True, endpoint_vectors=endpoint_vectors)
            return last_numeric["result"]

        def jacobian(x):
            return fast_evaluation(x)[1][:, influencing]

        record_evaluation = getattr(audit, 'record_solver_evaluation', None)
        detailed = settings.log_solver_iterations or (settings.record_state and settings.state_solver_iterations)
        def residual(x):
            nonlocal evaluations
            if evaluations % 10 == 0:
                audit.checkpoint()
            result, _, geometry = fast_evaluation(x)
            evaluations += 1
            if record_evaluation is not None or detailed:
                q = last_numeric["q"].copy()
                target = geometry["target_world"]
                up = geometry["normal_world"]
                tip = geometry["tcp_world"]
                actual_up = geometry["tool_up_world"]
                bed = geometry["bed_part_to_world"]
                squared_residual = float(np.dot(result, result))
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
                              "sum_of_squared_residuals": squared_residual,
                              "scipy_half_squared_cost": squared_residual*.5}
                if record_evaluation is not None:
                    record_evaluation(diagnostic)
                if detailed:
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
                raise _GeometricConvergence(full_joints(x))
            return result
        if len(influencing):
            initial = np.clip(seed[influencing], self._seed_lower[influencing],
                              self._seed_upper[influencing])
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
        if np.any(q < self._lower_tol) or np.any(q > self._upper_tol):
            raise PlanningError("JOINT_LIMIT", "Motion violates configured joint limits", joints=q)
