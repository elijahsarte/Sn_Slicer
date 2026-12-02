"""Topology-independent inverse-kinematics linearization.

Each axis is an ordered product of user-specified homogeneous transforms.  The
chain rule propagates *local* transform derivatives through the component tree,
instead of perturbing the entire machine for every Jacobian column.  No joint
count, axis letter, axis direction, tool/bed attachment, or Euler order is
assumed.  This module is independent of the specialized exact-pose shortcuts.

Numerical differentiation, where needed, is confined to a single joint's own
custom transform product; it is not a finite difference of the whole robot.
No collisions, joint limits, or deposition support checks are relaxed.
"""
from __future__ import annotations

from .performance import timed

import ast
import math
from collections import OrderedDict
from functools import lru_cache
from struct import pack

import numpy as np

from .math3d import rotation, translation, unit, batch_expression, expression


class GenericIK:
    """Evaluate tool/bed frames and their derivatives for any configured axes.

    The dependency graph is built once from arbitrary component parent links.
    Unrelated joints are *not* IK variables, but their configured coordinates
    remain unchanged.  A world-space solve does not require bed ancestors.
    """

    def __init__(self, kin):
        self.kin = kin
        self.machine = kin.machine
        self.count = len(self.machine.axes)
        self._components = kin.components
        self._origins = {name: translation(component.origin) for name, component in self._components.items()}
        self._tcp = np.asarray(self.machine.tcp, dtype=float)
        self._up = np.asarray(self.machine.tool_up, dtype=float)
        self._up /= np.linalg.norm(self._up)
        self._axis_by_component = {name: [] for name in self._components}
        for i, axis in enumerate(self.machine.axes):
            self._axis_by_component[axis.component].append(i)
        # Determine constant-vs-variable transforms from the expression AST,
        # never by sampling a fixed set of joint values.  This is valid even
        # with custom trigonometric and nonlinear expressions.
        self._constant_axis = {}
        self._axis_derivatives = {}
        self._nonlinear_derivatives = {}
        for i, axis in enumerate(self.machine.axes):
            varying = False
            for transform in axis.transforms:
                strings = transform.vector
                if transform.kind == 'rotate':
                    strings = (*strings, transform.amount)
                varying |= any(any(isinstance(n, ast.Name) and n.id == 'q'
                                   for n in ast.walk(ast.parse(expr, mode='eval')))
                               for expr in strings)
            if not varying:
                self._constant_axis[i] = self._axis_matrix(i, axis.home)
            else:
                derivative = self._prove_axis_derivative(axis)
                if derivative is not None:
                    self._axis_derivatives[i] = derivative
                else:
                    nonlinear=self._prove_nonlinear_derivative(axis)
                    if nonlinear is not None:self._nonlinear_derivatives[i]=nonlinear
        self._cached_derivative = lru_cache(maxsize=4096)(self._derivative_at)
        self._simple_translation = {}
        for i,axis in enumerate(self.machine.axes):
            if len(axis.transforms)!=1 or axis.transforms[0].kind!='translate':continue
            expr=axis.transforms[0].vector
            if any(v.strip()=='q' for v in expr):
                try:
                    constants=tuple(None if v.strip()=='q' else float(v) for v in expr)
                except ValueError:continue
                if all(v is None or np.isfinite(v) and abs(v)<=1e9 for v in constants):
                    self._simple_translation[i]=constants
        # Compile whole-array operation kernels once. Rotation axes are
        # certified constant, so normalization is not repeated per sample.
        self._batch_axes={}
        for i,axis in enumerate(self.machine.axes):
            plan=[]
            for op in axis.transforms:
                fs=tuple(batch_expression(v) for v in op.vector)
                if any(f is None for f in fs):break
                if op.kind=='translate':plan.append((fs,None,None));continue
                constants=[self._affine_expression(v) for v in op.vector]
                amount=batch_expression(op.amount)
                if amount is None or any(v is None or v[0]!=0 for v in constants) or not any(v[1] for v in constants):break
                # No cancellation of q-dependent direction expressions; the
                # scalar interpreter remains authoritative for their domains.
                if any(any(isinstance(n,ast.Name) and n.id=='q' for n in ast.walk(ast.parse(v,mode='eval'))) for v in op.vector):break
                try:direction=unit([expression(v)(0.) for v in op.vector])
                except (ValueError,OverflowError,ZeroDivisionError):break
                plan.append((amount,direction,np.asarray(op.origin)))
            else:self._batch_axes[i]=tuple(plan)
        self._plans = {False: self._make_plan(False), True: self._make_plan(True)}
        self._inverse_span = 1. / (kin.maximum-kin.minimum)
        self._regularizer = np.diag(1e-5*self._inverse_span)
        self._identity = np.eye(4)
        self._identity.flags.writeable = False
        self._zero_derivatives = np.zeros((self.count, 4, 4))
        self._zero_derivatives.flags.writeable = False
        # Track only structurally nonzero ancestor columns. Static descendants
        # with identity origins can share the immutable-by-convention frame.
        self._frame_steps = {}
        for world,(order,_) in self._plans.items():
            inherited={'world':np.empty(0,dtype=int)}
            steps=[]
            for name in order:
                parent=self._components[name].parent
                axes=tuple(self._axis_by_component[name])
                previous=inherited[parent]
                active=np.array([i for i in axes if i not in self._constant_axis],dtype=int)
                inherited[name]=np.concatenate((previous,active))
                steps.append((name,parent,self._origins[name],not any(self._components[name].origin),axes,previous,active))
            self._frame_steps[world]=tuple(steps)
        # Flatten each endpoint chain to ordered local factors. Differentiate
        # the *action on endpoint vectors*, not N copies of every 4x4 frame.
        self._endpoint_steps={}
        for endpoint in (self.machine.tool,self.machine.bed):
            chain=[];node=endpoint
            while node!='world':chain.append(node);node=self._components[node].parent
            steps=[]
            for name in reversed(chain):
                if any(self._components[name].origin):steps.append((None,self._origins[name]))
                for i in self._axis_by_component[name]:steps.append((i,self._constant_axis.get(i)))
            self._endpoint_steps[endpoint]=tuple(steps)
        # A pure coordinate translation has derivative e_j*w, independent
        # of all downstream rigid factors (homogeneous weight w is conserved).
        self._endpoint_coordinate_columns = dict(kin._coordinate_translation)
        self.affine_translation_axes = self._translation_axes()
        # Certified affine columns are independent of translation coordinates.
        # The relative tool/bed Jacobian changes only with non-affine joints.
        self._affine_inverse_cache = OrderedDict()
        self.single_turn_periods = self._single_turn_periods()
        # Only q-dependent rotations can change orientation. Pure or nonlinear
        # translations have exact zero orientation columns regardless of chain.
        self.orientation_axes=frozenset(i for i,axis in enumerate(self.machine.axes)
            if i not in self._constant_axis and any(op.kind=='rotate' and any(
                isinstance(n,ast.Name) and n.id=='q' for expr in (*op.vector,op.amount)
                for n in ast.walk(ast.parse(expr,mode='eval'))) for op in axis.transforms))
        # Sum certified absolute angular rates of the ordered rotations.
        # Unknown rates use infinity rather than guessing an admissible sector.
        self._angular_rates={}
        for i in self.orientation_axes:
            rate=0.
            for op in self.machine.axes[i].transforms:
                if op.kind!='rotate':continue
                direction=[self._affine_expression(v) for v in op.vector]
                amount=self._affine_expression(op.amount)
                if (amount is None or any(v is None or v[0]!=0 for v in direction)
                        or any(isinstance(n,ast.Name) and n.id=='q' for expr in op.vector
                               for n in ast.walk(ast.parse(expr,mode='eval')))):
                    rate=float('inf');break
                rate+=abs(amount[0])
            self._angular_rates[i]=rate
        tool_path=tuple(i for i,_ in self._endpoint_steps[self.machine.tool] if i in self.orientation_axes)
        bed_path=tuple(i for i,_ in self._endpoint_steps[self.machine.bed] if i in self.orientation_axes)
        # Common ancestor rotations cancel exactly in the relative frame.
        common=set(tool_path)&set(bed_path)
        self._angular_paths={True:tool_path,False:tuple(i for i in (*tool_path,*bed_path) if i not in common)}

    def orientation_reach_bound(self,current,world=False):
        reach=0.
        for i in self._angular_paths[bool(world)]:
            rate=self._angular_rates[i]
            if not np.isfinite(rate):return 180.
            reach+=rate*max(abs(current[i]-self.kin.minimum[i]),abs(self.kin.maximum[i]-current[i]))
            if reach>=180.:return 180.
        return min(180.,reach)


    @staticmethod
    @lru_cache(maxsize=4096)
    def _affine_expression(source):
        """Prove an axis expression is a*q+b without relying on samples.

        Unsupported user functions/expressions remain on the unrestricted
        nonlinear solver.  Only exact algebraic constant and q operations
        enter the shortcut; this works for arbitrary axis names and parents.
        """
        def visit(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return (0., float(node.value))
            if isinstance(node, ast.Name) and node.id == 'q':
                return (1., 0.)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                pair = visit(node.operand)
                return None if pair is None else tuple((-v if isinstance(node.op, ast.USub) else v) for v in pair)
            if isinstance(node, ast.BinOp):
                left, right = visit(node.left), visit(node.right)
                if left is None or right is None:
                    return None
                a, b = left
                c, d = right
                if isinstance(node.op, ast.Add):
                    return a+c, b+d
                if isinstance(node.op, ast.Sub):
                    return a-c, b-d
                if isinstance(node.op, ast.Mult):
                    if a and c:
                        return None
                    return a*d+b*c, b*d
                if isinstance(node.op, ast.Div) and c == 0. and d != 0.:
                    return a/d, b/d
            return None
        try:
            result = visit(ast.parse(str(source), mode='eval').body)
            return result if result is not None and np.isfinite(result).all() else None
        except (SyntaxError, ValueError, TypeError, OverflowError):
            return None

    def _translation_axes(self):
        """Certify axes whose moving part is an affine translation.

        Constant rotations/offsets within the axis are allowed.  A variable
        rotation, q-dependent rotation axis, or nonlinear translation fails
        closed to the general Jacobian optimizer.  Multiple independent
        translation axes can be on either the bed or tool ancestor chain.
        """
        proven = []
        for i, axis in enumerate(self.machine.axes):
            has_variable_translation = False
            ok = True
            for transform in axis.transforms:
                coefficients = [self._affine_expression(value) for value in transform.vector]
                if any(value is None for value in coefficients):
                    ok = False
                    break
                varying = any(abs(value[0]) > 0. for value in coefficients)
                if transform.kind == 'rotate':
                    amount = self._affine_expression(transform.amount)
                    if varying or amount is None or amount[0] != 0.:
                        ok = False
                        break
                else:
                    has_variable_translation |= varying
            if ok and has_variable_translation:
                proven.append(i)
        return frozenset(proven)

    def _prove_axis_derivative(self, axis):
        """Describe analytic derivatives for the declared operation product."""
        derivatives = []
        for operation in axis.transforms:
            coefficients = [self._affine_expression(expr) for expr in operation.vector]
            if any(value is None for value in coefficients):
                return None
            if operation.kind == 'translate':
                derivative = np.zeros((4, 4))
                derivative[:3, 3] = [slope for slope, _ in coefficients]
                derivatives.append((derivative, None))
            else:
                amount = self._affine_expression(operation.amount)
                direction = [offset for _, offset in coefficients]
                if amount is None or any(slope for slope, _ in coefficients) or not any(direction):
                    return None
                x, y, z = unit(direction)
                generator = np.deg2rad(amount[0])*np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
                derivatives.append((generator, np.asarray(operation.origin, dtype=float)))
        return derivatives

    @staticmethod
    def _dual_expression(text):
        """Differentiate a smooth restricted AST by the chain rule.

        Value/domain validation is still performed by the scalar transform
        interpreter. Nonsmooth or unsupported expressions retain differences.
        """
        def visit(n):
            if isinstance(n,ast.Constant) and type(n.value) in (int,float):
                v=float(n.value);return lambda q:(v,0.)
            if isinstance(n,ast.Name):
                if n.id=='q':return lambda q:(q,1.)
                if n.id in ('pi','e'):
                    v=getattr(math,n.id);return lambda q:(v,0.)
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
                f=visit(n.operand)
                if isinstance(n.op,ast.UAdd):return f
                def neg(q):v,d=f(q);return -v,-d
                return neg
            if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)):
                f,g=visit(n.left),visit(n.right)
                if isinstance(n.op,ast.Div) and not (isinstance(n.right,ast.Constant) and n.right.value!=0):raise ValueError
                def binary(q):
                    a,da=f(q);b,db=g(q)
                    if isinstance(n.op,ast.Add):return a+b,da+db
                    if isinstance(n.op,ast.Sub):return a-b,da-db
                    if isinstance(n.op,ast.Mult):return a*b,da*b+a*db
                    return a/b,da/b
                return binary
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and len(n.args)==1 and not n.keywords:
                f=visit(n.args[0]);name=n.func.id
                if name not in ('sin','cos','radians','degrees'):raise ValueError
                def call(q):
                    a,d=f(q)
                    if name=='sin':return math.sin(a),math.cos(a)*d
                    if name=='cos':return math.cos(a),-math.sin(a)*d
                    if name=='radians':return math.radians(a),math.radians(d)
                    return math.degrees(a),math.degrees(d)
                return call
            raise ValueError
        try:
            affine=GenericIK._affine_expression(text)
            if affine is not None:
                a,b=affine;return lambda q:(a*q+b,a)
            return visit(ast.parse(text,mode='eval').body)
        except (ValueError,TypeError,OverflowError):return None

    def _prove_nonlinear_derivative(self,axis):
        result=[]
        for op in axis.transforms:
            if op.kind=='translate':
                fs=tuple(self._dual_expression(v) for v in op.vector)
                if any(f is None for f in fs):return None
                result.append((fs,None,None))
            else:
                if any(any(isinstance(n,ast.Name) and n.id=='q' for n in ast.walk(ast.parse(v,mode='eval'))) for v in op.vector):return None
                f=self._dual_expression(op.amount)
                if f is None:return None
                try:x,y,z=unit([expression(v)(0.) for v in op.vector])
                except (ValueError,OverflowError,ZeroDivisionError):return None
                g=math.pi/180*np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
                result.append((f,g,np.asarray(op.origin)))
        return tuple(result)

    def _single_turn_periods(self):
        """Joint periods whose relative motion is exactly one rigid rotation."""
        def ancestors(endpoint):
            names = set()
            while endpoint != 'world':
                names.add(endpoint)
                endpoint = self._components[endpoint].parent
            return names

        exclusive = ancestors(self.machine.bed) ^ ancestors(self.machine.tool)
        periods = {}
        for i, axis in enumerate(self.machine.axes):
            if axis.component not in exclusive:
                continue
            slopes = []
            for operation in axis.transforms:
                vector = [self._affine_expression(expr) for expr in operation.vector]
                if any(v is None or v[0] != 0. for v in vector):
                    break
                if operation.kind == 'rotate':
                    angle = self._affine_expression(operation.amount)
                    if angle is None:
                        break
                    if angle[0]:
                        slopes.append(angle[0])
            else:
                if len(slopes) == 1:
                    period = 360./abs(slopes[0])
                    if period <= self.kin.maximum[i] - self.kin.minimum[i]:
                        periods[i] = period
        return periods

    @timed('kinematics.affine_inverse')
    def affine_continuation(self, point, normal, tangent, current, settings,
                            rotary=False, world=False):
        """Solve *only* certified linear translations with all rotations held.

        The tool and bed transform chains are arbitrary.  Their relative TCP
        displacement is affine in these coordinates, even with multiple
        translation joints on different parents.  Validate the resulting
        full forward pose; do not infer collision or deposited support here.
        """
        from .math3d import angle, transform_points
        from .quality import pose_quality
        from .kinematics import Candidate

        indices = [i for i in self._plans[bool(world)][1]
                   if i in self.affine_translation_axes]
        if not indices:
            return None
        current = np.asarray(current, dtype=float)
        point = np.asarray(point, dtype=float)
        pose = self.kin.forward(current)
        bed = np.eye(4) if world else pose.frames[self.machine.bed]
        target = transform_points(bed, point)
        normal_target = bed[:3, :3] @ normal
        if angle(pose.up, normal_target) > settings.orientation_tolerance:
            return None
        if rotary and angle(pose.frames[self.machine.tool][:3, :3] @ self.kin.tool_tangent,
                            bed[:3, :3] @ tangent) > settings.orientation_tolerance:
            return None
        # The AST certificate for these axes establishes that their combined
        # TCP/bed-relative displacement is affine for *fixed* remaining axes.
        # Cache its inverse by the complete non-affine joint state, not by a
        # model name, machine configuration, layer or guessed tolerance.
        # Each returned endpoint is still checked by full forward kinematics.
        active = self._plans[bool(world)][1]
        key = (bool(world), tuple(indices),
               tuple((i, float(current[i])) for i in active if i not in indices))
        entry = self._affine_inverse_cache.get(key)
        if entry is None:
            reference = current.copy()
            reference[indices] = self.kin.home[indices]
            reference_pose = self.kin.forward(reference)
            reference_bed = np.eye(4) if world else reference_pose.frames[self.machine.bed]
            reference_tip = reference_pose.tip-reference_bed[:3, 3]
            columns = []
            for index in indices:
                h = min(1., (self.kin.maximum[index]-reference[index])*.5)
                if h <= 1e-8:
                    h = -min(1., (reference[index]-self.kin.minimum[index])*.5)
                if abs(h) <= 1e-8:
                    return None
                trial = reference.copy()
                trial[index] += h
                moved = self.kin.forward(trial)
                moved_bed = np.eye(4) if world else moved.frames[self.machine.bed]
                moved_tip = moved.tip-moved_bed[:3, 3]
                columns.append((moved_tip-reference_tip)/h)
            jacobian = np.asarray(columns).T
            if not np.isfinite(jacobian).all():
                return None
            left, singular, right = np.linalg.svd(jacobian, full_matrices=False)
            resolved = singular > singular[0]*1e-12
            inverse = (right.T*np.divide(1., singular, out=np.zeros_like(singular), where=resolved)) @ left.T
            unique = np.count_nonzero(resolved) == len(indices)
            anchor = (reference[indices], reference_tip, reference_bed[:3, :3]) if unique else None
            entry = inverse, anchor
            self._affine_inverse_cache[key] = entry
            if len(self._affine_inverse_cache) > 256:
                self._affine_inverse_cache.popitem(last=False)
        else:
            self._affine_inverse_cache.move_to_end(key)
        # Redundant translations use the least-norm solution; no rotary axis
        # changes. Limits and the exact forward endpoint still gate acceptance.
        inverse, anchor = entry
        q = current.copy()
        if anchor is None:
            q[indices] += inverse @ (target-pose.tip)
        else:
            # A unique translation solution need not inherit roundoff from
            # the previously accepted affine coordinates.
            reference, reference_tip, reference_rotation = anchor
            q[indices] = reference + inverse @ (reference_rotation @ point-reference_tip)
        if np.any(q < self.kin.minimum-1e-9) or np.any(q > self.kin.maximum+1e-9):
            return None
        q = np.clip(q, self.kin.minimum, self.kin.maximum)
        result = self.kin.forward(q)
        result_bed = np.eye(4) if world else result.frames[self.machine.bed]
        result_target = transform_points(result_bed, point)
        position_error = float(np.linalg.norm(result.tip-result_target))
        orientation_error = angle(result.up, result_bed[:3, :3] @ normal)
        tangent_error = (angle(result.frames[self.machine.tool][:3, :3] @ self.kin.tool_tangent,
                               result_bed[:3, :3] @ tangent) if rotary else 0.)
        if (position_error > settings.position_tolerance or
                orientation_error > settings.orientation_tolerance or
                (rotary and tangent_error > settings.orientation_tolerance)):
            return None
        return Candidate(result, pose_quality(self.kin, result, result_target, current),
                         position_error, orientation_error, tangent_error, bool(rotary))

    @timed('kinematics.project_tcp')
    def project_tcp(self, point, seed, audit=None):
        """Project a nearby joint seed onto an exact part-space TCP target.

        Use bounded least-norm Jacobian corrections over the actual influencing
        joints. This is a proposal, not a collision or support certificate.
        No topology, axis type, ordering, or Cartesian stage is assumed.
        """
        q=np.asarray(seed,dtype=float).copy()
        if (not np.isfinite(q).all() or np.any(q<self.kin.minimum) or np.any(q>self.kin.maximum)):
            return None
        indices=np.asarray(self.active_indices(False),dtype=int)
        if not len(indices):return None
        point=np.asarray(point,dtype=float)
        spans=self.kin.maximum[indices]-self.kin.minimum[indices]
        scale=np.maximum(spans,1e-12)
        n=np.array([0.,0.,1.]);t=np.array([1.,0.,0.])
        for _ in range(12):
            if audit is not None:audit.checkpoint()
            residual,jacobian,_=self.calculate(q,point,n,t,q,derivatives=True)
            r=residual[:3]/10.;j=jacobian[:3,indices]*scale/10.
            if np.linalg.norm(r)<=1e-9:return self.kin.forward(q)
            if not (np.isfinite(j).all() and np.isfinite(r).all()):return None
            # Solve in normalized joint units to avoid mixing millimeters,
            # degrees and other arbitrary declared coordinate magnitudes.
            delta=scale*np.linalg.lstsq(j,-r,rcond=1e-10)[0]
            if not np.isfinite(delta).all():return None
            old=float(r@r)
            for fraction in (1.,.5,.25,.125,.0625):
                trial=q.copy();trial[indices]=np.clip(q[indices]+fraction*delta,
                    self.kin.minimum[indices],self.kin.maximum[indices])
                if np.array_equal(q,trial):continue
                rr,_,_=self.calculate(trial,point,n,t,q,derivatives=False)
                if float(rr[:3]@rr[:3])/100.<old:
                    q=trial;break
            else:return None
        pose=self.kin.forward(q)
        from .math3d import transform_points
        if np.linalg.norm(pose.tip-transform_points(pose.frames[self.machine.bed],point))<=1e-8:return pose
        return None

    @timed('kinematics.rotary_continuation')
    def rotary_orientation_continuation(self, point, normal, tangent, current,
                                        settings, world=False, rotary=True, upright=False):
        """Locally align rotary orientation on *any* declared moving chains.

        The derivative comes from the configured transform graph, never from
        an assumed A/B/C layout. Certified affine translations subsequently
        place the TCP exactly while preserving the solved tool orientation.
        Full numerical IK remains the fallback for nonlinear translation-only
        chains, out-of-bounds motion, or a local orientation minimum.
        This is an endpoint proposal only; the planner still checks every
        collision, bead support, travel and interpolated deposition motion.
        """
        from .math3d import angle
        active = self._plans[bool(world)][1]
        rotations = [int(i) for i in active if i in self.orientation_axes]
        q = np.asarray(current, dtype=float).copy()
        if upright:
            # Hold the actual tool ancestry fixed while aligning the bed. The
            # configured home tool orientation is another seed if it is upright.
            # Shared ancestors may not move in this particular family.
            tool_axes = set(self._plans[True][1])
            if angle(self.kin.forward(q).up, [0., 0., 1.]) > 1e-5:
                tool_rotations = [i for i in rotations if i in tool_axes]
                q[tool_rotations] = self.kin.home[tool_rotations]
            if angle(self.kin.forward(q).up, [0., 0., 1.]) > 1e-5:
                return None
            rotations = [i for i in rotations if i not in tool_axes]
        if not rotations or not any(i in self.affine_translation_axes for i in active):
            return None
        point = np.asarray(point, dtype=float)
        normal = unit(normal)
        tangent = np.asarray(tangent, dtype=float)
        if rotary:
            # The two rigid tool axes are perpendicular. The physical source
            # chord need not be tangent to the interpolated field normal.
            # Match Kinematics.solve's projected heading for direct calls
            # from arrival, clearance and local motion as well as numeric IK.
            tangent = tangent-normal*np.dot(normal,tangent)
            if np.linalg.norm(tangent)<1e-10:
                helper=[1.,0.,0.] if abs(normal[0])<.8 else [0.,1.,0.]
                tangent=np.cross(normal,helper)
            tangent=unit(tangent)
        # Small angular target for contour fidelity, but never relax the
        # user-requested orientation tolerance to get a 'fast' result.
        target_angle = min(float(settings.orientation_tolerance), 1e-5 if upright else .1)
        components = slice(3, 9 if rotary else 6)
        for step in range(16):
            residual, jacobian, geometry = self.calculate(
                q, point, normal, tangent, current, rotary=rotary,
                world=world, derivatives=True)
            normal_error = angle(geometry['tool_up_world'], geometry['normal_world'])
            tangent_error = angle(geometry['tool_tangent_world'], geometry['tangent_world']) if rotary else 0.
            if max(normal_error, tangent_error) <= target_angle:
                break
            orientation = residual[components]
            linear = jacobian[components, rotations]
            if not (np.isfinite(orientation).all() and np.isfinite(linear).all()):
                return None
            correction = np.linalg.lstsq(linear, -orientation, rcond=1e-10)[0]
            if not np.isfinite(correction).all():
                return None
            old_cost = float(orientation @ orientation)
            progressed = False
            trial_keys=set()
            for fraction in (1., .5, .25, .125, .0625):
                trial = q.copy()
                trial[rotations] = np.clip(
                    q[rotations] + fraction*correction,
                    self.kin.minimum[rotations], self.kin.maximum[rotations])
                if np.array_equal(trial, q):
                    continue
                key=trial[rotations].tobytes()
                if key in trial_keys:continue
                trial_keys.add(key)
                trial_residual, _, _ = self.calculate(
                    trial, point, normal, tangent, current, rotary=rotary,
                    world=world, derivatives=False)
                trial_orientation = trial_residual[components]
                if (np.isfinite(trial_orientation).all() and
                        float(trial_orientation @ trial_orientation) < old_cost-1e-12):
                    q = trial
                    progressed = True
                    break
            if not progressed:
                break
        result = self.affine_continuation(point, normal, tangent, q, settings, rotary=rotary, world=world)
        if result is not None:
            from .math3d import transform_points
            from .quality import pose_quality
            target = point if world else transform_points(result.pose.frames[self.machine.bed], point)
            result.score = pose_quality(self.kin, result.pose, target, current)
        return result

    def upright_arrival_candidates(self,point,normal,tangent,current,settings,audit,*,rotary):
        """Independent upright endpoint basins, in continuity-first order.

        A local bed alignment seeded at the accepted posture can stall at a
        singularity or a joint limit even when an exact upright orientation
        exists. Retry with configured home *orientation* coordinates only;
        preserve unrelated joints and use affine TCP placement. A candidate
        is a kinematic witness, not a travel or deposition certificate.
        """
        from .quality import ideal_geometry,pose_quality
        from .math3d import transform_points
        current=np.asarray(current,dtype=float)
        seed=current.copy()
        active=[i for i in self.active_indices(False) if i in self.orientation_axes]
        seed[active]=self.kin.home[active]
        seen_seeds=set();seen_endpoints=set()
        for initial in (current,seed):
            key=initial.tobytes()
            if key in seen_seeds:continue
            seen_seeds.add(key);audit.checkpoint()
            c=self.rotary_orientation_continuation(point,normal,tangent,initial,settings,
                                                   rotary=rotary,upright=True)
            if c is None:continue
            target=transform_points(c.pose.frames[self.machine.bed],point)
            c.score=pose_quality(self.kin,c.pose,target,current)
            key=c.pose.q.tobytes()
            if key in seen_endpoints or not ideal_geometry(c):continue
            seen_endpoints.add(key)
            yield c

    def _make_plan(self, world):
        names = set()
        for endpoint in ((self.machine.tool,) if world else (self.machine.tool, self.machine.bed)):
            node = endpoint
            while node != 'world':
                names.add(node)
                node = self._components[node].parent
        order = []
        visited = set()
        def visit(node):
            if node == 'world' or node in visited:
                return
            visit(self._components[node].parent)
            visited.add(node)
            order.append(node)
        for node in names:
            visit(node)
        active = sorted(i for name in names for i in self._axis_by_component[name]
                        if i not in self._constant_axis)
        return tuple(order), np.array(active, dtype=int)

    def active_indices(self, world=False):
        return self._plans[bool(world)][1].copy()

    def _axis_matrix(self, i, value):
        if i in self._constant_axis:
            return self._constant_axis[i]
        return self.kin._cached_axis_product(i, pack('=d', value))

    def _axis_with_derivative(self, i, value, minimum, maximum):
        """Differentiate a local joint's declared transform product.

        Central differences generally have second-order truncation error;
        one-sided differences are used only where an endpoint forbids a
        symmetric perturbation.  Nonlinear axis expressions are supported.
        """
        if i in self._constant_axis:
            return self._constant_axis[i], np.zeros((4, 4))
        exact = self._axis_derivatives.get(i)
        if exact is not None:
            if len(exact)==1:
                center=self._axis_matrix(i,value)
                matrix,origin=exact[0]
                if origin is None:return center,matrix
                derivative=np.zeros((4,4));derivative[:3,:3]=matrix@center[:3,:3]
                derivative[:3,3]=-derivative[:3,:3]@origin
                return center,derivative
            center = derivative = None
            for piece, (matrix, origin) in zip(self.kin.operations_at(i, value), exact):
                if origin is None:
                    local_derivative = matrix
                else:
                    local_derivative = np.zeros((4, 4))
                    local_derivative[:3, :3] = matrix @ piece[:3, :3]
                    local_derivative[:3, 3] = -local_derivative[:3, :3] @ origin
                if center is None:
                    center, derivative = piece, local_derivative
                else:
                    derivative = derivative @ piece + center @ local_derivative
                    center = center @ piece
            return center, derivative
        nonlinear=self._nonlinear_derivatives.get(i)
        if nonlinear is not None:
            center=derivative=None
            for piece,(fn,g,origin) in zip(self.kin.operations_at(i,value),nonlinear):
                d=np.zeros((4,4))
                if g is None:d[:3,3]=[f(value)[1] for f in fn]
                else:
                    d[:3,:3]=(g@piece[:3,:3])*fn(value)[1]
                    d[:3,3]=-d[:3,:3]@origin
                if not np.isfinite(d).all():break
                if center is None:center,derivative=piece,d
                else:derivative=derivative@piece+center@d;center=center@piece
            else:return self._axis_matrix(i,value),derivative
        center = self._axis_matrix(i, value)
        h = 3e-6 * max(1., abs(value))
        lo, hi = max(minimum, value-h), min(maximum, value+h)
        if hi <= lo:
            raise ValueError('Cannot differentiate a zero-width joint interval')
        if lo < value and hi > value:
            before = self._axis_matrix(i, lo)
            after = self._axis_matrix(i, hi)
            derivative = (after-before)/(hi-lo)
        elif hi > value:
            after = self._axis_matrix(i, hi)
            derivative = (after-center)/(hi-value)
        else:
            before = self._axis_matrix(i, lo)
            derivative = (center-before)/(value-lo)
        return center, derivative

    def _derivative_at(self,i,bits):
        from struct import unpack
        value,=unpack('=d',bits)
        center,derivative=self._axis_with_derivative(i,value,self.kin.minimum[i],self.kin.maximum[i])
        center.flags.writeable=False;derivative.flags.writeable=False
        return center,derivative

    @timed('kinematics.derivative_frames')
    def _frames(self, q, world=False, derivatives=False):
        """Propagate tool/bed frames using structurally sparse joint columns."""
        frames = {'world': self._identity}
        dframes = {'world': self._zero_derivatives} if derivatives else None
        for name,parent,origin,zero_origin,axes,previous,active in self._frame_steps[world]:
            parent_matrix=frames[parent]
            local=self._identity if zero_origin else origin
            if derivatives and len(active):
                dlocal=np.empty((len(active),4,4));offset=0
                for i in axes:
                    if i in self._constant_axis:
                        axis_matrix=self._constant_axis[i]
                        if offset: dlocal[:offset]=dlocal[:offset]@axis_matrix
                    else:
                        axis_matrix,axis_derivative=self._cached_derivative(i,pack('=d',q[i]))
                        if offset: dlocal[:offset]=dlocal[:offset]@axis_matrix
                        dlocal[offset]=axis_derivative if local is self._identity else local@axis_derivative
                        offset+=1
                    local=axis_matrix if local is self._identity else local@axis_matrix
            else:
                for i in axes:
                    axis_matrix=self._axis_matrix(i,q[i])
                    local=axis_matrix if local is self._identity else local@axis_matrix
            frames[name]=parent_matrix if local is self._identity else local if parent=='world' else parent_matrix@local
            if derivatives:
                if local is self._identity and not len(active):
                    dframes[name]=dframes[parent]
                    continue
                if not len(previous) and not len(active):
                    dframes[name]=self._zero_derivatives
                    continue
                derivative=self._zero_derivatives.copy()
                if len(previous): derivative[previous]=dframes[parent][previous]@local
                if len(active): derivative[active]=dlocal if parent=='world' else parent_matrix@dlocal
                dframes[name]=derivative
        return frames,dframes

    def _batch_axis(self,index,values):
        plan=self._batch_axes.get(index)
        if plan is not None and len(values)>=16:
            # Fall back to original scalar interpreter on any invalid value.
            with np.errstate(all='ignore'):
                result=None
                for fn,direction,origin in plan:
                    if direction is None:
                        v=np.column_stack([np.broadcast_to(f(values),values.shape) for f in fn])
                        if not np.isfinite(v).all() or np.max(np.abs(v),initial=0.)>1e9:break
                        matrix=np.broadcast_to(self._identity,(len(values),4,4)).copy();matrix[:,:3,3]=v
                    else:
                        amounts=np.broadcast_to(fn(values),values.shape)
                        if not np.isfinite(amounts).all() or np.max(np.abs(amounts),initial=0.)>1e9:break
                        from scipy.spatial.transform import Rotation
                        matrix=np.broadcast_to(self._identity,(len(values),4,4)).copy()
                        # Use the same constant direction as scalar FK. Large
                        # angles retain the original SciPy argument reduction.
                        matrix[:,:3,:3]=Rotation.from_rotvec(np.deg2rad(amounts)[:,None]*direction).as_matrix()
                        if np.any(origin):matrix[:,:3,3]=origin-matrix[:,:3,:3]@origin
                    result=matrix if result is None else result@matrix
                else:
                    if result is not None:return result
        return np.array([self._axis_matrix(index,v) for v in values]).reshape(-1,4,4)

    def _endpoint_action(self, endpoint, q, vectors, factors):
        steps=self._endpoint_steps[endpoint];prefix=self._identity;records=[]
        # Only a private prefix may be edited before any derivative record
        # has retained it. Cached/static matrices are never modified.
        private_prefix=False
        jac=np.zeros((self.count,3,vectors.shape[1]));columns=self._endpoint_coordinate_columns
        # Static and pure-coordinate factors need no downstream vector work
        # unless an earlier general derivative depends on their action.
        for i,const in steps:
            if const is not None:matrix=const;derivative=None
            elif i in columns:
                col=columns[i]
                jac[i]=prefix[:3,col,None]*vectors[3,:]
                # A pure coordinate translation before the first general
                # derivative changes only the last column. No downstream
                # derivative record needs this factor's allocated matrix.
                if not records and abs(q[i])<=1e9:
                    if not private_prefix:
                        prefix=prefix.copy();private_prefix=True
                    prefix[:3,3]+=prefix[:3,col]*q[i]
                    continue
                matrix=self._axis_matrix(i,q[i]);derivative=None
            else:
                if i not in factors:factors[i]=self._cached_derivative(i,pack('=d',q[i]))
                matrix,derivative=factors[i]
            if derivative is not None or records:
                records.append((i,prefix,matrix,derivative))
            if prefix is self._identity:
                prefix=matrix;private_prefix=False
            else:
                prefix=prefix@matrix;private_prefix=True
        suffix=vectors
        for j in range(len(records)-1,-1,-1):
            i,before,matrix,derivative=records[j]
            if derivative is not None:
                action=derivative@suffix
                jac[i]=action[:3] if before is self._identity else before[:3,:]@action
            if j:suffix=matrix@suffix
        return prefix,jac

    @timed('kinematics.batch_transforms')
    def part_poses(self, joints):
        """Part-space tool poses for any number, kind and ordering of axes."""
        joints = np.ascontiguousarray(joints, dtype=float)
        # Hold identical coordinates once per batch. Other coordinates still
        # use the compiled user expression and original axis operation order.
        bits = joints.view(np.uint64)
        frames = {'world': self._identity}
        for name,parent,origin,zero_origin,indices,_,_active in self._frame_steps[False]:
            local = self._identity if zero_origin else origin
            for index in indices:
                values = joints[:, index]
                axis_bits = bits[:, index]
                if index in self._constant_axis:
                    matrices = self._constant_axis[index]
                elif len(values) and np.all(axis_bits == axis_bits[0]):
                    matrices = self._axis_matrix(index, values[0])
                elif index in self._simple_translation and np.max(np.abs(values),initial=0.)<=1e9:
                    spec = self._simple_translation[index]
                    column = self._endpoint_coordinate_columns.get(index)
                    if column is not None:
                        # Ordered coordinate translation: only t changes.
                        # The first varying joint allocates a private batch;
                        # consecutive translations may reuse that storage.
                        if local.ndim==2 or not local.flags.writeable:
                            local=np.broadcast_to(local,(len(values),4,4)).copy()
                        local[:,:3,3] += local[:,:3,column]*values[:,None]
                        continue
                    matrices = np.broadcast_to(self._identity,(len(values),4,4)).copy()
                    for column,value in enumerate(spec):
                        matrices[:,column,3]=values if value is None else value
                else:
                    matrices = self._batch_axis(index,values)
                local = matrices if local is self._identity else local @ matrices
            frames[name] = frames[parent] if local is self._identity else local if parent=='world' else frames[parent] @ local
        # A fixed chain may never have needed a batch dimension.
        tool = np.broadcast_to(frames[self.machine.tool], (len(joints), 4, 4))
        bed = np.broadcast_to(frames[self.machine.bed], tool.shape)
        inverse_rotation = bed[:, :3, :3].swapaxes(1, 2)
        tip = tool[:, :3, :3] @ self._tcp + tool[:, :3, 3]
        up = tool[:, :3, :3] @ self._up
        points = (inverse_rotation @ (tip-bed[:, :3, 3])[..., None])[..., 0]
        normals = (inverse_rotation @ up[..., None])[..., 0]
        return points, normals

    def endpoint_vectors(self, point, normal, tangent, rotary=False):
        """Homogeneous target actions are constant for a complete numerical seed."""
        tool=np.empty((4,3 if rotary else 2));bed=np.empty_like(tool)
        tool[:,0]=(*self._tcp,1.);tool[:,1]=(*self._up,0.)
        bed[:,0]=(*point,1.);bed[:,1]=(*normal,0.)
        if rotary:
            tool[:,2]=(*self.kin.tool_tangent,0.);bed[:,2]=(*tangent,0.)
        tool.flags.writeable=False;bed.flags.writeable=False
        return tool,bed

    @timed('kinematics.jacobian_residual')
    def calculate(self, q, point, normal, tangent, current, rotary=False, world=False, derivatives=True, *, endpoint_vectors=None):
        """Return SciPy residual, Jacobian, and world-space geometric facts.

        q/current are full joint vectors, even when optimizing only the
        influencing joints. The residual has exactly the same weighting,
        ordering and tiny joint regularizer as Kinematics.solve().
        """
        q = np.asarray(q, dtype=float)
        current = np.asarray(current, dtype=float)
        point = np.asarray(point, dtype=float)
        normal = np.asarray(normal, dtype=float)
        tangent = np.asarray(tangent, dtype=float)
        world = bool(world)
        if derivatives:
            vectors_tool,vectors_bed=(self.endpoint_vectors(point,normal,tangent,rotary)
                                      if endpoint_vectors is None else endpoint_vectors)
            factors={}
            tool,dt=self._endpoint_action(self.machine.tool,q,vectors_tool,factors)
            if world:bed=self._identity;db=np.zeros_like(dt)
            else:bed,db=self._endpoint_action(self.machine.bed,q,vectors_bed,factors)
        else:
            frames,_=self._frames(q,world,False)
            tool=frames[self.machine.tool];bed=self._identity if world else frames[self.machine.bed]
        tcp_local, up_local = self._tcp, self._up
        tool_tip = tool[:3, :3] @ tcp_local + tool[:3, 3]
        tool_up = tool[:3, :3] @ up_local
        target = bed[:3, :3] @ point + bed[:3, 3]
        target_up = bed[:3, :3] @ normal
        residual = np.empty((9 if rotary else 6)+self.count)
        residual[:3]=(tool_tip-target)*10.;residual[3:6]=(tool_up-target_up)*10.
        if rotary:
            tangent_world = bed[:3, :3] @ tangent
            tool_tangent = tool[:3, :3] @ self.kin.tool_tangent
            residual[6:9]=(tangent_world-tool_tangent)*4.
        else:
            tangent_world = tool_tangent = None
        residual[9 if rotary else 6:]=(q-current)*self._inverse_span*1e-5
        jacobian = None
        if derivatives:
            # Each vector action already includes its complete derivative
            # through the ordered parent chain and pivot translations.
            delta=dt-db
            jacobian=np.empty((len(residual),self.count))
            jacobian[:3]=delta[:,:,0].T*10.
            jacobian[3:6]=delta[:,:,1].T*10.
            if rotary:jacobian[6:9]=-delta[:,:,2].T*4.
            jacobian[9 if rotary else 6:]=self._regularizer.T
        geometry = {'tcp_world': tool_tip, 'target_world': target,
                    'tool_up_world': tool_up, 'normal_world': target_up,
                    'tangent_world': tangent_world, 'tool_tangent_world': tool_tangent,
                    'bed_part_to_world': bed}
        return residual, jacobian, geometry
