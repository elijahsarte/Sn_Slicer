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

import ast
from collections import OrderedDict

import numpy as np

from .math3d import rotation, translation, unit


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
        self._plans = {False: self._make_plan(False), True: self._make_plan(True)}
        self._regularizer = np.diag(1e-5/(kin.maximum-kin.minimum))
        self.affine_translation_axes = self._translation_axes()
        # Certified affine columns are independent of translation coordinates.
        # The relative tool/bed Jacobian changes only with non-affine joints.
        self._affine_inverse_cache = OrderedDict()
        self.single_turn_periods = self._single_turn_periods()

    @staticmethod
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
        rotations = [int(i) for i in active if i not in self.affine_translation_axes]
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
        normal = np.asarray(normal, dtype=float)
        tangent = np.asarray(tangent, dtype=float)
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
            for fraction in (1., .5, .25, .125, .0625):
                trial = q.copy()
                trial[rotations] = np.clip(
                    q[rotations] + fraction*correction,
                    self.kin.minimum[rotations], self.kin.maximum[rotations])
                if np.array_equal(trial, q):
                    continue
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
        pieces = self.kin.operations_at(i, value)
        if len(pieces) == 1:
            return pieces[0]
        matrix = np.eye(4)
        for piece in pieces:
            matrix = matrix @ piece
        return matrix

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

    def _frames(self, q, world=False, derivatives=False):
        """Propagate only tool/bed ancestor frames, plus chain-rule tangents."""
        order, _ = self._plans[world]
        identity = np.eye(4)
        frames = {'world': identity}
        dframes = {'world': np.zeros((self.count, 4, 4))} if derivatives else None
        for name in order:
            component = self._components[name]
            parent = component.parent
            parent_matrix = frames[parent]
            local = self._origins[name]
            axes = self._axis_by_component[name]
            if derivatives and axes:
                dlocal = np.empty((len(axes), 4, 4))
                for offset, i in enumerate(axes):
                    axis_matrix, axis_derivative = self._axis_with_derivative(
                        i, q[i], self.kin.minimum[i], self.kin.maximum[i])
                    if offset:
                        dlocal[:offset] = dlocal[:offset] @ axis_matrix
                    dlocal[offset] = local @ axis_derivative
                    local = local @ axis_matrix
            else:
                for i in axes:
                    local = local @ self._axis_matrix(i, q[i])
            frames[name] = parent_matrix @ local
            if derivatives:
                derivative = dframes[parent] @ local
                if axes:
                    # Each joint is attached to exactly one component, so
                    # the local product adds only these columns. Descendants
                    # still inherit the entire ordered parent derivative.
                    derivative[axes] += parent_matrix @ dlocal
                dframes[name] = derivative

        return frames, dframes

    def part_poses(self, joints):
        """Part-space tool poses for any number, kind and ordering of axes."""
        joints = np.ascontiguousarray(joints, dtype=float)
        # Hold identical coordinates once per batch. Other coordinates still
        # use the compiled user expression and original axis operation order.
        bits = joints.view(np.uint64)
        frames = {'world': np.eye(4)}
        for name in self._plans[False][0]:
            local = self._origins[name]
            for index in self._axis_by_component[name]:
                values = joints[:, index]
                axis_bits = bits[:, index]
                if len(values) and np.all(axis_bits == axis_bits[0]):
                    matrices = self._axis_matrix(index, values[0])
                elif index in self._constant_axis:
                    matrices = self._constant_axis[index]
                else:
                    matrices = np.empty((len(values), 4, 4))
                    for row, value in enumerate(values):
                        matrices[row] = self._axis_matrix(index, value)
                local = local @ matrices
            frames[name] = frames[self._components[name].parent] @ local
        # A fixed chain may never have needed a batch dimension.
        tool = np.broadcast_to(frames[self.machine.tool], (len(joints), 4, 4))
        bed = np.broadcast_to(frames[self.machine.bed], tool.shape)
        inverse_rotation = bed[:, :3, :3].swapaxes(1, 2)
        tip = tool[:, :3, :3] @ self._tcp + tool[:, :3, 3]
        up = tool[:, :3, :3] @ self._up
        points = (inverse_rotation @ (tip-bed[:, :3, 3])[..., None])[..., 0]
        normals = (inverse_rotation @ up[..., None])[..., 0]
        return points, normals

    def calculate(self, q, point, normal, tangent, current, rotary=False, world=False, derivatives=True):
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
        frames, dframes = self._frames(q, world, derivatives)
        identity = np.eye(4)
        tool = frames[self.machine.tool]
        bed = identity if world else frames[self.machine.bed]
        tcp_local, up_local = self._tcp, self._up
        tool_tip = tool[:3, :3] @ tcp_local + tool[:3, 3]
        tool_up = tool[:3, :3] @ up_local
        target = bed[:3, :3] @ point + bed[:3, 3]
        target_up = bed[:3, :3] @ normal
        values = [(tool_tip-target)*10., (tool_up-target_up)*10.]
        if rotary:
            tangent_world = bed[:3, :3] @ tangent
            tool_tangent = tool[:3, :3] @ self.kin.tool_tangent
            values.append((tangent_world-tool_tangent)*4.)
        else:
            tangent_world = tool_tangent = None
        values.append((q-current)/(self.kin.maximum-self.kin.minimum)*1e-5)
        residual = np.concatenate(values)
        jacobian = None
        if derivatives:
            dtool = dframes[self.machine.tool]
            dbed = np.zeros_like(dtool) if world else dframes[self.machine.bed]
            dtip = np.einsum('ijk,k->ij', dtool[:, :3, :3], tcp_local) + dtool[:, :3, 3]
            dtarget = np.einsum('ijk,k->ij', dbed[:, :3, :3], point) + dbed[:, :3, 3]
            dup = np.einsum('ijk,k->ij', dtool[:, :3, :3], up_local)
            dtarget_up = np.einsum('ijk,k->ij', dbed[:, :3, :3], normal)
            rows = [(dtip-dtarget)*10., (dup-dtarget_up)*10.]
            if rotary:
                dtan = np.einsum('ijk,k->ij', dtool[:, :3, :3], self.kin.tool_tangent)
                dtarget_tan = np.einsum('ijk,k->ij', dbed[:, :3, :3], tangent)
                rows.append((dtarget_tan-dtan)*4.)
            rows.append(self._regularizer)
            jacobian = np.concatenate(rows, axis=1).T
        geometry = {'tcp_world': tool_tip, 'target_world': target,
                    'tool_up_world': tool_up, 'normal_world': target_up,
                    'tangent_world': tangent_world, 'tool_tangent_world': tool_tangent,
                    'bed_part_to_world': bed}
        return residual, jacobian, geometry
