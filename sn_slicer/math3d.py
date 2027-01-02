from __future__ import annotations

import ast
import functools
import math
import operator
from struct import pack, unpack

import numpy as np
from scipy.spatial.transform import Rotation
from .performance import timed

# Roundoff floor for part-space motion in millimetres. This is deliberately
# independent of the configured chord tolerance, layer height, and line width.
PATH_POSITION_EPSILON = 1e-8

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
_FUNCS = {n: getattr(math, n) for n in ("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sqrt", "radians", "degrees", "exp", "log")}
_FUNCS.update(abs=abs, min=min, max=max)


@functools.lru_cache(maxsize=4096)
def expression(text: str):
    if len(text) > 256:
        raise ValueError("Transform expression exceeds 256 characters")
    tree = ast.parse(text, mode="eval")
    if len(list(ast.walk(tree))) > 80:
        raise ValueError("Transform expression is too complex")

    def compile_node(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            value = float(n.value)
            return lambda q: value
        if isinstance(n, ast.Name) and n.id in ("q", "pi", "e"):
            return (lambda q: q) if n.id == "q" else (lambda q: getattr(math, n.id))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            operand = compile_node(n.operand)
            return (lambda q: -operand(q)) if isinstance(n.op, ast.USub) else operand
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            left, right, op = compile_node(n.left), compile_node(n.right), _OPS[type(n.op)]
            def binary(q):
                a, b = left(q), right(q)
                if isinstance(n.op, ast.Pow) and abs(b) > 16:
                    raise ValueError("Expression exponent exceeds 16")
                return op(a, b)
            return binary
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            args, fn = [compile_node(x) for x in n.args], _FUNCS[n.func.id]
            return lambda q: fn(*(x(q) for x in args))
        raise ValueError("Use only q, pi, e, arithmetic and supported math functions")

    function = compile_node(tree.body)
    # Constant expressions are evaluated once when they are valid. Invalid
    # constants retain the original deferred domain-error behavior.
    if not any(isinstance(n, ast.Name) and n.id == 'q' for n in ast.walk(tree)):
        try:
            constant = float(function(0.))
            if math.isfinite(constant) and abs(constant) <= 1e9:
                return lambda q: constant
        except (ValueError, OverflowError, ZeroDivisionError, TypeError):
            pass
    if isinstance(tree.body, ast.Name) and tree.body.id == 'q':
        def identity(q):
            result = float(q)
            if not math.isfinite(result) or abs(result) > 1e9:
                raise ValueError("Nonfinite or excessive transform value")
            return result
        return identity
    def evaluate(q):
        result = float(function(float(q)))
        if not math.isfinite(result) or abs(result) > 1e9:
            raise ValueError("Nonfinite or excessive transform value")
        return result
    return evaluate


@functools.lru_cache(maxsize=4096)
def batch_expression(text):
    """Compile a restricted, total-on-finite-domain NumPy expression.

    Unsupported operations (including variable division/power and domain
    sensitive functions) use the scalar interpreter. No Python eval.
    """
    def compile_node(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int,float):
            v=float(n.value)
            return lambda q:v
        if isinstance(n,ast.Name):
            if n.id=='q': return lambda q:q
            if n.id in ('pi','e'):
                v=getattr(math,n.id);return lambda q:v
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
            f=compile_node(n.operand)
            return (lambda q:-f(q)) if isinstance(n.op,ast.USub) else f
        if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)):
            if isinstance(n.op,ast.Div) and not (isinstance(n.right,ast.Constant) and type(n.right.value) in (int,float) and n.right.value!=0):raise ValueError
            a,b=compile_node(n.left),compile_node(n.right);op=_OPS[type(n.op)]
            return lambda q:op(a(q),b(q))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('sin','cos','radians','degrees','abs') and len(n.args)==1 and not n.keywords:
            f=compile_node(n.args[0]);op={'sin':np.sin,'cos':np.cos,'radians':np.deg2rad,'degrees':np.rad2deg,'abs':np.abs}[n.func.id]
            return lambda q:op(f(q))
        raise ValueError
    try:
        expression(text) # enforce the same grammar/complexity limits
        return compile_node(ast.parse(text,mode='eval').body)
    except (ValueError,TypeError,OverflowError):return None


def unit(v):
    v = np.asarray(v, dtype=float)
    if v.shape == (3,):
        # The overwhelmingly common case: avoid four tiny NumPy reductions
        # and intermediate arrays. Scaling still protects extreme magnitudes.
        x, y, z = v.tolist()
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError("Cannot normalize a nonfinite or invalid vector")
        scale = max(abs(x), abs(y), abs(z))
        if scale == 0:
            raise ValueError("Cannot normalize a zero vector")
        x, y, z = x/scale, y/scale, z/scale
        length = math.sqrt(x*x+y*y+z*z)
        return np.array((x/length, y/length, z/length))
    if not v.ndim or not v.shape[-1]:
        raise ValueError("Cannot normalize a nonfinite or invalid vector")
    scale = np.max(np.abs(v), axis=-1, keepdims=True)
    if not np.isfinite(scale).all():
        raise ValueError("Cannot normalize a nonfinite or invalid vector")
    if (scale == 0).any():
        raise ValueError("Cannot normalize a zero vector")
    scaled = v / scale
    return scaled / np.linalg.norm(scaled, axis=-1, keepdims=True)


def build_alignment_vectors(directions,max_angle=180.):
    """Shortest direction-to-Z rotations, including the antiparallel case.

    A direction exactly opposite Z has a zero cross product but requires a
    half-turn. X is a deterministic perpendicular axis in that singular case.
    The angle cap is applied after resolving the actual angle.
    """
    direction=unit(np.asarray(directions,dtype=float))
    axes=np.cross(direction,[0.,0.,1.]);sine=np.linalg.norm(axes,axis=-1)
    angle=np.minimum(np.arctan2(sine,direction[...,2]),np.deg2rad(max_angle))
    safe=np.maximum(sine,1e-15)
    axis=axes/safe[...,None]
    opposite=(sine<=1e-15)&(direction[...,2]<0)
    axis=np.where(opposite[...,None],np.array([1.,0.,0.]),axis)
    return axis*angle[...,None]


_IDENTITY4 = np.eye(4)
_IDENTITY4.flags.writeable = False


def translation(v):
    matrix = _IDENTITY4.copy()
    matrix[:3, 3] = v
    return matrix


@functools.lru_cache(maxsize=256)
def _rotation_direction(bits):
    direction = unit(unpack("=3d", bits))
    direction.flags.writeable = False
    nonzero = np.flatnonzero(direction)
    return direction, (int(nonzero[0]) if len(nonzero) == 1 else None)


def rotation(axis, degrees, origin=(0, 0, 0)):
    matrix = _IDENTITY4.copy()
    # Reuse normalization only for exactly the same evaluated direction.
    # User expressions can still change the direction at every joint value.
    direction, fixed = _rotation_direction(pack("=3d", *axis))
    if fixed is not None:
        j, k = (fixed+1)%3, (fixed+2)%3
        angle = math.radians(degrees)*direction[fixed]
        cosine, sine = math.cos(angle), math.sin(angle)
        matrix[j, j] = matrix[k, k] = cosine
        matrix[j, k], matrix[k, j] = -sine, sine
    elif abs(degrees)>36000.:
        # Retain original large-angle reduction on extreme machine ranges.
        matrix[:3,:3]=Rotation.from_rotvec(direction*np.deg2rad(degrees)).as_matrix()
    else:
        # Unit quaternion of a known rotation direction; no generic SciPy
        # array-API dispatch or rotation object for a single rigid primitive.
        # The diagonal form also remains stable for half-turns.
        half=math.radians(degrees)*.5
        sine=math.sin(half);w=math.cos(half)
        x,y,z=direction.tolist();x*=sine;y*=sine;z*=sine
        xx,yy,zz,ww=x*x,y*y,z*z,w*w
        xy,xz,yz=x*y,x*z,y*z
        wx,wy,wz=w*x,w*y,w*z
        matrix[:3,:3]=((xx-yy-zz+ww,2*(xy-wz),2*(xz+wy)),
                       (2*(xy+wz),-xx+yy-zz+ww,2*(yz-wx)),
                       (2*(xz-wy),2*(yz+wx),-xx-yy+zz+ww))
    # A zero pivot contributes an exactly zero translation.
    if any(origin):
        origin = np.asarray(origin)
        matrix[:3, 3] = origin - matrix[:3, :3] @ origin
    return matrix


def transform_points(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def rigid_inverse(matrix):
    """Exact inverse of a proper rigid 4x4 SE(3) matrix without LAPACK LU."""
    out = np.empty((4, 4), dtype=float)
    rt = matrix[:3, :3].T
    out[:3, :3] = rt
    out[:3, 3] = -(rt @ matrix[:3, 3])
    out[3, 0] = out[3, 1] = out[3, 2] = 0.0
    out[3, 3] = 1.0
    return out


def rigid_inverse_point(matrix, point):
    """Map one 3D point through the inverse of a rigid 4x4 SE(3) matrix."""
    return matrix[:3, :3].T @ (point - matrix[:3, 3])


def frame(origin, normal):
    z = unit(normal)
    helper = np.array([1., 0, 0]) if abs(z[0]) < 0.8 else np.array([0., 1, 0])
    x = unit(np.cross(helper, z))
    y = np.cross(z, x)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((x, y, z))
    matrix[:3, 3] = origin
    return matrix


def angle(a, b):
    cosine = float(np.dot(unit(a), unit(b)))
    return math.degrees(math.acos(max(-1., min(1., cosine))))


def _resample_scalar(points, spacing):
    result = [points[0]]
    for a, b in zip(points[:-1], points[1:]):
        count = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        result.extend(a + (b-a) * t for t in np.linspace(0, 1, count+1)[1:])
    return np.asarray(result)


@timed("contours.resample")
def resample(points, spacing):
    """Subdivide the original edges without per-edge Python sampling loops.

    Keep scalar norm/ceil decisions near integer thresholds, and preserve
    linspace's final endpoint arithmetic (including repeated vertices).
    Large outputs are filled in bounded blocks, not a dense edge/sample grid.
    """
    points = np.asarray(points, dtype=float)
    if len(points) < 2 or points.ndim != 2 or not np.isfinite(spacing) or spacing <= 0:
        return _resample_scalar(points, spacing)
    if len(points)==2:
        a,b=points;delta=b-a
        count=max(1,int(np.ceil(np.linalg.norm(delta)/spacing)))
        if count<=65536:
            result=np.empty((count+1,points.shape[1]),dtype=float);result[0]=a
            if count==1:result[1]=a+delta
            else:result[1:]=a+delta*np.linspace(0,1,count+1)[1:,None]
            return result
    delta = np.diff(points, axis=0)
    ratios = np.linalg.norm(delta, axis=1)/spacing
    if not np.isfinite(ratios).all() or np.max(ratios, initial=0.) >= 2**50:
        return _resample_scalar(points, spacing)
    counts = np.maximum(1, np.ceil(ratios)).astype(np.int64)
    # BLAS dot and row-wise reduction may differ by a few ulps. The only
    # affected discrete decisions are within this conservative boundary band.
    near = (ratios > 1-1e-12) & (np.abs(ratios-np.rint(ratios)) <= 1e-12*np.maximum(1.,ratios))
    for i in np.flatnonzero(near):
        counts[i] = max(1, int(np.ceil(np.linalg.norm(delta[i])/spacing)))
    ends = np.cumsum(counts)
    result = np.empty((int(ends[-1])+1, points.shape[1]), dtype=float)
    result[0] = points[0]
    if np.all(counts == 1):
        result[1:] = points[:-1]+delta
        return result
    starts = ends-counts
    steps = 1./counts
    for start in range(0, int(ends[-1]), 65536):
        stop = min(start+65536, int(ends[-1]))
        sample = np.arange(start,stop)
        edge = np.searchsorted(ends,sample,side='right')
        offset = sample-starts[edge]+1
        t = offset*steps[edge]
        t[offset==counts[edge]]=1.
        result[start+1:stop+1] = points[edge]+delta[edge]*t[:,None]
    return result
