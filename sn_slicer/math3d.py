from __future__ import annotations

import ast
import functools
import math
import operator
from struct import pack, unpack

import numpy as np
from scipy.spatial.transform import Rotation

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
    def evaluate(q):
        result = float(function(float(q)))
        if not math.isfinite(result) or abs(result) > 1e9:
            raise ValueError("Nonfinite or excessive transform value")
        return result
    return evaluate


def unit(v):
    v = np.asarray(v, dtype=float)
    if not v.ndim or not v.shape[-1] or not np.isfinite(v).all():
        raise ValueError("Cannot normalize a nonfinite or invalid vector")
    scale = np.max(np.abs(v), axis=-1, keepdims=True)
    if np.any(scale == 0):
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


def translation(v):
    matrix = np.eye(4)
    matrix[:3, 3] = v
    return matrix


@functools.lru_cache(maxsize=256)
def _rotation_direction(bits):
    direction = unit(unpack("=3d", bits))
    direction.flags.writeable = False
    nonzero = np.flatnonzero(direction)
    return direction, (int(nonzero[0]) if len(nonzero) == 1 else None)


def rotation(axis, degrees, origin=(0, 0, 0)):
    matrix = np.eye(4)
    # Reuse normalization only for exactly the same evaluated direction.
    # User expressions can still change the direction at every joint value.
    direction, fixed = _rotation_direction(pack("=3d", *axis))
    if fixed is not None:
        j, k = (fixed+1)%3, (fixed+2)%3
        angle = np.deg2rad(degrees)*direction[fixed]
        cosine, sine = np.cos(angle), np.sin(angle)
        matrix[j, j] = matrix[k, k] = cosine
        matrix[j, k], matrix[k, j] = -sine, sine
    else:
        matrix[:3, :3] = Rotation.from_rotvec(direction * np.deg2rad(degrees)).as_matrix()
    origin = np.asarray(origin)
    matrix[:3, 3] = origin - matrix[:3, :3] @ origin
    return matrix


def transform_points(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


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
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


def resample(points, spacing):
    points = np.asarray(points, dtype=float)
    result = [points[0]]
    for a, b in zip(points[:-1], points[1:]):
        count = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        result.extend(a + (b-a) * t for t in np.linspace(0, 1, count+1)[1:])
    return np.asarray(result)
