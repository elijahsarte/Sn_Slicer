"""Generate ten additional deterministic multi-axis slicing stress models.

The shared primitive constructors are defined in generate_stress_15.py. These
models are new benchmark geometry and do not extract code from the notebook.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import trimesh
import manifold3d as m

from sn_slicer.geometry import allowed_path, load_document
from sn_slicer.audit import PlanningError
from tools.Examples.generate_stress_15 import (
    TAU,
    beam,
    box,
    cylinder,
    cut,
    loft,
    radial,
    rings_solid,
    tube,
    union,
    bezier,
)

ROOT = Path(__file__).resolve().parents[2]


def model16():
    parts = [box((52, 52, 4), (0, 0, 2)), box((10, 10, 34), (0, 0, 21)),
             box((6, 6, 17), (0, 0, 42.5))]
    for i in range(6):
        a = i * TAU / 6
        start, end = radial(4, a, 17), radial(18, a + .12, 46)
        parts += [
            tube(bezier(start, radial(10, a, 34), radial(24, a + .2, 21), end, 55), 2.5),
            box((7, 7, 6), end + [0, 0, 2]),
        ]
    parts += [tube([radial(18, a, 46) for a in np.linspace(0, TAU, 145)], 2.2, closed=True),
              box((16, 16, 5), (0, 0, 47))]
    return union(parts)


def model17():
    def profile(theta, z):
        phase = .42 * (z - 3) / 55
        radius = 15 + 2.2 * np.cos(5 * (theta - phase)) + .8 * np.cos(9 * theta)
        return np.c_[radius * np.cos(theta), radius * np.sin(theta)]

    body = loft(np.linspace(3, 58, 61), profile, 144)
    parts = [box((44, 44, 4), (0, 0, 2)), body,
             m.Manifold.extrude(m.CrossSection([np.array([[x, y] for x, y in
                 [(13, -2), (24, -2), (24, 2), (13, 2)]])]), 4).translate((0, 0, 54))]
    for i in range(12):
        a = i * TAU / 12
        parts.append(box((4.5, 4.5, 5), radial(14.5, a, 58)))
    return cut(union(parts), [cylinder(3, -1, 64)])


def model18():
    parts = [box((48, 48, 4), (0, 0, 2)), box((8, 8, 69), (0, 0, 38.5))]
    for phase in (0., np.pi):
        t = np.linspace(0, TAU * 2.5, 321)
        path = np.c_[15 * np.cos(t + phase), 15 * np.sin(t + phase), 5 + 22 * t / TAU]
        parts.append(tube(path, 2.2))
    for i in range(6):
        a = i * TAU / 6
        z = 5 + 22 * a / TAU
        parts.append(box((5, 5, 3.2), radial(15, a, z)))
    for z in (8, 30, 52, 74):
        for a in (0., np.pi / 2):
            parts.append(beam((0, 0, z), radial(15, a, z), 2.8))
    return union(parts)


def model19():
    parts = [box((68, 34, 4), (0, 0, 2))]
    for i, x in enumerate((-23, -8, 8, 23)):
        radius = 8 + (i % 2) * 2
        path = np.c_[np.full(101, x), radius * np.cos(np.linspace(0, np.pi, 101)),
                     3 + radius * np.sin(np.linspace(0, np.pi, 101))]
        top = path[-1]
        parts += [
            tube(path, 2.2),
            beam(top, top + [0, 0, 15], 4.2),
            box((8, 7, 4), top + [0, 0, 15]),
            box((4, 4, 18), (x, 0, 14)),
        ]
    return union(parts)


def model20():
    parts = [box((64, 64, 4), (0, 0, 2))]
    for radius, height in ((11, 64), (21, 48), (30, 33)):
        parts.append(cut(cylinder(radius, 3, height, segments=144),
                         [cylinder(radius - 2.2, 2, height + 1, segments=144)]))
    for z in (7, 25, 43):
        for a in np.linspace(0, TAU, 8, endpoint=False):
            parts.append(beam(radial(8, a, z), radial(31, a, z), 2.7))
    for x, y, z in ((11, 0, 65), (-21, 0, 49), (0, 30, 34)):
        parts.append(box((8, 7, 6), (x, y, z)))
    return union(parts)


def model21():
    parts = [box((56, 56, 4), (0, 0, 2)), box((9, 9, 32), (0, 0, 19))]
    for i, phase in enumerate((0., np.pi)):
        t = np.linspace(0, TAU, 385)
        path = np.c_[18 * np.cos(t + phase), 12 * np.sin(2 * t + phase),
                     24 + 8 * np.sin(t + phase)]
        parts.append(tube(path, 2.4, closed=True))
        for j in range(4):
            k = j * 96
            parts.append(box((6, 6, 5), path[k] + [0, 0, 1]))
    for a in np.linspace(0, TAU, 4, endpoint=False):
        start, end = radial(4, a, 25), radial(23, a + .4, 42)
        parts += [tube(bezier(start, radial(15, a, 43), radial(24, a + .4, 35), end), 2.1),
                  box((6, 6, 5), end)]
    return union(parts)


def model22():
    parts = [box((74, 74, 4), (0, 0, 2))]
    for i in range(4):
        a = i * np.pi / 2 + np.pi / 4
        x, y = 24 * np.cos(a), 24 * np.sin(a)
        trunk = box((7, 7, 32), (x, y, 19))
        parts.append(trunk)
        start, end = np.array([x, y, 28.]), np.array([0., 0., 55. + i % 2 * 4])
        parts += [tube(bezier(start, start + radial(9, a + 1.2, 13),
                              end + radial(10, a + .7, -5), end, 57), 2.7),
                  box((9, 9, 5), end)]
    parts += [tube([radial(14, a, 57) for a in np.linspace(0, TAU, 161)], 2.5, closed=True),
              box((18, 18, 6), (0, 0, 57))]
    return union(parts)


def model23():
    parts = [box((58, 58, 4), (0, 0, 2)), box((8, 8, 18), (0, 0, 13))]
    axis = np.array([1., 1., 0.]) / np.sqrt(2)
    center = np.array([0., 0., 38.])
    for i in range(3):
        begin = i * .32
        end_angle = np.deg2rad(148) + begin
        points = []
        for angle in np.linspace(begin, end_angle, 101):
            v = np.array([0., 0., -17.])
            points.append(v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) + center)
        points = np.asarray(points)
        parts += [tube(points, 3.0),
                  box((7, 7, 5), points[0]), box((8, 8, 6), points[-1])]
    parts += [beam((0, 0, 22), (0, 0, 31), 5),
              beam((-21, 0, 4), (21, 0, 4), 3),
              beam((0, -21, 4), (0, 21, 4), 3)]
    return union(parts)


def model24():
    parts = [box((54, 54, 4), (0, 0, 2)), box((8, 8, 56), (0, 0, 32))]
    for phase in (0., np.pi / 2):
        t = np.linspace(0, TAU, 385, endpoint=False)
        path = np.c_[17 * np.cos(t + phase), 17 * np.sin(t + phase),
                     34 + 13 * np.sin(2 * t + phase)]
        parts.append(tube(path, 2.4, closed=True))
    for z in (8, 23, 38, 53):
        for a in (0., np.pi / 2):
            parts.append(beam((0, 0, z), radial(17, a, z), 2.7))
    for i in range(8):
        a = i * TAU / 8
        parts.append(box((5, 5, 4), radial(18, a, 35 + 13 * np.sin(2 * a))))
    return union(parts)


def model25():
    parts = [box((96, 96, 5), (0, 0, 2.5)), cylinder(7, 4, 76)]
    for i, (x, y) in enumerate(((-34, -34), (-34, 34), (34, -34), (34, 34))):
        a = i * np.pi / 2
        parts += [
            box((8, 8, 28), (x, y, 18)),
            tube(bezier((x, y, 28), (x * .9, y * .9, 53),
                        (10 * np.cos(a), 10 * np.sin(a), 54), (0, 0, 58), 65), 2.8),
            tube(bezier((0, 0, 58), (x * .4, y * .4, 71),
                        (x * .9, y * .9, 75), (x, y, 49), 65), 2.4),
            box((10, 10, 7), (x, y, 49)),
        ]
    parts += [tube([radial(27, a, 77 + 3 * np.sin(4 * a))
                    for a in np.linspace(0, TAU, 257)], 2.5, closed=True),
              beam((-27, 0, 77), (27, 0, 77), 3),
              beam((0, -27, 77), (0, 27, 77), 3),
              box((15, 15, 8), (0, 0, 79))]
    return union(parts)


MODELS = [
    (model16, "Alternating curved outriggers and square crown",
     ["curved-to-conventional transitions", "independent branches", "closed rotary crown"]),
    (model17, "Twisted lobed tower with sharp crown tabs",
     ["smooth loft with real corners", "axial hole", "surface-to-surface slicing"]),
    (model18, "Counter-wound twin helices around a square mast",
     ["continuous winding", "coordinated rotary motion", "interrupted winding supports"]),
    (model19, "Four arches with suspended square returns",
     ["arched contours", "underside access", "small and large return gaps"]),
    (model20, "Nested hollow rotary shells with radial ribs",
     ["nested contours", "thin walls", "changing terminal heights"]),
    (model21, "Two closed wavy loops crossed by rising hooks",
     ["multiply connected curves", "loop crossings", "curved-to-cubic terminations"]),
    (model22, "Four diagonal buttresses rejoining a curved crown",
     ["multi-chunk dependencies", "rotated local frames", "shared crown"]),
    (model23, "Oblique-axis elbows with cubic collars",
     ["diagonal-axis tracking", "multiple bend phases", "fixed-frame controls"]),
    (model24, "Intersecting nonplanar closed loops and cross braces",
     ["crossing rotary contours", "per-layer re-evaluation", "shared mast"]),
    (model25, "Joined forest, hooked continuations and warped crown",
     ["high branch count", "rejoining curved paths", "mixed cubic and curved features"]),
]


def generate(target: Path, selected: set[int] | None = None):
    target = allowed_path(target)
    target.mkdir(parents=True, exist_ok=True)
    records = []
    for number, (create, name, targets) in enumerate(MODELS, 16):
        if selected and number not in selected:
            continue
        started = time.perf_counter()
        print(f"Creating {number:02d}: {name}", flush=True)
        solid = create().simplify(.002)
        if solid.status() != m.Error.NoError or solid.is_empty():
            raise ValueError(f"{number:02d}: invalid boolean result: {solid.status()}")
        raw = solid.to_mesh64()
        mesh = trimesh.Trimesh(np.asarray(raw.vert_properties)[:, :3],
                               np.asarray(raw.tri_verts), process=True)
        if mesh.volume < 0:
            mesh.invert()
        shift = -np.r_[mesh.bounds.mean(axis=0)[:2], mesh.bounds[0, 2]]
        mesh.apply_translation(shift)
        if not mesh.is_volume or len(mesh.split()) != 1:
            raise ValueError(f"{number:02d}: expected one watertight connected solid")
        destination = target / f"{number:02d}.stl"
        mesh.export(destination)
        try:
            imported = load_document(destination).mesh
        except PlanningError as exc:
            if exc.code != "OPEN_MESH":
                raise
            mesh.export(destination, file_type="stl_ascii")
            imported = load_document(destination).mesh
        relative_error = abs(imported.volume - mesh.volume) / mesh.volume
        if not imported.is_volume or len(imported.split()) != 1 or relative_error > 2e-5:
            raise ValueError(f"{number:02d}: STL round-trip changed its geometry")
        records.append({
            "id": f"{number:02d}",
            "file": destination.name,
            "name": name,
            "targets": targets,
            "dimensions_mm": imported.extents.tolist(),
            "volume_mm3": float(imported.volume),
            "triangles": len(imported.faces),
            "watertight": bool(imported.is_watertight),
            "connected_solids": len(imported.split()),
            "stl_volume_relative_error": float(relative_error),
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "bytes": destination.stat().st_size,
            "generation_seconds": time.perf_counter() - started,
            "slicing_status": "not yet tested",
        })
        print(f"  {len(imported.faces):,} triangles; {imported.extents.round(2).tolist()} mm; valid", flush=True)
    manifest_path = target / "manifest.json"
    if selected and manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        by_id = {model["id"]: model for model in existing["models"]}
        by_id.update({model["id"]: model for model in records})
        records = [by_id[key] for key in sorted(by_id)]
    manifest = {
        "schema": 1,
        "units": "mm",
        "generator": "tools/Examples/generate_stress_25.py",
        "model_count": len(records),
        "models": records,
        "scope": "Geometry validation only; not a printability or slicing-completion claim.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "examples/stress_25")
    parser.add_argument("--only", nargs="+", type=int)
    args = parser.parse_args()
    if args.only and any(number < 16 or number > 25 for number in args.only):
        parser.error("Model numbers must be from 16 through 25")
    generate(args.output, set(args.only) if args.only else None)


if __name__ == "__main__":
    main()
