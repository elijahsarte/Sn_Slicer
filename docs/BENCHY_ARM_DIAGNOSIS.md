# Upside-down Benchy with a rotating arm — November 6, 2026

The source is `runs/20261106T055903-b70d8436/session.fflog` and its `failure.json`.
Those records are unchanged. The matching model is now
`examples/benchy upsidedown tilted.stl`, copied from Downloads, with SHA-256
`2409235558073698c3af082a2822d78926816fd6b41b4b3679e7cd8e3d4db2c0`.

## Direct answer

The saved arm/nozzle hierarchy was interpreted correctly. The source run failed
before constructing any instruction or testing deposition reachability. Adding
rotational degrees of freedom cannot fix a rejected tetrahedral deformation
because the field-preparation stage does not read machine joints.

The hierarchy is `carriage_x → carriage_y → carriage_z → arm → nozzle`.
The carriage entries are virtual frames with their respective XYZ translations.
The arm has intrinsic local X, Z, Y rotations; the nozzle follows all three.
The saved component origins, rotation pivots and TCP are all zero. Geometry
offsets only position the drawn/collision shapes; they do not set the pivots.
The editor now calls the rotation origin **Pivot x,y,z (local mm)** and explains
that distinction in its tooltip. No input settings were silently changed.

Forward kinematics and a separate general-IK probe both verified nozzle motion
with the arm. The latter produced seven feasible endpoint poses for a requested
part-frame downward normal, with best position error about 2.49e-10 mm. This
probe did not test travel clearance through the complete object.

## Evidence and re-tests

| Test | Result |
| --- | --- |
| Original run | Zero instructions; `FIELD_FOLD` at 129.125 seconds |
| Original split | Recomputed subtraction changed volume by 0.123278756 mm³, causing the split to be abandoned |
| Corrected split | Three chunks; summed volume error 2.58e-7 mm³; pairwise overlap approximately 7.4e-17 mm³; independence predicates pass |
| Curved-contact reproduction | Exact matching leaves 167 fixed vertices; 69 tetrahedra would have all four vertices flattened onto the same plane |
| New chart diagnostic | `FIELD_SUBSTRATE_CHART`, identifying that contradiction and retaining the exact cells/constraints; bounded reproduction took 13.82 seconds |
| Whole-object alternative | 20 deformation candidates tested in 171.56 seconds; no candidate passed supported layer ordering |
| Local repair within that alternative | Full-strength gradient candidate became nonfolding after a maximum correction of about 0.000932 mm, but its first unsupported section was at 7.2 mm; half-strength repair still failed support ordering at 8.8 mm |
| Automated regressions | 103 passed, 7 expected zero-artifact library warnings in 173.15 seconds |

The corrected split exposes a limitation that was previously hidden by the
partition bug: a single flattened attachment chart cannot represent this
particular curved contact. With all four vertex positions fixed to z=0, a
nonzero-volume tetrahedron must collapse. Extra machine rotations cannot change
that mathematical constraint. Additional substrate charts, a different valid
partition, or a curved-layer method is still needed.

## Comparison with main.ipynb

The supplied notebook is a geometric field-to-polar-G-code pipeline. It does not
consume this machine profile. Its export hardcodes C/X/Z/B with 42 mm nozzle
offset compensation, and clamps recovered rotations to -130/+30 degrees. The
app instead composes all configured component transforms and checks actual joint
limits and component/material geometry. All source citations remain in code.

The app also has exact attachment constraints, signed containment, cell-fold and
support-order rejection, collision sweeps, and a deposited-material support test.
The notebook's export skips NaN and negative-Z points; those steps are not a
physical-clearance or complete-material verification. Its currently selected
model is `pi 3mm`; a Benchy-specific offset exists as a commented example. The
notebook has not been run here with the copied Benchy and does not provide a
matching validated printer program for this saved nine-control machine.

Confirmed mismatches fixed in this revision are the point-neighbor support
graph and smoothing neighborhoods. Other deliberate differences, including the
40-evaluation versus 1,000-evaluation deformation budget, rotation clipping,
base constraints and stricter physical checks, are recorded in the core change
history. None of these was an arm-control parsing error.

## Files and reproduction

All new artifacts are under `artifacts/benchy-arm-investigation/`:

- `original-machine.json`, `original-settings.json`: settings read from the source.
- `geometry-chunk-002-report.json`: attachment contradiction and exact locked cells.
- `geometry-whole-field-report.json`: every alternative candidate and predicate.
- `reproductions/*/session.fflog`: complete reproduction state and evaluations.
- `full-tests.txt`: full regression results.
- `before/`: source copies taken before the core changes.

Commands, from the project root:

```powershell
.\.venv\Scripts\python.exe tools\diagnose_benchy_arm.py --phase geometry --chunk chunk-002
.\.venv\Scripts\python.exe tools\diagnose_benchy_arm.py --whole-field --phase geometry
```

The detailed equations, before/after decisions, limits and source references are
in `CORE_ALGORITHM_CHANGES.md`, also available through Help. New runs identify
revision `2026-11-06.1` in both their text journal and full-state record.

**No complete support-free Benchy job has been validated.** These changes fix
specific algorithm bugs and expose the remaining chart limitation; they do not
turn that limitation into a false claim that this machine needs supports or is
unable to reach the part. The original notebook and `Old` directory were not
modified.
