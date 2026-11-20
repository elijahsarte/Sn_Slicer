# Core algorithm changes — revision 2026-11-20.93

All changes below are based **only** on the supplied `Five Axis Slicer(7).zip`. `main.ipynb` and `Old/` were not modified.

## Source of truth: failed run 20261119T053125-9a0210e0

- Source: `runs/20261119T053125-9a0210e0/failure.json`, `events.jsonl`, `chunk-004.snpaths` inside the supplied archive.
- `NO_DEPOSITION_ROUTE` at chunk-004, layer 44, path/contour 197, 89,785 printed instructions; point 116. Two subdivision levels ended with a mapped segment approximately `8.58e-9 mm` long. This is a path-resolution problem, not proof of machine unreachability.
- Reading exact raw `197/points.npy` and `197/mapped_source.npy` from `chunk-004.snpaths` revealed 247 edges, including 66 edges shorter than 1 µm. Five connected runs occupy only 1.8400, 1.4808, 1.3806, 1.3142, and 1.2834 µm of mapped arc respectively. The same file supplies the actual original volume-scale corrections.

## Numerical path recovery (`sn_slicer/path_roundoff.py`)

**Previous behavior:** only edges shorter than the global `1e-8 mm` arithmetic epsilon were eligible for roundoff conservation. An approximately 9-nm edge could still reach IK/contact routing, where contact witnesses become numerically ill-conditioned and bounded subdivision cannot help.

**New behavior:** classify sub-resolution edges as negligible only when their *individual mapped chord* is shorter than

`max(PATH_POSITION_EPSILON, min(1e-6 mm, 0.001*chord_tolerance, 0.001*position_tolerance, 0.0001*line_width))`.

For each *maximal connected run* of such edges, refuse compaction unless **all three** pass: the total mapped arc, total source arc, and filament-equivalent source length are each no greater than

`max(edge_cutoff, min(1e-5 mm, 0.1*chord_tolerance, 0.1*position_tolerance, 0.01*line_width))`.

Filament-equivalent length uses the larger of nominal filament density and the retained adjacent edge's volume-corrected density, so a near-zero geometric edge cannot disguise a large extrusion. Transfer **100% of omitted extrusion** into the adjacent retained edge. Crucially the retained segment still passes the slicer's ordinary IK, collision, executed-pose, and real-deposited-material support checks; neither nominal source geometry nor higher flow receives a physical-safety exemption. Long collapsed source intervals, excessive deposited flow, and wholly collapsed meaningful contours still fail closed with `MAPPED_PATH_COLLAPSE`.

The original contour is stored compactly as a new, immutable numerical fixture in `tests/fixtures/run_20261119_chunk004_contour197_roundoff.npz`. The regression confirms exactly 66 omitted edges, 181 retained edges, five bounded transfer runs and total extrusion conservation to floating precision. This is a direct contour-level correction, **not proof that the entire long job completes**, because no full kinematic replay was performed in this execution environment.

## Certified repeated-layer printer instruction commits

**Previous behavior:** the `fast_slicing` presentation/optimization flag disabled homogeneous region identification and the certified instruction-cycle copy path, even when the independently configured `instruction_shortcut_version` allowed it. In the recorded failed run, `fast_slicing` was off. The UI also treated some chunks as pending a single visualization commit while emitting their ordinary instructions, and could show duplicate completion toolpaths.

**New behavior:** derive homogeneous geometry regions and consider the existing **physical certificate** when `instruction_shortcut_version` allows it, regardless of `fast_slicing`. Preserve all of the certificate's independent checks (closed joint cycle, exact topology/frame invariance, material support, reachable poses, old-material and machine-component separation). When certified, expand the compact recipe into the actual `plan.instructions`, commit its real bead material into world/support state, then emit one `instruction_cycle` event representing all already-written printer commands. Index this one block at the *commit event*, causing an instantaneous instruction-count jump and matching toolpath display; the `chunk_complete` event is purely a lifecycle marker and does not replay a second copy. This path does not apply if the certificate is declined or machine constraints are unsuitable.

Files: `sn_slicer/planner.py`, `sn_slicer/instruction_shortcuts.py`, `sn_slicer/preparation.py`, `sn_slicer/gui.py`, `sn_slicer/replay_view.py`, `sn_slicer/ui_data.py`.

## v14: independent attached-chunk machine programmes and curved virtual substrates

**Previous behavior (v13):** concurrent workers completed only immutable mapped toolpath
geometry (`.snpaths`). When the main planner eventually reached an attached
chunk, it repeated the *entire* joint-space IK, route, support and collision
planning sequence. The parallel indicator became a completed toolpath only after
slow, sequential instruction generation, even when the worker had completed the
geometry well in advance. v13 deliberately did not pretend those paths were
print-ready instructions.

**New independent geometric reference frame:** decomposition already supplies
a fixed, proper rigid transform `T_chunk_to_part`, the child solid, a set of
attachment contacts, and an exact parent-substrate triangle mesh transformed
into child coordinates (the rod-on-cylinder saddle example). For every accepted
attached worker, `virtual_parent()` verifies proper rigid attachment and
bounded contact-to-parent-mesh distance. It transforms the original *curved*
mesh back into the common part frame. It does **not** replace the contact with
a tangent plane, horizontal disk, simplified radius, or the printer's normal
build plate. Thus the saddle is the original intersection/interface, not a
flat approximation.

**Isolated machine program:** the geometry worker runs `Planner` again, but in
an independent process and with only its own chunk selected. The virtual parent
is added both to `MaterialSupport.substrates` and as an ideal parent solid in
the collision world. The normal kinematic chain and **every configured axis**
are retained. For an instruction with joint vector `q`, the invariant is

`x_part = inverse(T_bed_world(q)) @ x_tip_world(q)`

and its deposition normal is compared to the bed-frame transformed target
normal using the existing physical quality checks. The worker runs the original
IK, sweeps, true support, flow, and extrusion machinery. It saves *full*
`Instruction` objects including joint values, movements, feed times, extrusion,
role, layer, and source-contour provenance as an immutable `.snmotion` archive.
The archive is bound by hashes to the source document, machine configuration,
settings, exact precomputed paths, the child's local mesh, parent interface,
attachment transform and contact points.

**Dependency and incorporation:** `SiblingScheduler` schedules these chunks as
whole units only after their declared dependencies. The main planner chooses
a real collision-checked machine route from the *current* printer pose to the
first saved extrusion's actual starting posture. That route can include bed
rotation; it is represented by explicit commanded joints, not an assumed
coordinate-frame teleportation. Because the worker uses the same `to_part`
frame and the same machine FK, saved deposition targets are in the correct
part coordinates without reprojecting the saddle onto the parent. The main
planner checks every proposed fixed joint/filament instruction against actual
material in a **shadow copy** of collision occupancy and support indices,
including swept nozzle/components, normal quality, limits, material support,
bridges and deposition footprints. This verification does not run fresh IK or
regenerate the saved toolpath. It uses source-path-frozen material support,
preventing each subdivision of a wall from supporting itself.

Only if every command passes are original saved instructions appended *as a
single block*, and the preverified material model published atomically to the
live planner. `instruction_cycle` then renders the complete orange deposition
and replay instruction-count jump **after** those material and instructions
have been committed. The exact block is journaled for replay/resume, while the
source-contour hash retains normal provenance. An invalid preplan, unavailable
arrival route, changed sibling obstruction, unsupported child or incoherent
interface rejects the copy, emits a bounded reason and falls back to standard
ordered physical planning from the worker's already-completed geometry. Such a
rejection is not a global slicing failure. Reuse is intentionally **conditional**:
no software can guarantee that a speculative ideal-parent program is safe
against unobserved/intervening deposited material without this check.

Files: `sn_slicer/isolated_motion.py` (new), `sn_slicer/planner.py`,
`sn_slicer/preparation.py`, `sn_slicer/layer_schedule.py`,
`sn_slicer/parallel_preview.py`, `sn_slicer/algorithm.py`,
`tests/test_parallel_saddle_isolation_v14.py` (new).

**Validation and remaining limitations:** five isolated-machine tests exercise
curved-substrate frame preservation, nonrigid rejection, stale archive rejection,
full command serialization, and shadow material acceptance versus rejection.
The new program cannot be claimed to have finished the November 19 complete
machine slice in this Linux runner, because optional `rtree`, `manifold3d`,
and the GUI/mesh native runtime are unavailable. Verification at insertion can
still take measurable time proportional to the candidate instruction count,
so "instantaneous" describes the subsequent **actual instruction append and
visual progress jump**, not a guarantee of zero elapsed time between parent
completion and the required physical verification. Further optimization can
speculatively compare expected parent occupancy with actual deposits as the
parent is created; no unsafe physical checks are disabled here.

## Replay and view

Replay's presentation timestamps are now compressed: recorded delays, pauses, hangs and overnight waits contribute at most `1/30 s` between consecutive presentation events. Forensic original event elapsed times remain unchanged. The scrubber shows committed `current / total instructions`, supported for both live and full-state replay indexing. The viewport gains an object-relative camera orientation lock and automatic temporary lock while any viewport mouse button is held, using the actual configured bed transform (not assuming fixed Z). Related actions are grouped into View submenus. Files: `sn_slicer/replay_timing.py`, `camera_lock.py`, `ui_data.py`, `gui.py`.

## Validation and limitations

- Source compilation, numerical contour regression and pause/camera mathematical tests are run separately; detailed results included in the delivered patch notes.
- No full GUI/end-to-end replay or 89,785-instruction reslicing verification was possible in the available Linux environment (PySide6, pyvista, and manifold3d dependencies not installed).
- A proven *physical* support shortage or genuinely impossible arrival can still produce `NO_DEPOSITION_ROUTE` after this numerical fix; such errors must remain visible, not suppressed.
