# Sn Slicer v14 — independent curved-substrate machine planning

## Base and update format

This is a **replacement-files ZIP** to extract over your existing v13-updated project. All revised source is derived exclusively from the user-supplied **`Five Axis Slicer(7).zip`** and its v13 changes. No prior numbered slicer archives were used. Do not run files from the patch ZIP in isolation; preserve the rest of your project. Neither `main.ipynb` nor anything under `Old/` is included or modified.

## What v13 was missing

The old workers computed only finished *mapped geometry* (`.snpaths`). They could not provide joint-space instruction streams because the authoritative IK, collision, support, travel and extrusion planner was exclusively sequential. Their colored geometry completion was **not** a machine program. That is why the UI did not jump to orange at parent completion.

## v14 changes

1. **Worker-local complete printer plan.** For every certified attached chunk, its independent worker first saves the mapped contours and then runs the **real** `Planner` against an assumed-complete parent. It calculates actual per-axis joint states, carriage/bed rotations, travel/retraction, flow, per-move durations, collision sweeps, material support and deposited geometry. Output is a `.snmotion` archive with complete instructions and contour provenance, **not** just geometry. Preparation stays concurrent with root/other independent chunks.
2. **Actual curved interface as its virtual bed.** The worker uses the chunk's precise parent-substrate triangle mesh, exact attachment samples and rigid `to_part` frame. It never flattens the saddle or assumes that a horizontal ordinary bed is the child's build surface. Deposition is validated in the true physical part/bed machine transform.
3. **Checked reorientation into the saved plan.** Once the recorded predecessor completes, a real collision-checked `_travel_routes()` path repositions the arbitrary configured machine joints, including bed rotary joints, to the isolated program's starting pose. No imaginary frame teleportation occurs.
4. **Precomputed machine-instruction paste.** A transactionally separate collision/support model verifies the precomputed fixed instructions against **actual** deposited parent/sibling material, without rerunning IK and without overwriting live state. When valid, the main planner directly extends its real instruction array with the worker's exact instructions and installs the already-validated material state. It then publishes a **single** full-chunk visual/replay instruction jump. Colored worker indicators disappear when the real orange material appears. No display jump precedes program/material commit.
5. **Conservative fallback.** If the speculative ideal parent differs in a way that invalidates the program, if the connection pose is unreachable, if geometry/machine/settings changed, or if a new collision/support problem exists, the normal sequential planner uses the **already-prepared geometry**. A declined speculative certificate is explicitly **not** logged as a fatal slicing error.
6. **Dependency order and recovery.** Attached chunks use whole-chunk, prerequisite-complete scheduling when full instruction preplanning is active, rather than unsafe partial-layer interleaving. Instructions and material are journaled for replay and resume; code revision and algorithm record updated.

## Honest constraints

- A full instruction program **is** computed independently and ahead of time, but it remains a *candidate* until the actual support geometry and entry transition have been checked. Entire-mesh occupancy and possible sibling changes prevent safe unconditional raw paste. The extra **verification** still scans instructions; **the final append and visual jump** are discontinuous. No IK or path regeneration occurs for an accepted copied block.
- For a genuinely unsupported/colliding child, an invalid attachment, or bounded worker search exhaustion, ordinary ordered planning is retained. No safety checks were relaxed to force an orange result.
- This environment cannot run the original full 89,785+ instruction job or the GUI because optional native `rtree`, `manifold3d` and `pyvista` libraries are not installed, and package installation is unavailable. Thus the actual user model's end-to-end result and timing **remain unverified**.

## Validation executed

- `python -m compileall -q sn_slicer` passed.
- `pytest -q tests/test_parallel_saddle_isolation_v14.py tests/test_replay_camera_and_run_roundoff_v13.py`: **11 passed** (one harmless unknown `qt_api` pytest-config warning). The new suite covers preserved 3D curvature and rigid transforms, refusal of invalid transforms, hash rejection of stale archives, complete instruction serialization, atomic material staging and conservative rejection, and committed instruction-before-visual ordering.

## Replacement/new files

`sn_slicer/isolated_motion.py` (new), `sn_slicer/planner.py`, `sn_slicer/preparation.py`, `sn_slicer/layer_schedule.py`, `sn_slicer/parallel_preview.py`, `sn_slicer/algorithm.py`, `docs/CORE_ALGORITHM_CHANGES.md`, `tests/test_parallel_saddle_isolation_v14.py` (new), `PATCH_NOTES_v14.md` (new).
