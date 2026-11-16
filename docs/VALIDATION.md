# Validation

## Example-suite measurements and internal rename — November 6, 2026

Final current-source result: **160 passed, 7 existing warnings in 210.88 seconds**
(`artifacts/sn-slicer-regression-release.txt`). The endpoint winding optimization
also passes an ordered-candidate equivalence comparison; its controlled workload
reduces CPU time by 11.25× while returning the same 81 candidates and scores.
The index and endpoint numbers are microbenchmarks, not full-model speed claims.

All **25 models / 99 attempts** are compiled. Three models meet the threshold,
three have complete reconstructions below it, and nineteen have no complete
validated reconstruction. All fifteen adversarial stress models remain in the
last category. The all-model 98% requirement is **not achieved**.

One queued refinement started during migration with active revision .15. The
actual path/revision/hashes in its record are correct; a recovered 53-file source
snapshot matches every recorded hash. The harness now freezes source before
dispatch and verifies the loaded package path. See
`artifacts/quality_98/migration-source-15/source-proof.json`; original measurements
and output files were preserved.

The surface-distance follow-up removes lexicographic stride aliasing without
changing deposited material or IoU. Full-set queries match SciPy's directed
Hausdorff on the regression fixtures. The retained hub resimulation keeps its
exact IoU and exposes small interior pores at the new worst-distance pair;
the reconstructed cross-section and area differences are saved with the report.

The follow-up full run exposed an intermittent GUI construction failure:
`addMenu(text)` yielded a `QOffscreenSurface` wrapper in place of a `QMenu`
after OpenGL context teardown. Menus and the menu bar now have explicit typed
construction and retained Python ownership. A regression recycles offscreen
surfaces and repeatedly creates/closes the native window. The targeted GUI and
surface group passed **15 tests**. The failed run is preserved in
`artifacts/sn-slicer-regression-final.txt`.

**150 passed, 7 existing warnings in 255.51 seconds** after migrating the active
package, launcher, subprocess imports, test patches and output names to
`sn_slicer` / `sn-slicer`. Both installed and module CLI help pass; importing
outside the workspace uses the new editable installation. `pip check` reports
no broken requirements. The original notebook hash is unchanged and all source
attribution lines were compared against the pre-migration archive.

Seven compatibility regressions save a genuine slice, open current/legacy
filename families and resume from an earlier verified boundary without changing
the source files. A separate actual interrupted hook replay restores **4,593
instructions**, validates its regenerated geometry checkpoint, continues **27
instructions**, then stops by intentional cancellation. The complete legacy
cylinder job also opens with the matching model hash. Evidence is under
`artifacts/quality_98/native-compatibility`.

The [example measurement report](../artifacts/quality_98/REPORT.md) and
[Excel workbook](../outputs/quality_98_20261106/Slicing_Quality_Results.xlsx)
cover all 25 STLs and retain every attempt. Complete jobs are reloaded before
independent joint/time/extrusion reconstruction; overlap uses SciPy Jaccard on a
recorded common grid. Partial material cannot pass. The all-model 98% target
remains unmet; geometry-preparation and bounded-search failures remain explicit.
Generated printer jobs and reconstructed STL copies are in
`sliced_models/quality_98`, with a measurement manifest.

The controlled thin-rib test improves **78.2030% → 98.2945%** using identical
machine/process settings and the same bead model. The exact collision-index
microbenchmark improves **14.30× CPU time**, not total application speed.
[The detailed core change log](CORE_ALGORITHM_CHANGES.md) gives the equations,
acceptance checks, source citations and limitations for every algorithm change.

## Rotating-arm Benchy preparation — November 6, 2026

**103 passed, 7 warnings in 173.15 seconds**. New tests reproduce the actual copied Benchy partition, prove the arm/nozzle forward-kinematics interpretation, exercise point-neighbor paths, rigid and extremely thin-cell gradient solves, constrained untangling, locked curved-contact charts, and retention of the linear candidate after a rejected quartic refinement. The seven warnings are trimesh mass-property calculations on numerical zero-volume boolean artifacts; those artifacts are explicitly logged and discarded and final volume conservation is independently asserted.

The original run contained zero instructions and failed during field construction. Corrected decomposition conserves volume within 2.58e-7 mm³ and has negligible overlap. A bounded re-test identifies 69 fixed cells that cannot be flattened into one attachment chart. A separate whole-object search tested 20 candidates, including successful local cell repairs, but still failed supported ordering. No complete support-free Benchy job or reconstruction similarity result is claimed. See [the exact investigation](BENCHY_ARM_DIAGNOSIS.md) and [the core change log](CORE_ALGORITHM_CHANGES.md).

## Save-time classifications and multiple connections — November 6, 2026

**95 tests passed in 150.13 seconds** on Windows. The final focused presentation/override checks also passed (3 tests). Coverage includes default-off fatal saving, blocked and explicitly overridden fatal saves, acknowledged collision warnings, no automatic verification after edits, multiple physical connections and reciprocal loops, retained independent nozzle rotation, incorrect-pivot detachment, descriptive zero-direction errors, and preserving the displayed machine when an overridden configuration cannot be animated. A separate native Qt check verified attachment renaming/removal and dynamic choices without starting verification.

Physical connections are checked constraints over the existing single-reference forward kinematics; this is not closed-loop mechanism solving or a continuous-motion proof. Checks run on Save only and report bounded coverage. Undefined motion and disconnection are fatal; collision and incomplete coverage are warnings. Structural/schema errors still require correction. GUI provenance filtering leaves source citations and raw logs intact. The original notebook SHA-256 remains unchanged.

## Earlier attachment and machine verification update (historical)

87 tests passed in 130.98 seconds. New tests cover parent-motion inheritance with independent nozzle rotation, a detached arm/nozzle counterexample, collisions that require two controls, articulation interference despite contact exemptions, exhausted budgets, disabled collision checks, live attachment editing, automatic verification after adding/removing motions, safe cancellation and saving with warning acknowledgement. Native captures and exact poses are in artifacts/interface/attachments/. The existing parent graph, forward kinematics and component collision checks are reused; printer planning checks remain mandatory.

## Interface update — November 5, 2026

76 tests passed in 121.97 seconds after the viewport/editor changes. Added checks exercise native styling, editable sidebar values, dynamic parent options, bed-origin axes with zoom-dependent spacing, and animated virtual-carriage previews. Targeted GUI checks also pass after preview cleanup and native choice-editor refinements. A native interface capture is retained at artifacts/interface/native-ui.png.

## November 5, 2026

**74 passed in 157.67 seconds**, Python 3.12 on Windows. This includes independent execution of saved printer programs, actual deposited-material support, bounded bridges, unreachable orientations, rotary prealignment, mixed curved/straight runs, exact principal-axis invariants, collision-envelope optimizations, recovery, full-state logging, and native GUI playback/export. The final checks also compare indexed support distances and individually culled collision queries against their general predicates.

The full run exposed a final-paint database access after the main window closed its log. Clearing the table before releasing the store fixed it; the failing GUI integration case and the complete suite then passed. The print simulation also exposed a VTK garbage-collector/OpenGL callback deadlock between its numerical QThread and the renderer. Numerical simulation now uses an isolated spawned process. The captured native stack is retained at `artifacts/hybrid_validation/diagnostics/simulation-thread-deadlock.txt`.

Composite-model comparisons and exact settings are recorded in `artifacts/hybrid_validation/summary/report.md`. Each accepted complete program is loaded from disk and checked independently, then reconstructed from its joint and extrusion commands. Similarity uses SciPy Jaccard and bidirectional Hausdorff, with finite grid spacing recorded. These are geometric reconstruction tests, not measured printer validation.

The actual unsupported Benchy output is investigated in [Benchy support diagnosis](BENCHY_SUPPORT_DIAGNOSIS.md). The corrected bounded field search still has not found a valid support-free route for that orientation. It stops and proposes support locations rather than exporting the earlier invalid program.

## October 31, 2026 — historical checks

Final automated result: **31 passed in 82.56 seconds**, Python 3.12.10 on Windows. `pip check` reports no broken requirements.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
.\.venv\Scripts\python.exe -m pytest tests -q
```

Coverage includes numerical transforms and expressions, design intent, holes/infill, chunk volume conservation, inverse field mapping, CAD STEP/IGES round trips, rotary unwinding, collision routing, complete-plan export, replay, and background slicing with interactive camera controls. New checks verify small-screen dialog buttons, the compact menu/dock layout, 5,000 virtual history rows with bounded payload caching, stable/evicted path batches, source-segment work bounds, persistent contour fallback, self-contained state saves and GUI reopening, compressed array round trips, and explicit storage-failure reporting.

The numerical geometry tests omit large residual-history files. Dedicated state-log and GUI integration tests exercise full-state recording, including solver iterations, rejected candidates, material occupancy, current pending work, embedded input geometry and failure context. The copied `.fflog` reopens without another model or journal and restores a complete exportable test plan.

Native visual review used the recorded Benchy prefix. Screenshots are `artifacts/fieldforge-desktop.png` and `artifacts/settings-800x560.png`. Both dialogs are also tested after resizing to 520×360. Their confirmation buttons remain inside the client area. A contrast issue found in the first preview was corrected and the previews regenerated.

The [Benchy reconstruction](BENCHY_DIAGNOSIS.md) reached the previously stalled source point in one instruction in 0.0712 seconds. It uses the original recorded machine and material prefix, plus the last recorded build normal because the old log omitted full endpoint mathematics. This is a targeted regression reproduction; the full Benchy job has not been validated to completion. The earlier pending compact-head hook check also stopped without a complete program; arbitrary hook routing remains subject to the research limits in the README.

A final verification attempt encountered an actually full C: drive. After removing only session-owned test files and regenerable library bytecode, the final 31-test run passed. Roughly 27 MB remained free at the final check. Large full-state jobs need additional disk space or a different run directory; the Diagnostics tab now provides that choice. The storage-failure test verifies a scoped `LOG_STORAGE` error without recursive logging failure.

Original notebook SHA-256 remains:

`7ed44af6bc1d840d6f0b526212c3e62f1663e38813a8073a619746298a01ce53`

The original Benchy journal/model and the `Old` directory were not modified. Notebook adaptations retain the source citations documented in `NOTEBOOK_PROVENANCE.md`.
