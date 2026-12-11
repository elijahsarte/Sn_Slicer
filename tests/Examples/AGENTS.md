# Permanent example-failure regression policy

User instruction, 2026-11-26: Every distinct failure point encountered in a supplied run must be represented by a permanent, executable example regression test in this directory (`tests/Examples/`), not by modifying or replacing the primary unit tests in `tests/`. Retain older cases and their fixtures indefinitely. Supplemental general invariant tests are allowed, but do not substitute for a real-run example.

- Identify the actual run, recorded algorithm revision, model, chunk/layer/contour/point/instruction or worker context, and failure predicate. Preserve source identifiers, recorded inputs, and the relevant machine/material state in test-only fixtures under `fixtures/`.
- Distinguish a reproduced failure from a symptom, cancellation, timeout, missing dependency or unverified hypothesis. Explicitly document absent inputs; do not invent them or assert that a geometric solution exists if none has been verified.
- Write a test that exercises the production path/predicate and checks the required corrected behavior, not just the existence of an error string. Reproduce on prior source where available; add positive controls for previously valid cases. Record any test-only substitute for native dependencies.
- For subsequent algorithm changes, run every historical example test (`python -m pytest tests/Examples`) and the complete suite (`python -m pytest`). Never weaken historical assertions or delete fixtures to make a new revision pass. If a test cannot run, report its exact blocker and status. Keep all production fixes general, preserve the golden geometric objectives and physical validity, and retain fallback strategies.
- For each available run, preserve the original `performance.json` and report all instrumented groups/operations, calls, exclusive/inclusive seconds, mean/max, and chunk/layer and worker statistics. Keep overlapping worker/inclusive times separate from owner-wall totals. Report new matched benchmarks separately, including regressions and output checks.

Existing Stress04 witness: `test_stress04_clearance_v100.py` and `fixtures/stress04_failure_v100.json`, `fixtures/stress04_prefix_v100.npz`. The actual fatal context is chunk-003, layer 5, contour 44, point 26, instruction 21685; four speculative interruptions are also covered. Revision .105 adds nominal-orientation obstruction and clearance-direction ordering tests in the same module. Do not replace these fixtures with synthetic examples.

Revision .107 strengthens the .106 Stress04 contour-36 case with `test_stress04_path_continuation_v107.py`: full chronological command prefix, actual source/parent meshes, existing bead prefix, production path planner, required extrusion amount and endpoint. The independent exact index runs in a child test interpreter only, with native-only operations failing closed. A separate native test uses the real index. `test_stress03_native_chart_v107.py` is a real source-model/decomposition/geometry-preparation gate using the recorded settings. It skips only when prerequisites are missing; actual chart failure must not be marked successful.

Revision .108: `test_failure_recovery_v108.py` retains current .106 Stress03 layout-3 OPEN_CONTOUR error, exact Stress04 section certificate and failing layer-15 contour-165 point-22 with 10938 commands, 6835 support beads and 102230 collision spheres. Preserve the independent exact-index edge test, native gates and fixtures; dispatcher success is not full geometry completion. A comparison-mode environment variable is for baseline benchmark only, not the default regression assertion. Native gates must not be marked successful until executed.

Revision .127: `test_branch_coherence_v127.py` replays two actual chunk-002 contours from stress_15/04 run 20261126T175803-86421b43; fixtures `branch04_*_v127` preserve mapped geometry and chronological prefix. Measure real rotary-axis changes and instruction labels, extrusion fidelity, golden objectives and completion. Independent index and native gates are separate. These are branch-coherence regressions, not proof of recovery at chunk-003 terminal failure.

Revision .129: `test_rounded_outline_v129.py` uses actual contour 920 from run 20261127T014847-e6f9c86f, with 6859 instruction prefix and exact occupancy/material pages. Require at least 95% actual rotary and simultaneous translation for the recorded 576 edges, preserved TCP/normal/golden geometry and extrusion. Native R-tree replay remains a separate test. The fixture records a running snapshot, not a terminal model failure.

Revision .146: `test_recorded_flank_v146.py` uses actual completed v145 wall geometry and triangular prism slope, side, winding and rigid-frame controls. Prepared-motion subprocess checks actual deposited flank geometry with an independent substrate; do not treat it as full chronological gear validation.

Revision .187: retain latest contour 976 and isolated chunk-003 contour 257 fixtures; independent stroke proposal is advisory and direct reconstruction did not establish a complete new route.

- v188: `test_recorded_helix_motion_v188.py`, exact prepared annular metadata and contiguous material pages from revision 187 run; sibling timeout remains advisory.

- v189: preserve exact contour 3925 material prefix and prospective enclosing-bead witness. Direct reversed short-first seam replays the complete contour. Retain sibling speculative timeout.

- v190: recorded contour 870 false-positive local access rejection and sibling timeout; `test_recorded_helix_motion_v190.py`.

- v191: exact contour 1862 and sibling contour 266 failure; permanent matched baseline failure and new production seam commit. Preserve full chronological material prefix and original mapped height markers.

- Revision 192: `test_recorded_helix_motion_v192.py` retains contour 1865 and speculative sibling timeout; exact-index replay is not a native or full-model test.

- Revision 193 latest geometry-preparation failure: `test_recorded_helix_geometry_v193.py`, fixtures `helix_v193_diagnostics`. Recorded keys are witnesses, not fabricated platform compatibility; native geometry completion remains unverified.

- Revision 201: `test_recorded_open_wall_v201.py`, stress_15/07.stl chunk 002 layer 5 contour 6 point 4; contiguous recorded pre-contour material prefix and exact variable widths. Test the new fixed-frame commit and per-interval flow; do not claim the Windows timeout reproduced when both reconstructed runs completed.
