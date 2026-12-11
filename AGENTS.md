# Workspace rules

- Never access, traverse, modify or run anything in `Old`.
- Keep `main.ipynb` unchanged. Attribute every extraction/adaptation in source
  comments with its original cell and line locations. Keep those citations out
  of the graphical interface; use the presentation filter for GUI diagnostics.
- For every change to core slicing (decomposition, fields, conventional paths,
  kinematics, routing, material support, collision, simulation or recovery),
  update `docs/CORE_ALGORITHM_CHANGES.md`. Describe the previous behavior,
  exact new mathematics/decisions, affected files, validation, and remaining
  limitations. Update the revision/identifiers in `sn_slicer/algorithm.py`.
- Do not label a geometry-preparation/search failure as proof that the machine
  cannot print a model. Distinguish geometry, IK, collision, material support and
  bounded-search failures; never bypass those checks to obtain a complete job.
- Preserve original runs. Put investigations and reproduced runs in `artifacts`.
- When resuming slicing work, check `runs` and the investigation directories
  under `artifacts` for the latest run status, exported jobs and validation
  reports. A run may have finished between chats. Continue from its verified
  outcome or recoverable checkpoint before launching a duplicate.
- During iterative slicing investigations, run the requested models concurrently
  and record the exact source revision and inputs each trial starts with. While
  they slice, repeatedly review core code, reproduce defects, test fixes, and
  benchmark the largest measured bottlenecks. Continue the other models when
  one stops. At completion or a documented stall, compare each outcome with the
  revisions developed during the run, improve the remaining defects, and repeat
  from a verified boundary or a targeted reproduction.

- Core algorithms, speedups, caches and mathematical shortcuts must support arbitrary
  machine topologies: any axis count/order, user-defined translation/rotation
  transforms and expressions, component chains, bed/tool connections and
  independent attachments. Derive safe optimizations dynamically from the actual
  machine definition; never add a special-case fix solely for one machine.
  Retain conservative general fallbacks and physical/quality validations.

## Golden geometric optimization rule (user reaffirmed 2026-11-24)

- Minimize the negativity of the nozzle-body displacement relative to the target (prefer above rather than below), the nozzle-body approach angle (0 degrees preferred; 90 degrees is the worst angle under the existing clamped-angle convention), and TCP distance from the original target. Preserve the established lexicographic geometric ranking in `sn_slicer/quality.py` before secondary preferences such as mapped normal/heading and motion time.
- These are soft objectives, not hard prohibitions: below-target, horizontal, tilted, or offset postures may be considered and accepted if physically valid. Maintain independent reach, joint limits, collision, source fidelity, material support and volume checks. A rotary or conventional label alone must never trump the three quantities.
- Derive motion choices from these objectives and actual configured kinematics, not test-model exceptions.

- v28 detailed core change history: `docs/CORE_ALGORITHM_CHANGES_v28.md` (addendum to the existing core history, which was absent from the incoming ZIP).

- v36 detailed core change history: `docs/CORE_ALGORITHM_CHANGES_v36.md` (append to the existing canonical history; absent from this incoming archive).

- Revision 2026-11-25.91 performance and source-model regression history: `docs/CORE_ALGORITHM_CHANGES_v91.md` (addendum; canonical history was absent from the incoming archive).
- Fast model-derived checks: `python -m pytest -q tests/Examples/test_model_geometry_v91.py`; general equivalence checks: `python -m pytest -q tests/test_general_performance_v91.py`. Keep source-model fixtures independent of full slicing, and never treat fixture golden classification as proof of complete printability.

- Model-specific diagnostic tools belong in `tools/Examples/`; model-derived regression modules in `tests/Examples/`. Production slicing modules must contain no named example-model references, even in comments or identifiers. Example generation lives in `sn_slicer/examples.py`; UI/CLI entry points may call it. Version notes belong in ignored `updates/`. Use Python entry points rather than CMD or PowerShell launchers.

- Revision 2026-11-25.94 exact hot-path acceleration: `docs/CORE_ALGORITHM_CHANGES_v94.md` (addendum because the canonical history is absent from the incoming archive). General tests: `python -m pytest -q tests/test_hotspot_performance_v94.py`. Preserve exact contact predicates, full collision validation, log durability/contents and export verification when optimizing. `tools/benchmark_hotspots_v94.py` provides independent wall-clock benchmarks without brittle time assertions.

- Historical-run investigations (user instruction 2026-11-25): identify the exact executed revision from the recorded run, trace the failure to the old algorithm (use archived source or documented patch lineage and disclose if the old source is unavailable), inspect the current uploaded revision for the same defect, and implement a general correction in that current revision if it persists. Do not dismiss an old run simply because its revision differs. Retain the recorded run as a regression fixture when possible; distinguish a verified algorithm defect from unverified full-run recovery.
- Revision 2026-11-25.96 arrival recovery: `docs/CORE_ALGORITHM_CHANGES_v96.md`. Tests: `python -m pytest -q tests/test_open_path_arrival_v96.py tests/Examples/test_stress15_arrival_v96.py`.
- Revision 2026-11-25.95 exact kinematics changes: `docs/CORE_ALGORITHM_CHANGES_v95.md`.
- Revision 2026-11-25.97: `docs/CORE_ALGORITHM_CHANGES_v97.md`. Keep production `performance.json` independent of `session.snlog`, default-on, and available through the collapsed expert diagnostics setting. Preserve separate concurrent worker measurements; use real run bottlenecks to prioritize kinematics/transforms. Tests: `python -m pytest -q tests/test_production_performance_v97.py`. Benchmark scripts `tools/benchmark_kinematics_v95.py` and `tools/benchmark_kinematics_v97.py` (record numerical witnesses, compare same workloads and disclose regressions).
- Revision 2026-11-25.98: `docs/CORE_ALGORITHM_CHANGES_v98.md`; prioritize reducing kinematic computational work (not merely cache hits), including repeated-posture FK, full batches, custom Jacobians, bounded numerical IK, Cartesian FK and Euler windings. Test `python -m pytest -q tests/test_kinematics_v98.py`; always report other subsystem profiles as well, including regressions and numerical differences.

- Revision 2026-11-25.99: `docs/CORE_ALGORITHM_CHANGES_v99.md`. Prioritize contour/path and kinematics performance, report disjoint sub-algorithm self times and full function timings with inclusive times labeled as overlapping. Run `python -m pytest -q tests/test_contour_kinematics_v99.py`; compare matched workloads via `tools/benchmark_contour_kinematics_v99.py`. Keep original path sample counts/order, Euler feasibility, and full motion/quality checks. Production generator timers count advancement rather than time suspended at a yield.

- **Permanent failed-run regression protocol (user instruction 2026-11-25):** For every supplied failed run, identify every real failure location (including speculative child outcomes), recover the exact recorded inputs and algorithm revision, and add a lasting regression for each distinct failure predicate. Use `tests/Examples/` for model-derived fixtures and `tests/` for general invariant tests. Reproduce against the prior code where available; implement general corrections only; rerun new and existing tests and iterate until they pass or explicitly document unavailable prerequisites. Do not treat a worker cancellation, timeout, missing dependency, or unreproduced error as a geometric impossibility. Do not claim full-model completion from a localized witness. For every optimization report matched before/after tests, speedups, relative and absolute timings, throughput, and actual run `performance.json` across all instrumented subsystems, with overlapping inclusive/worker wall times distinguished from exclusive main-thread totals.
- Revision 2026-11-25.100: `docs/CORE_ALGORITHM_CHANGES_v100.md`. Keep the native production R-tree, all physical validation, and golden objective order. The Stress04 replay fixture retains the real chronological bead prefix and records which widths were reconstructed; its independent exact AABB adapter is not a native R-tree test.

- Revision 2026-11-25.101: `docs/CORE_ALGORITHM_CHANGES_v101.md`. Keep full-state events, precise numeric values, instruction/material recovery, and old schema readers. Optimize the logger using native MessagePack, bounded sequential buffers, exact context fingerprints and ordered compression, not disabling diagnostics. Run `python -m pytest -q tests/test_logging_v101.py`; benchmark matched actual replay and failure-derived payloads with `python -m tools.benchmark_logging_v101` (see `--help`). Treat compression-worker wall time as overlapping, and report file-size and recovery tradeoffs.

- Revision 2026-11-25.103 asynchronous logging: `docs/CORE_ALGORITHM_CHANGES_v103.md`. The journal writer must remain inside the Sn Slicer process, as a single low-priority Python thread with immutable bounded in-memory batches and ordered checkpoint commits. Never launch a separate OS process for logging, never change process-wide priority or native numerical thread limits for logging. Keep every diagnostic, exact values and failure reconstruction. Explicit snapshot/close are barriers; preserve stricter synchronous power-loss mode. Never claim zero CPU/memory/disk contention or instantaneous durability of queued records. Report producer latency, backpressure, writer CPU/wall, final drain, and matched end-to-end benchmarks separately. Tests: `python -m pytest -q tests/test_background_logging_v102.py tests/test_background_logging_v103.py tests/test_logging_v101.py`; benchmark: `python -m tools.benchmark_logging_v102 --help`.

- Revision 2026-11-25.104: `docs/CORE_ALGORITHM_CHANGES_v104.md`. Prefer indexed restart checkpoints and exact incremental material pages over historical FK replay. Retain verified legacy fallback and distinguish atomic boundaries from arbitrary instruction lookup. Keep logging in-process. Focus kinematics performance on admissible search-sector rejection, seed deduplication, lazy physically validated candidate frontiers, and eliminating redundant recursion; never suppress necessary alternative postures or change the golden objectives. Tests: `python -m pytest -q tests/test_indexed_resume_search_v104.py`; matched benchmark: `python tools/benchmark_resume_search_v104.py --help`.

- Revision 2026-11-25.105: `docs/CORE_ALGORITHM_CHANGES_v105.md`. Preserve the real failed-edge fixtures and every known worker interruption. Prefer provable group-level collision/kinematic bounds, serializable deterministic search frontiers, accepted-branch continuation and adaptive probe budgets before full search. Never treat local search-box priority as proof of infeasibility; retain full fallback, physical validation and golden ranking. Bound outstanding speculative tasks and prioritize pending geometry preparation. A serialized search cursor is not yet a complete arbitrary-instruction restart state. Tests: `python -m pytest -q tests/Examples/test_stress04_clearance_v100.py tests/test_search_aggregation_v105.py`; benchmark: `python tools/Examples/benchmark_stress04_search_v105.py --help`.

- Revision 2026-11-26.106: retain all historical failure-derived tests in `tests/Examples/`; see its AGENTS.md. Preserve uncommitted arrival alternatives after bounded direction-search failure and checked held-posture travel; explore additional volume-conserving attachment layouts. Do not claim full recovery without native production verification.

- Revision 2026-11-26.107: `docs/CORE_ALGORITHM_CHANGES_v107.md`. Keep the logger in-process; measure byte and batch backpressure separately, preserve lossless recovery and bounded memory. Distinguish actual parallel wait, dispatch, result replay and owner work. Keep completed seed budgets and exact free-heading problem identity, and preserve every collision predicate. Run `tests/test_hotspots_v107.py` and all `tests/Examples/`. The recorded Stress04 contour-36 production-path continuation test requires actual deposited output and extrusion conservation; the native Stress03 chart gate remains unverified, not a passing recovery.

- Revision 2026-11-26.108: `docs/CORE_ALGORITHM_CHANGES_v108.md` (versioned addendum because canonical history was absent). Preserve exact internal cuts when their attachment and volume certificates pass; never widen homogeneity tolerances to mask branch skins. Reject open chart candidates without ending unrelated alternatives. Test actual chronological failed-edge prefix and preserve all collision/support checks. Matched benchmark: `tools/Examples/benchmark_failure_edge_v108.py`; original profiles, all operations and test logs in `artifacts/v108/`. Native geometry gates remain unverified until required libraries are available.

- Revision 2026-11-26.109: `docs/CORE_ALGORITHM_CHANGES_v109.md`. Seven measured optimization cycles; retain exact query candidate identities and all collision/support samples, preserve arbitrary coordinate expressions, golden ranking and seed order. Test `python -m pytest -q tests/test_performance_cycles_v109.py tests/Examples/test_failure_recovery_v108.py`. Raw measurements and suite comparison in `artifacts/v109/`; native geometry remains unverified. Do not extrapolate cold-edge speedups to full slicing.

- Revision 2026-11-26.126: `docs/CORE_ALGORITHM_CHANGES_v126.md`. User clarified that each optimization cycle is a complete cross-subsystem pass (not one optimization per cycle): improve all selected bottlenecks, rerun targeted tests and matched workloads, analyze regressions and continue from the corrected revision. Preserve full-suite comparisons, raw benchmark witnesses, and distinguish controlled workloads from real full-run timing. New tests: `python -m pytest -q tests/test_multisystem_v126.py`.

Revision .127: see `docs/CORE_ALGORITHM_CHANGES_v127.md` for the additive changelog (merge into the canonical history if available).

- Revision 2026-11-26.128: `docs/CORE_ALGORITHM_CHANGES_v128.md` (addendum; canonical history absent from incoming ZIP). Tests: `python -m pytest -q tests/test_shortcut_interval_v128.py tests/Examples/test_stress15_shortcut_boundaries_v128.py`. Certify leading whole sections before background work and include aligned terminal layers, retaining all motion/material proofs and the prior saved instruction versions.

- Revision 2026-11-26.129: User clarified an additional soft objective: genuinely curved contours should strongly prefer actual coordinated rotary motion even if an upright fixed-angle solution is possible. This follows the three golden geometric objectives and does not prohibit fallback. Never manufacture rotation for a straight edge, compromise physical validation, or classify stationary rotary axes as true rotary. See `docs/CORE_ALGORITHM_CHANGES_v129.md`; `tests/Examples/test_rounded_outline_v129.py` replays the exact v128 rounded wall. Retain previous shortcut and branch-coherence tests. Native geometry and complete model completion remain separate gates.

- Revision 2026-11-27.130: `docs/CORE_ALGORITHM_CHANGES_v130.md` (canonical history absent in incoming archive). Preserve complete source-edge transactional recovery, unchanged physical proof and exact replay; test `tests/test_deposition_recovery_v130.py` and `tests/Examples/test_recorded_micro_edge_deadend_v129.py`.

- Revision 2026-11-27.131: `docs/CORE_ALGORITHM_CHANGES_v131.md`. Distinguish exact instruction selection from proven failed virtual source-edge retry; retain complete accepted prefixes and their exact material. Preserve parent physical geometry while treating arrival guidance as a heuristic. Regression: `tests/test_recovery_selection_v131.py` and `tests/Examples/test_failed_edge_resume_v131.py` (full 235404-command prefix, parent substrate, remaining contour and journal readback). Do not mistake a local/prepared continuation test or stale journal for a fresh complete-model validation.

- Continuous geometry directive: analytic cones represent the actual continuous solid; tessellated render meshes and conservative query covers must not replace the narrow-phase geometry. Intentional tip contact is distinct from nozzle body clearance. The experimental strict cone mode requires full body clearance outside a finite outlet-sized region and no solid penetration, even at the tip. Do not silently relax it to legacy contact. Existing legacy material can violate the stricter policy and require earlier replanning. Continue towards continuous trajectories, height profiles and path-level viability with verified bounds, not merely denser sampling.

- Revision 2026-11-27.133: `docs/CORE_ALGORITHM_CHANGES_v133.md`. Scale local deposition positional deviation by intended segment/arc length, capped by the configured absolute position limit. Default candidate 0.5%; calibrated across recorded horn, Stress04 and rounded-outline witnesses, not a universal optimum. Preserve rotary preference, exact source intervals, independent symmetric 5% length bounds, collision/support and joint limits. Reacquire a shared seam transactionally when a shorter move tightens the cap, without rewriting committed material. Existing persisted legacy settings retain fixed tolerance for replay. Tests: `tests/test_position_budget_v133.py`, `tests/Examples/test_adaptive_position_v133.py`. Do not equate sampled motion certification with continuous-time clearance.


- Revision 2026-11-28.137: `docs/CORE_ALGORITHM_CHANGES_v137.md` (canonical history absent from incoming archive). Use a configurable preferred physical deposition resolution and absolute floor for relative positional budgets. Preserve exact integrated filament and explicit one-sided field heights, enforce geometry/flow certificates before simplifying, retain genuine short features when no valid simplification exists, keep physical motion validation and fallback. Actual failure-derived tests: `tests/Examples/test_recorded_gear_micro_v137.py`, plus general `tests/test_deposition_resolution_v137.py`. Geometry-only improvement is not complete model recovery.

- Revision 2026-11-28.138: `docs/CORE_ALGORITHM_CHANGES_v138.md`; recorded gear recovery regressions in `tests/Examples/test_recorded_gear_recovery_v138.py`, general tests `tests/test_recovery_prefix_v138.py`. Reuse immutable bead prefix, preserve bounded direct source-edge search and consistent projected heading. Full recovery unverified.

- Revision 2026-11-29.139: `docs/CORE_ALGORITHM_CHANGES_v139.md` (canonical history absent from incoming ZIP). A bed-only fixed-axis rotation can have a valid partial turn even when its mathematical period exceeds its joint range. Keep actual limits, golden ranking and physical motion checks; offer independent upright orientation seeds and preserve ordinary fallback. Tests: `tests/test_upright_bed_arrival_v139.py`, `tests/Examples/test_recorded_gear_upright_v139.py`. Do not equate endpoint witnesses or the isolated worker budget stop with accepted main-thread motion or full completion.

- Revision 2026-11-29.140: `docs/CORE_ALGORITHM_CHANGES_v140.md` (canonical history absent). When nominal upright contact is obstructed, independently re-express the accepted relative nozzle/bed frame in world upright posture. Validate actual travel and the next extrusion transactionally; retain source-normal error, seam overlap and all physical checks. Tests: `tests/test_upright_reframe_v140.py`, `tests/Examples/test_recorded_gear_tilt_v140.py`. Full chronological printability unverified.

- Revision 2026-11-29.141: `docs/CORE_ALGORITHM_CHANGES_v141.md` (canonical history absent from incoming ZIP). Exclude measured journal queue-capacity waits from nested planning deadlines, without weakening geometric validation or disabling lossless logging. Tests: `tests/test_journal_deadline_v141.py`, `tests/Examples/test_recorded_journal_timeout_v141.py`. Aggregate backpressure alone does not prove which individual sweep stalled.

- Revision 2026-11-30.142: `docs/CORE_ALGORITHM_CHANGES_v142.md`. Only patch from the latest user-supplied archive; if inaccessible, stop and request an accessible replacement rather than substituting older code/run data. Preserve ordinary fallback; check local exclusive bed-axis turns with upright head, general machine transform graph and normal/heading/physical validators. Regression tests: `tests/test_local_bed_turn_v142.py`, `tests/Examples/test_recorded_gear_timeout_v142.py`.

- Revision 2026-11-30.144: `docs/CORE_ALGORITHM_CHANGES_v144.md`. Radial chart coverage must recover vector-certifiable printable gaps before declining; maintain stable periodic component ordering (complete each disconnected island per radial layer before moving to the next azimuth), preserve verified radial axis metadata through prepared archives, and prefer existing upright spindle configurations with enough winding. Tests `tests/Examples/test_recorded_annular_v144.py` and `tests/test_periodic_path_layout_v144.py`. Do not equate geometry-only or machine-only witnesses with chronological printability. The canonical change history was absent from this archive; retain this addendum.

- Revision 2026-11-30.145: `docs/CORE_ALGORITHM_CHANGES_v145.md`. Preserve polygonal material and holes across cross-section overlays; zero-dimensional/one-dimensional remnants are not material area. Reject a failed planar proposal without terminating unrelated candidates; never accept unchecked geometry. Inspect `annular_radial_paths_ready` and `annular_remainder_begin` to distinguish periodic path preparation from complementary-sector preparation. Native selection remains unverified. Tests: `tests/test_section_area_v145.py`, `tests/Examples/test_recorded_annular_v145.py`.

- Revision 2026-12-02.146: `docs/CORE_ALGORITHM_CHANGES_v146.md`; finite source-facet wall finishing under smoothing, actual bead-side and core coverage acceptance, unchanged fallback and annular ordering. Test `python -m pytest -q tests/Examples/test_recorded_flank_v146.py`.

- Revision 2026-12-02.147: `docs/CORE_ALGORITHM_CHANGES_v147.md`; retain atomic failure reasons, bed-rooted geodesic recovery, checked mesh-variant search and recorded-helix fixtures.

- Revision 2026-12-02.148: `docs/CORE_ALGORITHM_CHANGES_v148.md`; original notebook unchanged, full Cartesian support-route direction and checked incremental centered-cell compatibility recovery. Retain existing radial alternatives and all physical gates. Regressions: `tests/test_notebook_continuation_v148.py`, `tests/Examples/test_recorded_helix_routes_v148.py`. Native helix completion unverified.

- Revision 2026-12-02.149: `docs/CORE_ALGORITHM_CHANGES_v149.md` (canonical history absent from archive). Recheck provisional supporting cores; narrower-footprint recuts must use original geometry, unchanged lower slab and exact partition/attachment certificates. Tests: `tests/test_core_refinement_v149.py` and `tests/Examples/test_recorded_helix_partition_v149.py`. Section-intersection proof is not native Boolean certification or full print validation.

- Revision 2026-12-03.150: `docs/CORE_ALGORITHM_CHANGES_v150.md` (addendum because canonical history was absent in the supplied ZIP). Distinguish a completed shortcut and an owner wait for unprepared branch geometry; keep explicit live status and independent worker telemetry, an adjustable cooperative initial field-search allowance (zero disables), and unchanged geometry/motion acceptance criteria. Tests: `python -m pytest -q tests/test_geometry_search_wait_v150.py tests/Examples/test_recorded_helix_worker_wait_v150.py`; matched numerical benchmark: `python -m tools.benchmark_sparse_refinement_v150`.

- Revision 2026-12-03.151: `docs/CORE_ALGORITHM_CHANGES_v151.md`. Preserve exact attachment positions and the full production field/support/normal gates. Try notebook incremental deformation for real parent attachments and extend contact heights harmonically before stretching geodesic build coordinates. Newest archive exceeded connector download limit; recorded regression is from revision 149, not a confirmed revision 150 reproduction.

- Revision 2026-12-06.185: `docs/CORE_ALGORITHM_CHANGES_v185.md`; tests `tests/test_future_access_v185.py` and `tests/Examples/test_recorded_helix_motion_v185.py`. Preserve whole-ball containment certificate and transactional isolation; bounded lookahead is advisory, not a complete future-access proof.

- Revision 2026-12-06.186: `docs/CORE_ALGORITHM_CHANGES_v186.md`; candidate-level forward-access screen reuses the exact post-deposition private geometry; preserve whole-wall final screen and separate exit-collision versus future-access diagnostics. Tests: `tests/test_prospective_access_v186.py`, `tests/Examples/test_recorded_helix_motion_v186.py`. Both matched reconstructed replays completed; do not claim causal full-model recovery.

- Revision 2026-12-06.187: `docs/CORE_ALGORITHM_CHANGES_v187.md`; independent stroke recovery with exact source edge attributes and certified physical seams, complete-wall atomicity. Direct physical recovery declined; do not claim full correction. Tests `tests/test_independent_profiled_wall_v187.py` and `tests/Examples/test_recorded_helix_motion_v187.py`.

- Revision 2026-12-06.188: `docs/CORE_ALGORITHM_CHANGES_v188.md`. Preserve radial chart hints for genuinely winding normals, test ordinary arrival only as an independently validated transactional proposal for constant-normal zero-winding contours. Exact prepared path metadata and material pages are required in replay tests.

- Revision 2026-12-06.189: `docs/CORE_ALGORITHM_CHANGES_v189.md`; preserve the distinct upcoming short-edge target inside a scoped current-wall candidate gate and prioritize nearby short-first narrow-wall seams. Tests: `tests/test_local_future_access_v189.py`, `tests/Examples/test_recorded_helix_motion_v189.py`. Direct successful alternative is not full-model completion.

- Revision 2026-12-06.190: `docs/CORE_ALGORITHM_CHANGES_v190.md`. Preserve actual collision checks; distinguish locally continuing samples from distinct strokes in local future-access screening; recorded regression and matched replay in `tests/Examples/test_recorded_helix_motion_v190.py`.

- Revision 2026-12-06.191: `docs/CORE_ALGORITHM_CHANGES_v191.md`. Use bounded complete private sharp-return seam proposals for variable-normal walls; preserve markers and all access/collision gates. Recorded replay: `tests/Examples/test_recorded_helix_motion_v191.py`.

- Revision 2026-12-06.192: `docs/CORE_ALGORITHM_CHANGES_v192.md`; exact opposite sharp-return traversals and recorded replay tests in `tests/test_bidirectional_sharp_return_v192.py` and `tests/Examples/test_recorded_helix_motion_v192.py`.

- Revision 2026-12-06.193: `docs/CORE_ALGORITHM_CHANGES_v193.md`. Fresh runs reuse only matching, completed geometry archives; retain geometry fingerprint compatibility and recheck all motion/material. Tests: `python -m pytest -q tests/test_historical_preparation_v193.py tests/Examples/test_recorded_helix_geometry_v193.py`.

- Revision 2026-12-06.194: `docs/CORE_ALGORITHM_CHANGES_v194.md`. Keep atomic scheduling independent of live workers on geometry-cache hits; preserve full-layer shortcut eligibility. Tests: `python -m pytest -q tests/test_cache_only_schedule_v194.py tests/Examples/test_recorded_helix_shortcut_v194.py`.

- Revision 2026-12-06.195: `docs/CORE_ALGORITHM_CHANGES_v195.md`. Protect obtuse-return seams with exact bidirectional profile replay and keep cached shortcut scheduling intact.

- Revision 2026-12-06.196: `docs/CORE_ALGORITHM_CHANGES_v196.md`. Run `tests/test_roundoff_seam_v196.py` and `tests/Examples/test_recorded_helix_motion_v196.py`. Defer local future-access advisory only in an atomic complete-wall trial after an observed local rejection; keep physical validation and inter-contour forward access mandatory. Preserve true height markers and exact scalar closure.

- Revision 2026-12-07.197: `docs/CORE_ALGORITHM_CHANGES_v197.md`. Reserve half of the actual optional sharp-return search allowance for the complete-wall proof. A strict timeout or local-access rejection may trigger that private proof, but never waive physical validation or inter-contour protection. Regressions: `tests/Examples/test_recorded_helix_motion_v197.py`; preserve shortcut and prior seam tests.

- Revision 2026-12-10.198: `docs/CORE_ALGORITHM_CHANGES_v198.md`. Keep prior short-return seam priorities; admit long returning corners in remaining bounded slots if a short mapped edge elsewhere can trigger the local advisory. Regression: `tests/test_long_return_wall_v198.py`, `tests/Examples/test_recorded_helix_motion_v198.py`. Do not waive physical or later-contour checks.

- Revision 2026-12-10.199: `docs/CORE_ALGORITHM_CHANGES_v199.md`. Keep existing sharp-return ranking; if no sharp seam exists, use accumulated local-short-target screening to offer an isolated strict original-order trial and conditional complete-wall proof. Preserve actual motion, support, post-deposition and next-contour validation, scalar markers, and the whole-section shortcut policy. Regressions: `tests/test_accumulated_turn_wall_v199.py`, `tests/Examples/test_recorded_helix_motion_v199.py`.

- Revision 2026-12-11.200: `docs/CORE_ALGORITHM_CHANGES_v200.md`. Reserve separate bounded whole-wall proof and strict seam allowances; preserve individual segment caps and enclosing deadlines, all motion/access validation, and whole-section shortcut scheduling. Tests: `tests/test_whole_wall_budget_v200.py`, `tests/Examples/test_recorded_helix_motion_v200.py`.

- Revision 2026-12-11.201: `docs/CORE_ALGORITHM_CHANGES_v201.md`. Extend complete fixed-frame wall verification to generated monotone straight open non-profiled strokes; preserve every variable-width mapped flow interval, collision and future-access checks, original fallback and shortcut scheduling. Tests: `tests/test_open_coherent_wall_v201.py`, `tests/Examples/test_recorded_open_wall_v201.py`. The Windows timeout did not reproduce in the matched local replay; both variants finished.

- Revision 2026-12-11.202: `docs/CORE_ALGORITHM_CHANGES_v202.md`; test `tests/test_profiled_wall_proof_v202.py` and `tests/Examples/test_recorded_profiled_wall_v202.py`. Latest physical obstruction remains unresolved.

- Revision 2026-12-11.203: `docs/CORE_ALGORITHM_CHANGES_v203.md`. A complete-wall private proof can renew its bounded deadline only at completed chronological source-edge boundaries, without extending individual segment searches, accepting expired/stalled edges, or exceeding its enclosing allowance. Preserve exact collision, material, endpoint, volume and future-access checks. Tests: `tests/test_wall_proof_progress_v203.py`, `tests/Examples/test_recorded_helix_motion_v203.py`. Latest exact recorded prefix completed in the local replay; Windows timing and full-model completion remain unverified.
- Every delivered revision ZIP must carry the UTF-8 archive-level comment `AIMATH-COMMIT: <descriptive Git commit message>` (1–4000 characters for the message). Read back the comment before upload and compute published checksums afterward; report it as `[ZIP COMMIT MESSAGE]` in delivery. Do not substitute an individual entry comment or separate file.
- Revision 204: `docs/CORE_ALGORITHM_CHANGES_v204.md`; stationary profiled original-order proof after existing recovery declines, exact contour 932 regression in `tests/Examples/test_recorded_profiled_wall_v204.py`, and invariant tests in `tests/test_stationary_wall_proof_v204.py`. No full-model completion claim.

- Revision 205: `docs/CORE_ALGORITHM_CHANGES_v205.md`; scale the direct source-edge probe allowance by actual height intervals without exceeding segment or enclosing deadlines. Tests `tests/test_profiled_edge_budget_v205.py`, `tests/Examples/test_recorded_profiled_wall_v205.py`. `--disable-live-slicing-vis` is a session-only live visualization override with replay/logging preserved; test `tests/test_disable_live_slicing_vis_v205.py`. Local source-edge completion is not full-wall or model completion.

- Revision 206: `docs/CORE_ALGORITHM_CHANGES_v206.md`; preserve complete historical geometry across a display-only setting change using both exact legacy fingerprints, with all other fingerprint inputs and byte validation intact. Tests `tests/test_visual_geometry_cache_v206.py` and `tests/Examples/test_recorded_geometry_vis_v206.py`. Do not alter geometry dependency bytes merely to change historical selection policy. A successful historical geometry lookup is not proof of physical model completion.
