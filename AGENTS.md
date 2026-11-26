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
