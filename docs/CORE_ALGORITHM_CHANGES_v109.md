# 2026-11-26.109 — seven iterative collision, kinematic and deposition experiments

Starting source: .108 from the prior patch. Seven sequential cycles each tested previous source, applied a group of changes, measured three samples with fixed inputs and output fingerprints, then ran focused existing tests. One broad-phase mask experiment was reverted because median speed was worse by >5%. The follow-up KD-tree layout experiment was evaluated against recorded material. Timing thresholds are not assertions in production. Full results and individual test logs are under `artifacts/v109/`. The retained sweep preparation experiment was timing-neutral; its median was 1.5% slower (within noise). All original physical predicates, golden objective ranking and sampling budgets remain. No changes to the original notebook or historical directory.

| Cycle | Change | Baseline / candidate median seconds | Decision |
|---|---|---|---|
| 1 | Hoist joint/contact displacement and pose frame materialization from sample loop | .007150 / .007259 | retain, no proven speedup |
| 2 | Replace integer block-intersection indices with boolean masks; alternative cross-section selection | .032458 / .034206 | revert |
| 3 | Avoid unnecessary full copies of survivors; allocate separating axes directly, unchanged directions | .148808 / .126535 | retain; native test blocked, independent reference checked |
| 4 | For an AST-certified pure coordinate translation, update only the t column (t'=t+R[:,i]*q), preserve R; other expressions retain general fallback | .031324 / .030217 | retain, rounded 1e-10 pose witness equal |
| 5 | Compute rotary-axis enumeration and bounds once per seed family, reuse already compiled tolerance thresholds | .065360 / .056652 | retain, same seed sequence/budget and limit predicates for compiled machine |
| 6 | Short motion traces return direct FK batch, long traces retain 64-sample checkpoints and reuse delta | .047718 / .042689 | retain, same samples |
| 7 | Contiguous valid trace views instead of advanced indexing copies, retain filtering and affine-coalescence requirements | .037110 / .033723 | retain, identical spheres/radii and support bead count |

## Follow-up collision index

For binomial occupancy blocks of >=4096 spheres, use cKDTree sliding-midpoint construction (`balanced_tree=False`, `compact_nodes=False`, `leafsize=32`), instead of default median-balanced compact leafsize 16. Smaller blocks retain existing implementation. Exact queries (no approximate epsilon) retain candidate identities; raw single-tree candidate ordering can differ, but all downstream decisions use all candidates. The same large-radius, pending-tail, bounds and primitive material predicates remain. Eight configurations were measured over 133447 recorded centers and 384 queries; sorted query identity matched for all. Selected build median 11.426 ms vs default 33.064 ms, query medians 203.278 vs 358.732 ms (sequential variant benchmark experienced system variability, so no claim that query speed universally improves). Larger noncompact trees may query less efficiently on other populations. This is a layout threshold, not a model-specific exception.

## Recorded Stress04 replay

Three alternating .108 vs optimized-source trials on identical 10938 commands, 6835 support beads, 102230 collision spheres (independent exhaustive material index, 21 reconstructed bead widths inherited from .108 witness). All six yield one extrusion instruction, 0.0449171329471535 mm extrusion, unchanged mode. Planning medians 78.681 vs 57.633 ms (1.365x); excludes prefix reconstruction, includes cold collision index construction. Median exclusive collision 62.191 vs 41.877 ms, kinematics 3.539 vs 2.963, deposition 12.097 vs 12.641, logging .347 vs .348. No completed geometry/contour/parallel/shortcut operations at this edge. Raw profiles were collected before the final revision stamp (candidate profiles retain .108 label; source is the tested .109 code other than revision metadata). Full runs not rerun; no claim of whole-model speedup or native preparation completion.

## Validation and reproduction

- `python -m pytest -q tests/test_performance_cycles_v109.py tests/test_cached_sweep.py tests/test_local_collision_radii.py tests/Examples/test_failure_recovery_v108.py`: 22 passed, 3 skipped (missing Manifold3D).
- 16 new general tests: large tree exact candidate sets including degenerate clouds, duplicate centers and tail; seven separating planes across all supported primitive shapes, full contact sweep samples, seed count/order/limits, isolated deposition geometry/trace invariants. The isolated tests use an explicit failing import sentinel for unavailable native Boolean operations and independent insertion capture, never a production stub.
- Full suite: 1190 passed, 40 failed, 12 skipped, 41 collection errors. Same failure and collection identifiers as previous .108 suite (1174 passed); missing native dependencies, omitted profile file and existing StubKinematics error remain.
- `tools/benchmark_cycles_v109.py` individual workload 1..7; `tools/Examples/benchmark_collision_tree_v109.py` recorded-material index variants. Benchmark scripts assume existing recorded example fixture files in source checkout. Single-thread BLAS and OMP for matched microbenchmarks; raw JSON includes per-trial values. Matched edge benchmark command from .108 retained. No brittle minimum-speed unit assertions.
