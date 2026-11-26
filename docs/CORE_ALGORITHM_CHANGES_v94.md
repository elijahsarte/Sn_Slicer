# Revision 2026-11-25.94 — exact hot-path acceleration

Base: v93 example-isolation/Test Lab patch, applied over v91/v92. The revision identifier and changes list are updated in `sn_slicer/algorithm.py`. The source ZIP does not contain the canonical `docs/CORE_ALGORITHM_CHANGES.md`; this standalone addendum avoids overwriting historical documentation on the user's machine.

## Surface contact

Previously each eligible point issued a triangle R-tree query and called Trimesh's exact closest-point-on-triangle kernel separately. Now `proximity.surface_contacts` packs candidate pairs into at most 4096-pair batches and evaluates the exact same kernel on matching points/triangles. The result is a boolean OR over hits with the original strict or inclusive squared-distance comparison. Small meshes (up to 128 faces) screen candidates by broadcasting the triangle AABBs in bounded blocks, bypassing index construction and per-point tree queries; the predicate `point + tolerance >= triangle_min` AND `point - tolerance <= triangle_max` is the identical necessary AABB condition. Larger meshes retain the native R-tree and stream its candidate IDs. Distant batches, zero strict tolerance, invalid input handling, cancellation checkpoints, and the general fallback are preserved. No example or machine identity is consulted.

## Collision and proximity

`collision.box_overlap` still tests all fifteen separating axes with the same inflation, margin and inequality. The nine cross-axis tests use scalar float64 arithmetic without repeated NumPy scalar extraction; uncommon non-float64 inputs retain the previous arithmetic. `CollisionWorld.check_pose` checks joint limits and all applicable machine/machine pairs, lazily builds only necessary boxes and skips material work only if occupancy and assumed solids are both empty. `_shape_nearby` caches immutable local sphere covers by the complete primitive parameters (kind, radius, height, offset), not by component name; material queries return an already-owned single result block without another concatenation. Cylinder signed distance uses the same two-component SDF without temporary stacks. The supported axisymmetric-tool precheck may skip remote material if an enclosing TCP-centered ball for the *entire* analytic primitive (plus clearance and numerical slack) lies outside the occupied-material AABB. Unsupported shapes, uncertain contacts, real bead certificates, collision samples, exceptions and final full-machine validation remain on their existing paths. No collision-resolution, clearance or contact allowance is changed.

## Vector normalization

`math3d.unit` specializes a single 3-vector using scaled scalar operations: divide each component by max absolute component and then by the Euclidean length of the scaled vector. This retains overflow/underflow protection even for subnormal and near-maximal finite inputs, rejects invalid/zero vectors, and keeps the array-based general implementation for other dimensions and batches. Normal vectors and geometric objectives are not redefined.

## Logging and state serialization

`audit.json_value` dispatches exact Python scalar/container types before costly NumPy type checks. A running, unpaused, deadline-free checkpoint avoids a redundant Event wait and lock when there are no queued settings changes, but still honors cancellation and applies queued changes. `snapshot.StateLog.pack` fuses normalization and dictionary encoding, avoids traversing small finite numeric arrays again, and streams the identical SHA-256 input bytes for large arrays. `log_codec.RecordCodec` caches immutable symbol extensions and preserves the on-disk schema and dictionary meaning. Large live array compression (>=256 KiB, multi-byte elements) samples three bounded regions to select raw or byte-shuffled zlib before compressing the complete array once; compact export retains the previous exhaustive codec selection. This may change compressed size, not data. SQLite commit/flush policies, full event contents, recovery boundaries and text logging are unchanged.

## Export

`export.job_dict` uses a precompiled attribute getter and single symbol lookup; instruction columns/order, symbol IDs and JSON format are unchanged. The existing export validation remains intact, with cheaper finite scalar bead-height checks and a precompiled G-code formatting template that preserves the original text and configured joint letters. Native replay-source hashes stream instead of reading whole files. The inner `model.npz` is already compressed and is stored without redundant outer ZIP deflation; readers recover the same model. Atomic native job replacement and support verification are unchanged.

## Validation and limitations

- 39 added generalized regression cases, 660 targeted checks passed (including the 621 v91 checks).
- Full profiled attempt, same environment: 835 passing / 40 failing before; 875 passing / 39 failing after, 1 test runtime-skipped both times; 44 module collection errors and 4 module-level skips both times. No baseline passing test regressed; the small-mesh strict/inclusive boundary test now passes without the native R-tree.
- Common cohort of 835 passing tests: collision/proximity exclusive time 229.767 -> 56.015 ms; logging/export/checkpoints exclusive time 162.485 -> 109.481 ms; surface contact inclusive 1320.842 -> 40.634 ms; `unit` inclusive 297.135 -> 86.240 ms. Inclusive timings overlap.
- Linux Python 3.13 environment lacks native R-tree, manifold3d, tetgen, Qt and other dependencies. The larger candidate-stream branch is tested with an independent exact AABB adapter, not measured using the unavailable native R-tree. No full production model slice or Windows timing claim. Existing failures remain documented in raw test logs. Timings are workload-dependent and not safety proofs.
- Original notebook and excluded directory remain untouched. Golden geometric ranking, physical constraints, sampled sweep resolution, model-specific isolation, conventional fallback, state durability and full log/replay contents remain intact.

Independent unprofiled benchmarks are reproducible with `tools/benchmark_hotspots_v94.py` (Python; `--source`, `--fixtures`, `--rounds`, `--output`). No timing threshold is used as a unit-test assertion.

## Independent unprofiled benchmarks (five-run medians)

| Workload | Count | Before (ms) | After (ms) | Speedup |
|---|---:|---:|---:|---:|
| unit_scalar | 30000 | 607.855 | 53.733 | 11.31x |
| unit_batch | 30000 | 2.857 | 2.884 | 0.99x |
| surface_model_patches | 7140 | 835.506 | 24.446 | 34.18x |
| surface_large_adapter | 2400 | 413.924 | 138.119 | 3.00x |
| oriented_box_sat | 6000 | 171.977 | 108.782 | 1.58x |
| collision_empty_pose | 3000 | 231.297 | 26.221 | 8.82x |
| axial_collision_mixed | 1600 | 644.840 | 451.238 | 1.43x |
| cylinder_distances | 10000 | 1.097 | 0.414 | 2.65x |
| diagnostic_value_conversion | 10000 | 271.546 | 232.015 | 1.17x |
| full_state_log | 2500 | 176.715 | 111.646 | 1.58x |
| audit_full_logging | 2500 | 351.734 | 260.240 | 1.35x |
| large_array_compression | 6480000 | 355.427 | 159.243 | 2.23x |
| job_column_encoding | 30000 | 31.873 | 23.812 | 1.34x |
| native_job_export | 30000 | 171.458 | 143.687 | 1.19x |
| gcode_export | 30000 | 156.895 | 101.199 | 1.55x |
| replay_mesh_export | 20480 | 22.131 | 17.847 | 1.24x |

All 16 output witnesses matched. The benchmarked log database size and both large compressed array sizes were identical. Existing vectorized normalization remains effectively unchanged within timing variation.
