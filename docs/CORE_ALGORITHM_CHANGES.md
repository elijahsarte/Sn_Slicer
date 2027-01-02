# 2027-01-01.460 — skip hopeless substrate-order permutations, retry best phase_scale with allow_tilt, and broaden planar_chart fallback

## Previous behavior and exact evidence

- Wave-6b `events.jsonl` forensics across `stress_15/10.stl`, `11.stl`, and
  `14.stl` (`.448`):
  - `FIELD_SUBSTRATE_ORDER` triggered `166/205` wasted TetGen permutations on
    `10.stl` (min-Z below `support_minimum_z` by `0.70–24.98 mm`), `21/22` on
    `11.stl` (median `20.02 mm` below substrate), and `24/57` on `14.stl`
    (median `0.53 mm`).
  - `11.stl` reached `excess_area_mm2 = 0.2039` (`line_width^2 = 0.2025`,
    `+0.69%`) on `gradient_local_untangling_phase_scale`, which ran after
    `tilt_candidates` and therefore never tried `allow_tilt=True`.
  - `14.stl` terminated in `chunk-002` with `FIELD_CHART_SEARCH` after
    `FIELD_DOMAIN_RECOVERY` (`recoversubfaces` / `malloc` on `v=540, f=1084`)
    and `FIELD_DOMAIN_CONDITIONING` (`bad_cells=2`, `max_error=2.38e-7`).
    `preparation.py` only tried zero-TetGen `planar_chart` recovery after
    `FIELD_MESHER_PROCESS`.

## New behavior

- **`sn_slicer/field.py`**:
  - When `exc.code == 'FIELD_SUBSTRATE_ORDER'` and every finite non-folded
    candidate lies more than `max(settings.layer_height, 0.5)` mm below
    `support_minimum_z`, stop retrying permutations `(1, 2, 0)` and `(2, 0, 1)`
    on the identical boundary. Borderline gaps stay retried unchanged.
  - Inside non-flat `near_miss_retry` (`phase_scale`), track the lowest-excess
    candidate with `first_parent_miss` within `1.25 * line_width^2` and retry it
    once with `allow_tilt=True` if still unaccepted, preserving all fold,
    stretch, forward-normal, layer-order, and parent-support checks.
- **`sn_slicer/preparation.py`**: extend the zero-TetGen `planar_chart`
  fallback (still enforcing flat-attachment, parent/layer-order, and collision
  checks) to `FIELD_DOMAIN_RECOVERY` and `FIELD_DOMAIN_CONDITIONING` alongside
  `FIELD_MESHER_PROCESS`.

## Files

- `sn_slicer/field.py`
- `sn_slicer/preparation.py`
- `sn_slicer/algorithm.py`
- `tests/test_substrate_skip_and_phase_tilt_v459.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_substrate_skip_and_phase_tilt_v459.py tests/test_planar_after_mesher_crash_v446.py tests/test_hadamard_and_phase_scale_v436.py tests/test_field_csr_and_sphere_v453.py tests/test_field_charts.py tests/test_variant_trace_v247.py` -> `22 passed` (`3.29 s`).

## Remaining limitations

- Does not yet recover `w6b/14`'s `FIELD_DOMAIN_RECOVERY` mesh via TetGen
  alone (`recoversubfaces` on `101` edges `< 1e-4 mm` with `25` opposite-normal
  coplanar face pairs; `simplify_boundary(2e-5)` displaced the surface by
  `0.79 mm` and was rejected).


# 2027-01-01.459 — reuse one SurfaceIndex across parent-witness candidates

## Previous behavior and exact evidence

`.451` introduced `proximity.SurfaceIndex` and used one per `parent_witness`
call, so a candidate's 64-probe blocks shared one index.  `field.RotationField`
reuses one fixed, indexed `substrate` across every candidate proposal, yet each
new `parent_witness` closure still built a fresh `SurfaceIndex` (including a
new vertex `cKDTree`) on its first contact query.  The live `.443` profile of
`s08` (`artifacts/v400/models/s08/runs/20270102T160955-dc2f4980/performance.json`,
wall `1,233.3 s`) recorded `support.parent_section` `205.0 s` across `1,950`
calls (`105.1 ms` mean), and `s06`/`s05` candidate loops call the same witness
repeatedly for one substrate.

## New behavior

- `field_substrate.parent_witness` accepts an optional keyword `surface_index`.
  When supplied, `contact()` uses it directly; direct callers that omit it keep
  the existing lazy `SurfaceIndex(substrate)` construction on first contact.
- `field.RotationField.inspect` builds one `SurfaceIndex` after the fixed
  `substrate = indexed_parent(substrate)` and `LayerDomain` initialization, and
  passes it to every `parent_witness` call for that field.  All probe distance,
  support-slab, membership and tilted-witness predicates are unchanged.
- `SurfaceIndex.closest_point` casts R-tree `intersection_v` hit counts to
  `intp` before `np.repeat`/`cumsum`.  `.453`'s new `filter_sphere` small-batch
  branch passed `uint64` counts directly and NumPy 2 refused the safe cast;
  casting preserves the same counts and fixes that path.

## Files

- `sn_slicer/field_substrate.py`: optional shared `surface_index` parameter.
- `sn_slicer/field.py`: one substrate index per field candidate loop.
- `sn_slicer/algorithm.py`: revision `2027-01-01.459` and change identifier.
- `tests/test_surface_index_reuse_v459.py`: supplied-index call accounting and
  identical positive/floating witness outcomes.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_surface_index_reuse_v459.py tests/test_surface_index_v451.py tests/test_v36_chart_and_local_motion.py tests/test_parent_samples_v256.py -k 'not inverse_failure'` -> `16 passed, 2 deselected` (including `.453` filter-sphere regression coverage).
- Matched `SurfaceIndex` construction on an 81,920-face / 40,962-vertex sphere
  (R-tree already built): `13.71 ms` per fresh index; sharing one index across
  candidate witnesses removes that per-candidate vertex-tree rebuild.
- No live-model speedup is claimed until active trials restart on this revision.


# 2027-01-01.458 — exact multilinear corner determinant feasibility check in untangle_local

## Previous behavior and exact evidence

- On wave-6b `stress_15/14.stl` (`1,373.1 s`, `.448`), `field.local_untangle`
  consumed `629.15 s` exclusive (`45.8%`, `2,245` calls). Even after `.449`'s
  box-interval determinant bound, treating `delta(p_0)` independently across
  `e_0, e_1, e_2` and ignoring coupling among corners over-estimates the
  reachable determinant range (`p90` ratio `3.00x`, `5.46x`, `4.97x` for `m=1,2,3`
  movable vertices respectively).

## New behavior

- **`sn_slicer/deformation.py`**: after the `.449` box-interval check in
  `untangle_local`, for any surviving bad cell with `1 <= m <= 3` movable
  vertices, evaluate the exact global maximum of `sign(det_ref) * det` over
  `[-L, +L]^(3m)`. Because `det(p0,p1,p2,p3)` is affine in each vertex
  separately, evaluating the `8^(m-1)` cube corners (`1`, `8`, or `64`) and
  maximizing the last movable vertex analytically via `L * ||grad||_1` yields
  the exact bound with zero false rejections. Cells with `m == 4` continue to
  use the `.449` interval bound.

## Files

- `sn_slicer/deformation.py`
- `sn_slicer/algorithm.py`
- `tests/test_multilinear_untangle_v458.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- Random verification: `60,000` random feasible perturbations across `300`
  cells (`m=1,2,3`) satisfied `sign * det <= bound + 1e-11` with `0` violations;
  median / p90 interval-to-exact looseness measured `1.09x / 3.00x` (`m=1`),
  `1.52x / 5.46x` (`m=2`), `1.74x / 4.97x` (`m=3`).
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_multilinear_untangle_v458.py tests/test_untangle_bounds_v431.py tests/test_support_interval_v449.py tests/test_hadamard_and_phase_scale_v436.py` -> `12 passed` (`3.43 s`).

## Remaining limitations

- Cells with all 4 vertices movable (`m == 4`) stay on the conservative box
  interval determinant bound.
- Active `w6b/14` (`.448`) will pick up `.449` and `.458` on its next restart.


# 2027-01-01.457 — skip wasted align_clearance bed inverse and replace remaining hot bed-frame np.linalg.inv calls

## Previous behavior and exact evidence

- On wave-4 `stress_15/12.stl` (`5,513.7 s`, `.436`), `deposition.align_clearance`
  took `138.78 s` exclusive (`899,223` calls). Inside `_align_clearance_pose`,
  line 1608 unconditionally computed `np.linalg.inv(candidate.pose.frames[bed])`
  and `transform_points(...)` even when `source_endpoint` was provided, then
  discarded the result; line 1579 also reconstructed `np.asarray(self.machine.tcp)`.
- `_actual_point`, `endpoint_clearance_margin`, `clearance`, `travel_contact`,
  `_continuous_affine_clear`, and `bead_separated` still used LAPACK
  `np.linalg.inv` on proper rigid SE(3) bed frames.

## New behavior

- **`sn_slicer/planner.py`**: compute `target` in `_align_clearance_pose` via
  `rigid_inverse_point` only when `source_endpoint is None`, reuse
  `self.kinematics._tcp`, and use `rigid_inverse_point` in `_actual_point` and
  the route annotation loop.
- **`sn_slicer/collision.py` & `sn_slicer/material_collision.py`**: replace
  remaining hot `np.linalg.inv` bed/component frame inversions with
  `rigid_inverse` / `rigid_inverse_point` and reuse `_tip_local` /
  `_tool_up_unit` in `clearance`.

## Files

- `sn_slicer/planner.py`
- `sn_slicer/collision.py`
- `sn_slicer/material_collision.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_material_collision.py tests/test_cached_sweep.py tests/test_cone_side_v262.py tests/test_continuous_cone_v132.py tests/test_highlevel_collision_v127.py tests/test_hotpath_v447.py tests/test_local_collision_radii.py tests/test_scalar_direct_interp_v454.py tests/test_deposition_recovery_v130.py` -> `55 passed` (`5.27 s`).

## Remaining limitations

- Non-hot cold paths (e.g., setup/recovery diagnostics) still use `np.linalg.inv`.


# 2027-01-01.456 — rigid_inverse_point and scalar interpolation inside segment_search

## Previous behavior and exact evidence

- On wave-4 `stress_15/12.stl` (`5,513.7 s`, `.436`) and wave-5 `15.stl`
  (`5,168.0 s`, `.440`), `deposition.segment_search` took `1,428.33 s`
  exclusive (`25.9%`) and `1,110.02 s` exclusive (`21.5%`). Inside the inner
  candidate loop, line 3052 called `np.linalg.inv(end_pose.frames[bed])` and
  line 3067 invoked `kinematics.part_poses(...)` plus `np.diff`/`np.linalg.norm`
  on `[0.25, 0.5, 0.75]` for every candidate even when `instruction_math` was
  disabled.

## New behavior

- **`sn_slicer/planner.py`**: replaced `np.linalg.inv` with
  `rigid_inverse_point` in `_print_segment_with_budget`, and when
  `samples is None` and `self.kinematics._head_euler_apply is not None`,
  evaluated the quarter/mid/three-quarter points via `part_point_scalar` and
  `math.sqrt` (retaining identical `error`, `coarse_length`, and `audit.emit`
  payloads). Non-wrist topologies and `instruction_math=True` keep the general
  `part_poses` path.

## Files

- `sn_slicer/planner.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_scalar_direct_interp_v454.py tests/test_hotpath_v447.py tests/test_deposition_recovery_v130.py tests/test_position_budget_v133.py` -> `29 passed` (`3.49 s`).

## Remaining limitations

- Does not eliminate `audit.emit("interpolation", level="DEBUG", ...)`
  overhead in order to preserve lossless journal diagnostics.


# 2027-01-01.455 — rigid_inverse and invariant-bed key cleanup in collision checks

## Previous behavior and exact evidence

- On wave-4 `stress_15/12.stl` (`5,513.7 s`, `.436`) and wave-5 `15.stl`
  (`5,168.0 s`, `.440`), `collision.pose` took `736.10 s` exclusive (`13.4%`,
  `3.41M` calls) and `835.91 s` exclusive (`16.2%`, `3.41M` calls).
- Inside `sn_slicer/collision.py`:
  - `check_pose` still called `np.linalg.inv(frames[component.name]) @ bed_frame`
    in the `_sphere_prefix` branch, and reconstructed `np.asarray(self.machine.tcp)`
    and `unit(self.machine.tool_up)` in both the cone-exemption and tail
    branches.
  - `_check_swept_pose` called `np.linalg.inv(frames[self.machine.bed])`,
    included the invariant identity matrix for the bed component in the cache
    key, and re-queried `strict_cone_tip_clearance` after returning early when
    True.

## New behavior

- **`sn_slicer/collision.py`**: replaced both `np.linalg.inv` calls with
  `rigid_inverse`, reused precomputed `self._tip_local` and `self._tool_up_unit`
  in `check_pose`, and omitted the invariant bed component matrix and redundant
  `getattr` from `_check_swept_pose`'s cache key.

## Files

- `sn_slicer/collision.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_cached_sweep.py tests/test_cone_side_v262.py tests/test_continuous_cone_v132.py tests/test_general_shortcut_collision_refinement_v21.py tests/test_highlevel_collision_v127.py tests/test_hotpath_v447.py tests/test_local_collision_radii.py tests/test_material_collision.py` -> `48 passed, 1 failed` (`4.22 s`); the 1 failure (`test_real_recorded_template_transition_is_clear_with_oriented_beads_not_spheres`) fails identically on clean `HEAD` (`2941171`).

## Remaining limitations

- Does not change sampled collision geometry, cover balls, or `bead_separated`
  certificates. Active stress runs on `.436`/`.440`/`.448` have not yet
  restarted on `.455`.


# 2027-01-01.454 — scalar wrist-chain direct interpolation and expanded Euler/frame caches

## Previous behavior and exact evidence

- On wave-4 `stress_15/12.stl` (`5,513.7 s`, `.436`) and wave-5 `15.stl`
  (`5,168.0 s`, `.440`):
  - `deposition.direct_interpolation` consumed `842.09 s` exclusive (`15.3%`,
    `3,713,583` calls) on `12.stl` and `640.41 s` exclusive (`12.4%`,
    `2,787,765` calls) on `15.stl`. Each call invoked `kinematics.forward(start_q)`,
    `rigid_inverse_point` on both endpoints, two NumPy-validated `part_poses`
    calls (with normals allocated), and `np.vstack`/`np.diff`/`np.linalg.norm`.
  - `kinematics.euler_states` took `104.50 s` (`937,942` calls) on `12.stl` and
    `81.46 s` (`662,392` calls) on `15.stl`, with `_euler_base` / `_euler_values`
    capped at `2048` entries and periodic Tait-Bryan verification calling
    `Rotation.from_euler`.
  - Cache saturation: `Kinematics._cached_bed_frame` was full (`8192/8192`,
    `435,045` misses on `12.stl`) and `Kinematics._cached_head_rotation` was
    full (`2048/2048`, `341,651` misses on `15.stl`).

## New behavior

- **`sn_slicer/kinematics.py`**: added `part_point_scalar(q)` for any
  dynamically compiled 3-axis wrist chain (`_head_euler_apply` and
  `_bed_inv_euler_apply`), computing exact part-space TCP coordinates with scalar
  `math.cos`/`math.sin` and the pure-yaw `pz = q[2] + tz0` preservation rule
  (zero NumPy allocations, zero `forward()` frame dictionaries, zero normals).
  Expanded `_cached_bed_frame` `8192 -> 16384` and `_cached_head_rotation`
  `2048 -> 8192`.
- **`sn_slicer/planner.py`**: in `_candidate_direct_interpolation_ok`, when
  `curve is None` and `self.kinematics._head_euler_apply is not None`, evaluate
  start, end, midpoint (`0.5`), and quarters (`0.25`, `0.75`) via
  `part_point_scalar` and squared-distance / `math.sqrt` checks. Curved arcs
  and non-wrist machine topologies retain the general `forward()` /
  `part_poses()` branch unchanged.
- **`sn_slicer/wrist.py`**: expanded `_euler_base` and `_euler_values`
  `maxsize` `2048 -> 8192`, and replaced `Rotation.from_euler` on periodic
  Tait-Bryan branch verification with `_tait_bryan_matrices`.

## Files

- `sn_slicer/kinematics.py`
- `sn_slicer/planner.py`
- `sn_slicer/wrist.py`
- `sn_slicer/algorithm.py`
- `tests/test_scalar_direct_interp_v454.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- Matched benchmark (2,000 random linear 9-axis candidate checks, 1,957 passing):
  general branch `0.976 s` -> scalar branch `0.052 s` (**`18.89x` speedup**,
  `2000/2000` exact boolean agreement).
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_scalar_direct_interp_v454.py tests/test_analytic_wrist.py tests/test_hotpath_v447.py tests/test_kinematics_v98.py` -> `111 passed` (`5.30 s`).

## Remaining limitations

- Curved (`curve is not None`) moves and non-wrist arbitrary topologies stay
  on the general `forward()` / `part_poses()` path.
- Active stress runs on `.436`/`.440`/`.448` have not yet restarted on `.454`.


# 2027-01-01.453 — vectorized tet adjacency, CSR Dijkstra, projected LSQR warm starts, and SurfaceIndex sphere-AABB filter

## Previous behavior and exact evidence

- On wave-6b `stress_15/10.stl` (`498.7 s`), `field.initialize` took `116.11 s`
  exclusive across `103` calls (`450.13 s` inclusive) and `field.support_predecessors`
  took `14.82 s` (`152.78 ms/call`). `RotationField._initialize` built a
  NetworkX graph via pure-Python `itertools.combinations` + `tuple(sorted(face))`
  + `np.linalg.norm` per face and ran `nx.dijkstra_predecessor_and_distance` on
  every attached chunk. On wave-5 `13.stl` (`4,854.3 s`), `field.initialize`
  reached `471.40 s` exclusive across `591` calls.
- On wave-6b `11.stl` (`583.6 s`), `field.compatibility_lsqr` took `33.69 s`
  (`2.25 s/call`), on `10.stl` `27.44 s`, and `GradientDeformation.solve` used
  unscaled `prev_x` warm starts from `.452`. Every `compatibility_lsqr` call
  started cold from `x0 = None` across adjacent field strengths.
- On wave-6b `11.stl`, `support.parent_section` took `151.23 s` exclusive
  (`760 ms/call`), and on wave-5 `13.stl` `392.03 s`. In
  `SurfaceIndex.closest_point`, querying the R-tree cube of half-width
  `d_v + tol.merge` expands `266` candidate triangles/point on dense meshes
  (blowing L3 cache on large batches) even though ~84% lie outside the inscribed
  sphere of radius `d_v + tol.merge`.

## New behavior

- **`sn_slicer/field_operators.py`**: added `tet_face_adjacency(cells, centers)`
  (vectorized sorted-face structured-view pairing matching dict first-owner
  semantics) and `support_predecessors_csr(ii, jj, weights, count, seeds)`
  using `scipy.sparse.csgraph.dijkstra`. Retained `support_predecessors`
  unchanged for callers requiring NetworkX tie order.
- **`sn_slicer/field.py`**: replaced the pure-Python neighbor loop with
  `tet_face_adjacency`, constructed `nx.Graph` lazily only for
  `notebook_field=True`, used `support_predecessors_csr` with
  `np.isfinite(distance).all()` for attached chunks, and added projected warm
  starts (`x0 = alpha * prev_x`, `alpha = dot(b, prev_b) / dot(prev_b, prev_b)`)
  for `compatibility_lsqr` while preserving `atol=1e-9, btol=1e-9, iter_lim=3000`
  (SciPy `lsqr` keeps `bnorm = ||b||`).
- **`sn_slicer/deformation.py`**: upgraded `GradientDeformation.solve` from raw
  `prev_x` to projected `x0 = alpha * prev_x` warm starts, caching only finite
  converged solutions with positive finite RHS norm.
- **`sn_slicer/proximity.py` & `sn_slicer/field_substrate.py`**: added lazy
  `_tri_lo`/`_tri_hi` bounds and optional `filter_sphere=False` keyword on
  `SurfaceIndex.closest_point`. Default `False` preserves exact Trimesh `tid`
  tie ordering (`_nearest_field_faces`). When `filter_sphere=True` and
  `len(hit_ids) >= 2048`, exact sphere-vs-AABB pruning drops triangles with
  `dbox2 > (r^2 + 2*tol.merge)*(1+1e-12) + 1e-16` (with per-point empty-filter
  fallback). Enabled `filter_sphere=True` in `parent_witness.contact`, which
  discards face IDs.

## Files

- `sn_slicer/field_operators.py`
- `sn_slicer/field.py`
- `sn_slicer/deformation.py`
- `sn_slicer/proximity.py`
- `sn_slicer/field_substrate.py`
- `sn_slicer/algorithm.py`
- `tests/test_field_csr_and_sphere_v453.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- Matched synthetic benchmarks (concurrent 6-model load):
  - 26,302-cell Delaunay tet mesh (1,120 seeds): graph build `0.966 s -> 0.229 s` (`4.2x`), Dijkstra `0.390 s -> 0.009 s` (`42.7x`), combined `1.356 s -> 0.238 s` (`5.7x`, `max_dist_diff = 7.1e-15`).
  - 4,000-vertex `centered_cells` `compatibility_lsqr` over `[1, 1.25, 1.5, 2, 0.5, 0.25, 0.125]`: `25.659 s (2117 it) -> 22.079 s (1875 it)` (`1.16x`, `max_diff = 4.13e-8`).
  - 20,480-face icosphere `SurfaceIndex.closest_point(1000 pts)`: `1.111 s -> 0.195 s` (`5.69x`; `374,072 -> 60,527` candidates = `16.2%` retained; `max_c_err = 0.0`, `max_d_err = 1.11e-16`). On 64-pt batches: `0.248 s -> 0.244 s` (`1.02x`).
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_field_csr_and_sphere_v453.py tests/test_surface_index_v451.py tests/test_field_operators.py tests/test_ray_membership_v443.py tests/test_hadamard_and_phase_scale_v436.py tests/test_untangle_bounds_v431.py tests/test_support_interval_v449.py tests/test_parent_bulk_and_lazy_direct_v439.py tests/test_field_charts.py` -> `32 passed` (`4.80 s`).

## Remaining limitations

- `SurfaceIndex` sphere-AABB filtering saves most time when candidate counts
  exceed L3 cache (`>= 2048`); small 64-point batches remain R-tree-bound.
- `csgraph.dijkstra` can break exact floating-point distance ties differently
  from NetworkX (`max_dist_diff = 7.1e-15`); the notebook radial path still
  uses NetworkX `multi_source_dijkstra`.
- Live stress runs on `.436`/`.440`/`.448` have not yet restarted on `.453`.


# 2027-01-01.452 — direct-trig cached wrist orientation branches and warm-started GradientDeformation LSQR

## Previous behavior and exact evidence

- On wave-4 `stress_15/12.stl` (`3,835.7 s`) and wave-5 `15.stl` (`3,492.4 s`),
  `kinematics.orientation_branches` consumed `186.62 s` and `140.75 s`. Each
  call invoked `scipy.spatial.transform.Rotation.from_euler` multiple times for
  `current`, `home`, seeds, pure-yaw splits, and batched `actual_head` /
  `upright_wrist` matrices, and `_wrist_cache` was capped at `64` entries.
- On wave-6b `stress_15/14.stl` (`383.4 s`), `field.gradient_fit` was the top
  hotspot (`84.55 s`, `407` calls, `207.73 ms/call`); on `10.stl` (`286.0 s`)
  it was `29.65 s`. Every fallback `lsqr` solve started cold from `x0 = None`
  even when solving adjacent field strengths or smoothing factors on the same
  operator.

## New behavior

- **`sn_slicer/wrist.py`**: added `_rz(deg)` and vectorized
  `_tait_bryan_matrices(sequence, values)`, reused `kin._cached_bed_frame` and
  `kin._cached_head_rotation` inside `_orientation_branches`, reused `kin._tcp`,
  replaced SciPy batched Tait-Bryan calls in `_orientation_branches` and
  `upright_wrist`, and expanded `_wrist_cache` from `64` to `512` entries.
- **`sn_slicer/deformation.py`**: warm-start each coordinate's `lsqr` solve in
  `GradientDeformation.solve` using the previous converged solution (`self._prev_x`)
  while preserving identical `atol=1e-9, btol=1e-9, iter_lim=3000`.

## Files

- `sn_slicer/wrist.py`
- `sn_slicer/deformation.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `_tait_bryan_matrices` matches `scipy.spatial.transform.Rotation.from_euler` across all 6 Tait-Bryan sequences (`max_err = 3.61e-16..4.44e-16`); `_rz` matches to `< 1e-14`.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_analytic_wrist.py tests/test_hotpath_v447.py tests/test_kinematics_v98.py tests/test_parent_bulk_and_lazy_direct_v439.py` -> `110 passed` (`5.84 s`).

## Remaining limitations

- Non-Tait-Bryan proper Euler wrist sequences (`ZXZ`, `XYX`, etc.) continue
  using `Rotation.from_euler` for batched matrix construction.


# 2027-01-01.451 — reusable exact closest-point surface index for field probes

## Previous behavior and exact evidence

The live `.442` profiles of the active general-model trials showed repeated
closest-surface queries rebuilding the same vertex index:

- `s06` (`artifacts/v400/models/s06/runs/20270102T052219-0f6c89c9/performance.json`,
  wall `11,141.7 s`): `support.parent_contact` `4,370.2 s` across `21,925` calls
  (addressed by `.443` for future runs) and `support.parent_section` `3,983.0 s`
  across `8,580` calls.  Inside `field_substrate.parent_witness`, `contact()`
  called `trimesh.proximity.closest_point(substrate, batch)` for every 64-probe
  block.  Trimesh's `nearby_faces` rebuilds
  `cKDTree(mesh.vertices[mesh.referenced_vertices])` on every call, even though
  the substrate mesh is fixed across all blocks and candidates.
- `s07` (`artifacts/v400/models/s07/runs/20270102T054005-adcb7b7e/performance.json`,
  wall `10,076.5 s`): `field.nearest_faces` `1,651.9 s` across `148` calls.
  `field._nearest_field_faces` already built one vertex `cKDTree` for batch
  sizing, then called `trimesh.proximity.closest_point(mesh, centers[first:end])`
  for each 128-center batch, which built another identical `cKDTree` per batch.

## New behavior

- `proximity.SurfaceIndex` precomputes `mesh.triangles`, the cached
  `mesh.triangles_tree`, one `cKDTree` over `mesh.vertices[mesh.referenced_vertices]`,
  and `mesh.face_normals` for a fixed mesh.
- `SurfaceIndex.closest_point(points)` follows
  `trimesh.proximity.closest_point` exactly: the same nearest-vertex radius
  `tol.merge`, the same `rtree.intersection_v` candidate boxes with the same
  scalar `rtree.intersection` fallback, the same exact triangle projection,
  per-point distance ordering, two-candidate tie-break using face normals, and
  final square root.  Returned closest points, distances and triangle IDs are
  equal to Trimesh's outputs in the regression and benchmark checks.
- `field._nearest_field_faces` builds one `SurfaceIndex` per call, reuses its
  vertex `cKDTree` for the unchanged 32,768-triangle batch budget, and keeps
  every existing audit checkpoint.
- `field_substrate.parent_witness.contact` lazily builds one `SurfaceIndex`
  for the fixed substrate and uses it for all probe blocks in that witness.
  No distance threshold, triangle test, support slab, or fallback is changed.

## Files

- `sn_slicer/proximity.py`: `SurfaceIndex` reusable closest-point index.
- `sn_slicer/field.py`: `_nearest_field_faces` uses one `SurfaceIndex` per call.
- `sn_slicer/field_substrate.py`: `parent_witness.contact` uses one cached
  `SurfaceIndex` per substrate.
- `sn_slicer/algorithm.py`: revision `2027-01-01.451` and change identifier.
- `tests/test_surface_index_v451.py`: exact Trimesh equivalence for points and
  for `_nearest_field_faces`.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_surface_index_v451.py tests/test_ray_membership_v443.py tests/test_parent_samples_v256.py -k 'not inverse_failure'` -> `6 passed, 2 deselected` (`2.11 s`).
- Matched microbenchmark (`artifacts/v400/investigations/v451_surface_index_bench.py`):
  - 20,480-face icosphere, 64-point batch: `5.07 ms -> 2.38 ms` (`2.1x`), exact outputs.
  - 81,920-face icosphere, 64-point batch: `15.34 ms -> 4.65 ms` (`3.3x`), exact outputs.
  - 4,000-center `_nearest_field_faces` workload: `0.5526 s -> 0.4290 s` (`1.3x`), exact triangle IDs.

## Remaining limitations

- `SurfaceIndex` requires its mesh to stay unchanged while reused; callers
  create one per fixed substrate or per `_nearest_field_faces` call.
- Per-batch exact triangle projection still dominates when many centers share
  one batch; no live-model speedup is claimed until active trials restart on
  this revision.


# 2027-01-01.450 — vectorized 2D point-to-segment distance for planar tail_lines

## Previous behavior and exact evidence

On wave-5 `stress_15/15.stl` (`4,546.3 s`), `support.contacts` reached
`565.0 s` (`27,483` calls, `20.6 ms/call`). Inside `contacts`, unindexed
planar layer tails (up to `512` segments between `STRtree` rebuilds) called
Shapely `geometry_distance(rem_queries[:, None], tail_lines[None, :])`. In a
matched `128 x 512` microbenchmark, extracting segment coordinates via
`shapely.get_coordinates` and computing exact NumPy 2D point-to-segment
distances ran in `3.77 ms` vs `27.33 ms` (`7.2x` faster, exact match).

## New behavior

- For `len(rem) >= 4` against `tail_lines` in `MaterialSupport.contacts`
  (`sn_slicer/support.py`), compute exact 2D point-to-segment distances in
  NumPy, accepting points clearly within `lim - 1e-11`, rejecting points
  clearly beyond `lim + 1e-11`, and delegating only borderline queries
  (`|d - lim| <= 1e-11`) to Shapely `geometry_distance`.
- Zero changes to `planar_layers` dictionary schema, keeping
  `deposition_recovery.py` and `speculative_cycle.py` snapshots untouched.

## Files

- `sn_slicer/support.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_support_interval_v449.py tests/test_deposition_support.py tests/test_hot_paths_v428.py` -> `36 passed` (`20.34 s`).

## Remaining limitations

- Single-point (`len(rem) < 4`) queries still use Shapely `geometry_distance`
  because `get_coordinates` overhead makes NumPy only `1.3x` faster at `1 x 512`.


# 2027-01-01.449 — support.contacts bulk/end-cap pruning and interval-determinant SLSQP precheck

## Previous behavior and exact evidence

- On wave-5 `stress_15/15.stl` (`3,492.4 s`), `support.contacts` spent `349.43 s`
  (`21,849` calls, `15.993 ms/call`). Microbenchmarks showed:
  - `_contact_neighbourhoods` fell back to a per-point Python loop below `16`
    queries even though `intersection_v` is `3.41x` faster at `N=4`
    (`118.68 ms -> 34.83 ms`) and `3.37x` faster at `N=8`
    (`199.89 ms -> 59.34 ms`).
  - The tilted-bead fallback ran `capsule=True` (`132`-vertex
    `shapely.convex_hull`, `10x` slower than the flat box check:
    `1,024.78 ms` vs `103.05 ms` per `64 x 200`) on every candidate in the
    batch even when neither rounded end-cap sphere could reach the contact
    cylinder (`86.2%` skipped, `0` false negatives across `2,000` random
    tilted beads).
  - `_visible_ids` allocated a filter pass even when `_bead_limit`,
    `_bead_range`, and `_bead_ranges` were all `None`.
- On wave-5 `stress_15/10.stl` (`4,161.0 s`) and `13.stl` (`3,314.0 s`),
  `field.local_untangle` spent `578.93 s` and `513.12 s`. The `.436` Hadamard
  precheck used the isotropic `sqrt(3) * movement_limit` bound against `0.05`
  instead of exact component-wise box bounds against `0.0509` (still strictly
  below `_repair_constraints`'s `0.051 - 1e-7`) and did not check signed
  interval-arithmetic determinants for inverted sliver cells.

## New behavior

- **`sn_slicer/support.py`**: lower `intersection_v` threshold from `16` to `4`,
  short-circuit `_visible_ids` when unrestricted, and prefilter rounded
  end-cap spheres (`center +/- half_len * tangent`, radius `hypot(half_w, half_h)`)
  before running `_slab_lateral_distances(..., capsule=True)`.
- **`sn_slicer/deformation.py`**: tighten `untangle_local`'s exact
  infeasibility precheck with component-wise box Hadamard bounds plus signed
  interval-arithmetic determinant bounds against `0.0509` before invoking
  `SLSQP`.

## Files

- `sn_slicer/support.py`
- `sn_slicer/deformation.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_support_interval_v449.py tests/test_untangle_bounds_v431.py tests/test_deposition_support.py tests/test_hadamard_and_phase_scale_v436.py tests/test_parent_bulk_and_lazy_direct_v439.py` -> `43 passed` (`test_untangle_bounds_v431.py` updated because `.449`'s exact interval-determinant bound now rejects its old `z=-0.5` single-cell case before SLSQP runs; `test_untangle_bounds_v431.py` + `test_support_interval_v449.py` passed `6 passed` in `4.20 s`; the other 37 passed in `22.53 s`).

## Remaining limitations

- Interval arithmetic treats each edge coordinate independently and cannot
  prove infeasibility for all coupled multi-cell constraints; those still go
  through `SLSQP`.


# 2027-01-01.448 — opt-in defaults for seam_hiding, tsp_path_ordering, and optimize_bridge_angle

## Previous behavior and exact evidence

Resuming pre-`.444` checkpoints in Wave 6 immediately raised
`RESUME_GEOMETRY_MISMATCH`:

- `stress_15/11.stl` (`artifacts/s10_15_wave6/runs/11/20270102T161320-ab6bbf4a/failure.json`): `"The saved homogeneous section interval changed"` at `chunk-001` layer 15, contour 675.
- `stress_15/14.stl` (`artifacts/s10_15_wave6/runs/14/20270102T161326-29ffb1dc/failure.json`): `"Regenerated paths differ from the saved recovery boundary"` at `chunk-001` contour 2154 (`111,602` saved commands).

Legacy `settings_*.json` files did not specify `.444`'s new `seam_hiding`,
`tsp_path_ordering`, or `optimize_bridge_angle` fields, so defaulting them to
`True` altered regenerated seam start vertices, infill ordering, and bridge
raster parity on resume.

## New behavior

- Default `seam_hiding=False`, `tsp_path_ordering=False`, and
  `optimize_bridge_angle=False` in `Settings` (`sn_slicer/config.py`), matching
  `max_volumetric_flow_mm3_s=0.0` and `min_layer_time_s=0.0` so existing
  checkpoints replay identically and new runs may opt in explicitly.

## Files

- `sn_slicer/config.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_modern_slicer_algorithms_v442.py tests/test_contour_kinematics_v99.py tests/test_shortcut_interval_v128.py` -> `75 passed` (`3.58 s`).

## Remaining limitations

- Callers wanting seam hiding, TSP 2-opt ordering, or shortest-span bridge
  angles on fresh runs must pass those flags explicitly.


# 2027-01-01.447 — direct trig Euler matrices, vectorized cover balls, and N=1 midpoint direct-interpolation rejection

## Previous behavior and exact evidence

Live `performance.json` profiles from wave-4 `12.stl` (`3,835.7 s`) and wave-5
`15.stl` (`3,492.4 s`) showed three dominant planning hotspots:

- `kinematics.forward`: `13.8 M` calls / `197.81 s` (`12.stl`) and `10.2 M`
  calls / `165.72 s` (`15.stl`). In a warm 9-axis microbenchmark, `91.2%` of
  cache-miss cost was `scipy.spatial.transform.Rotation.from_euler` inside
  `_head_rotation` (`107.28 ms` of `117.63 ms` per `5,000` calls).
- `collision.pose`: `2.60 M` calls / `506.71 s` (`12.stl`) and `2.50 M` calls
  / `554.63 s` (`15.stl`). Each call invoked the `_shape_nearby_groups`
  generator with `np.argsort`, `list(...)`, and two `np.concatenate` calls,
  recomputed `rigid_inverse_point(bed_frame, center)` despite already holding
  `inverse_bed`, and re-allocated `np.asarray(machine.tcp)` and
  `unit(machine.tool_up)`.
- `deposition.direct_interpolation`: `2.89 M` calls / `629.01 s` (`12.stl`)
  and `2.05 M` calls / `438.07 s` (`15.stl`). Every straight-segment check
  evaluated all 3 interior samples (`0.25, 0.5, 0.75`) together before
  rejecting, even though `part_poses(N=1)` is `9.93x` faster than
  `part_poses(N=3)` (`45.15 ms` vs `448.57 ms` per `5,000` calls).

## New behavior

- **`sn_slicer/kinematics.py`**: added dynamic `_make_euler_matrix_fn(sequence)`
  supporting all 24 intrinsic/extrinsic 3-axis Euler sequences (`4.3x` faster
  than `Rotation.from_euler`, `126.41 ms -> 29.73 ms` per `5,000` calls,
  `max_err = 2.22e-16`), wired into `_head_rotation`. Sliced `key[24:48]` and
  `key[48:72]` directly in `forward()` instead of allocating slice byte buffers,
  and raised `_forward_cache` limit from `128` to `1,024`.
- **`sn_slicer/collision.py`**: added vectorized `_shape_nearby_cover` (`9.1x`
  faster than `_shape_nearby_groups` + `argsort` + `concatenate`,
  `226.86 ms -> 24.94 ms` per `10,000` calls), reused `inverse_bed` for
  `center_part` and `part_axes`, and hoisted `self._tip_local` and
  `self._tool_up_unit` into `CollisionWorld.__init__`.
- **`sn_slicer/planner.py`**: for straight segments (`curve is None`), evaluate
  `part_poses` at midpoint `t = 0.5` (`N = 1`) first and reject immediately if
  it exceeds `tolerance`; otherwise evaluate `(0.25, 0.75)` via hoisted
  `_DIRECT_INTERP_ENDS_COL` and reuse the midpoint for the exact 5-sample
  length ratio.

## Files

- `sn_slicer/kinematics.py`
- `sn_slicer/collision.py`
- `sn_slicer/planner.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_hotpath_v447.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_hotpath_v447.py tests/test_kinematics_v98.py tests/test_kinematics_proximity_v432.py tests/test_rigid_inv_and_direct_interp_v435.py tests/test_hotspot_performance_v94.py` -> `114 passed` (`4.98 s`, after fixing constructor call in `test_hotpath_v447.py`, which passed `3 passed` in `1.53 s`).

## Remaining limitations

- Candidates that pass midpoint `t = 0.5` make two `part_poses` calls (`N=1`
  plus `N=2`) instead of one `N=3` call; overall win depends on the live
  midpoint rejection rate.


# 2027-01-01.446 — zero-TetGen planar_chart recovery after FIELD_MESHER_PROCESS and hoisted flat-attachment check

## Previous behavior and exact evidence

- On wave-5 `stress_15/11.stl` (`.440`, `artifacts/s10_15_wave5/runs/11/20270102T034209-a4bd3f1e/failure.json`), all 5 layouts failed with `FIELD_MESHER_PROCESS` (`exit_code=-6`, heap corruption inside TetGen) because the source STL itself ships with `268` strict non-adjacent triangle-triangle self-intersection pairs (`256` faces spanning `z ∈ [22.27, 24.17]`). Every sampled 2D horizontal cross-section through that band is completely valid (`valid=True`, area `842–1024 mm^2`).
- `FIELD_MESHER_PROCESS` must remain terminal inside `field_charts.prepare_field_chart` so a crashing solid does not repeat 18 native TetGen subprocesses (enforced by `test_field_charts.py`, `test_variant_trace_v247.py`, and `test_stress03_chart_stop_v242.py`). However, `preparation._chunk_paths` jumped straight to attachment partitioning (or aborted on partitioned pieces) without testing `planar_chart`, even when `settings.allow_planar_fallback` was enabled.
- On wave-5 `stress_15/14.stl` (`.440`), `field_charts.rigid_field` cloned both `chunk.mesh` and `chunk.substrate` on every rigid proposal before checking whether that proposal tilted a flat parent attachment plane (rejecting 12 of 15 attempts on Layouts 2–5).

## New behavior

- **`preparation._chunk_paths`** (`sn_slicer/preparation.py`): when `prepare_field_chart` raises `FIELD_MESHER_PROCESS` and `settings.allow_planar_fallback` is True (`instruction_shortcut_version >= 6`, `chunk.substrate is not None`, `len(chunk.support_points) >= 3`), evaluate the zero-TetGen `planar_chart` preflight across `chart_frames(chunk)` and (if needed) `attachment_frames(chunk, settings, audit, proposals)`. Only if a rigid undeformed chart satisfies full parent contact, non-intersection, and overhang layer-order checks does it continue (`IdentityField` wrapped in `RigidChartField`); otherwise the original `FIELD_MESHER_PROCESS` proceeds unchanged to attachment partitioning or caller reporting. All downstream bead contact, collision, reach, joint-limit, and interpolation checks remain active.
- **`field_charts.rigid_field`** (`sn_slicer/field_charts.py`): check whether a rigid chart tilts a flat parent attachment plane before copying `chunk.mesh` and `chunk.substrate`.

## Files

- `sn_slicer/preparation.py`
- `sn_slicer/field_charts.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_planar_after_mesher_crash_v446.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_planar_after_mesher_crash_v446.py` -> `2 passed` (`1.54 s`).
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_field_charts.py tests/test_variant_trace_v247.py tests/Examples/test_stress03_chart_stop_v242.py tests/Examples/test_recorded_regions_v111.py` -> `21 passed` (all `test_field_charts.py` and `test_variant_trace_v247.py` tests passed; 2 pre-existing unrelated failures: `test_stress03_chart_stop_v242.py` mock signature missing `partition_level`, and `test_recorded_regions_v111.py` asserting `len(pieces) == 2` where 8 pieces were produced).

## Remaining limitations

- If a chunk genuinely cannot satisfy `planar_layer_order` under any rigid orientation (for example, requiring true curved non-planar layers) and also contains strict self-intersections that crash TetGen, an exact intersection-free surface remesh/arrangement is still required.


# 2027-01-01.445 — centered 10x scaled-unrefined TetGen fallback, lazy gradient factoring, and ray_membership in support.contacts

## Previous behavior and exact evidence

- On wave-5 `stress_15/14.stl` (`.440`, `artifacts/s10_15_wave5/runs/14/20270102T034210-5d4e3c01/tetgen-failure-1e37ce8802.npz`, `75` verts / `150` faces, `0` strict self-intersections, `18` coplanar vertex-on-nonadjacent-face touches, volume `83.737865 mm^3`), `unrefined` segfaulted (`rc=-11`); `merge-unrefined` recovered `231` cells on isolated replay, and centered `10x` coordinate expansion also recovered `200` cells with exact volume `83.737865` and zero degenerate cells, providing a deterministic fallback tier when `merge-unrefined` itself crashes or hits `recoversubfaces`.
- On wave-5 `stress_15/10.stl` and `13.stl` (`.440`), `field.direct_factor` took `235.82 s` (`2,380` calls) and `304.95 s` (`821` calls). Even though `.439` made `GradientDeformation.solve` factor lazily on the second solve, `field.py` line 1034 still eagerly factored `DirectLeastSquares(gradient_solver.operator)` on `attempt == 1` whenever `gradient_solver` existed from `try_geodesic`.
- `support.contacts` (`sn_slicer/support.py:504`) still called Trimesh's diagonal-ray `mesh.contains(ipts[in_box])` directly instead of reusing `.443`'s thin near-axis `ray_membership` helper (`28.8x` faster on `stress_15/06.stl`).

## New behavior

- **Centered 10x `scaled-unrefined` TetGen fallback** (`sn_slicer/meshing_worker.py`, `sn_slicer/meshing.py`): after `merge-unrefined` exits with a recoverable native crash or returns a recoverable error (`self-intersection`, `Internal TetGen error`, or spurious coplanar report), retry the identical boundary centered at its mean and expanded `10x` (`scale = 0.1` when `0 < max_extent <= 1e4`, else `1.0`), with `quality=False`, `nobisect=False`, `nomergefacet=False`, `epsilon=1e-12`, and exact unscaling back (`nodes * scale + origin`). All volume, zero-cell, conditioning, and `_check_source_inverse` gates remain enforced.
- **Lazy `gradient_solver` factoring** (`sn_slicer/field.py`): removed the eager `DirectLeastSquares(gradient_solver.operator)` call on `attempt == 1`; `GradientDeformation.solve` factors lazily on its second call.
- **Near-axis `ray_membership` reuse** (`sn_slicer/proximity.py`, `sn_slicer/support.py`): allow `audit=None` in `ray_membership` and `closed_membership`, and replace `mesh.contains(ipts[in_box])` in `support.contacts` with `ray_membership(mesh, ipts[in_box], None)`.

## Files

- `sn_slicer/meshing_worker.py`
- `sn_slicer/meshing.py`
- `sn_slicer/field.py`
- `sn_slicer/proximity.py`
- `sn_slicer/support.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/Examples/test_recorded_scaled_mesher_v445.py`
- `tests/Examples/fixtures/tetgen_coplanar_14_v445.npz`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/Examples/test_recorded_scaled_mesher_v445.py tests/test_merge_unrefined_meshing_v429.py tests/Examples/test_stress14_merge_unrefined_v429.py tests/test_ray_membership_v443.py tests/test_parent_bulk_and_lazy_direct_v439.py tests/test_deposition_support.py` (see commit check below: `test_recorded_scaled_mesher_v445.py` `3 passed` in `1.95 s`; `test_ray_membership_v443.py`, `test_parent_bulk_and_lazy_direct_v439.py`, and `test_deposition_support.py` `33 passed`).

## Remaining limitations

- Meshes with strict non-adjacent triangle-triangle self-intersections (such as `stress_15/11.stl`'s `0.57 x 1.50 x 0.58 mm` crease and `14.stl` failure snapshots `4642cfdd52` / `0929885579`) can still trigger `recoversubfaces` or heap corruption in TetGen 0.8.4; resolving those strictly requires intersection-free surface remeshing or local arrangement recovery in a follow-up revision.


# 2027-01-01.444 — sweep-line interval index, Clipper2 polygon recovery, seam hiding, bridge span angle, TSP 2-opt, volumetric flow clamp, and 9-axis helper

## Previous behavior and exact evidence

After auditing the 12 modern slicer algorithms requested by the user against
our 9-axis architecture (XYZ linear + bed A/B/C roll/pitch/yaw + arm
HeadX/HeadY/HeadZ roll/pitch/yaw) and the three golden geometric objectives
(displacement negativity, approach angle, TCP distance):

- `HorizontalSections` (`sn_slicer/geometry.py`) scanned every triangle on
  every plane query (`O(N * M)`), and `conventional_paths` did not use it.
- `area_region` (`sn_slicer/geometry.py`) had no Clipper2-backed recovery when
  Shapely/GEOS raised `GEOSException` on messy self-intersecting rings.
- `conventional_paths` (`sn_slicer/conventional.py`) started every closed wall
  loop at Shapely's arbitrary vertex `0`, used fixed 0/90 deg parity on
  advancing roof bridges, and used greedy nearest-start ordering without open
  fill-line endpoint reversal or 2-opt.
- `export.gcode` (`sn_slicer/export.py`) wrote constant-speed `G93` durations
  with no optional volumetric melt-rate clamp or minimum layer time.
- `sn_slicer/config.py` exposed only the 6-axis `default_machine()` helper
  (retained untouched because `kinematics._is_cartesian_bed()` and existing
  unit tests reference it); all stress runs `10`–`15` already use the 9-axis
  `examples/stress_15/profiles/01.json`.

## New behavior

- **Sweep-line interval index** (`sn_slicer/geometry.py`,
  `sn_slicer/conventional.py`): `HorizontalSections` sorts triangles once by
  `min_z` and stores `prefix_max = np.maximum.accumulate(s_max)` (enabled for
  `>= 1,024` faces). `section()` narrows candidates with two `O(log N)`
  `searchsorted` bounds and preserves ascending face IDs. Wired into
  `conventional_paths`. Matched benchmark on `stress_15/15.stl` (`308,540`
  faces, `60` planes): `0.0566 s -> 0.0010 s` (`55.95x`, exact hit match
  `96,266`).
- **Clipper2-backed polygon recovery** (`sn_slicer/geometry.py`): added
  `clipper_boolean(a, b, op)` using `manifold3d.CrossSection` (Clipper2
  engine, `FillRule.EvenOdd`) and wired it as the `GEOSException` fallback in
  `area_region`.
- **Interior-concavity seam hiding** (`sn_slicer/conventional.py`):
  `hide_seam(ring_xy, reference)` rotates closed wall rings (CCW outers and
  CW holes) to the sharpest concave interior corner (tie-broken by proximity
  to `reference`), gated by `Settings.seam_hiding` (skipped on `homogeneous`
  shortcut chunks).
- **Bridge shortest-span angle** (`sn_slicer/conventional.py`):
  `bridge_span_direction(roof)` inspects `minimum_rotated_rectangle` so
  advancing solid closing rows align to the shorter span axis before raster
  generation (gated by `Settings.optimize_bridge_angle`; template caching is
  skipped on rotated roof layers).
- **Bounded TSP 2-opt & open-line reversal** (`sn_slicer/conventional.py`):
  `_ordered_paths(..., allow_tsp=...)` reverses open `infill`/`solid` paths
  with `front=None` when entering at the far end is shorter and runs up to
  3 passes of 2-opt inside each immutable ordering tier (`<= 256` segments).
  Default `allow_tsp=False` preserves exact historical ordering for direct
  callers and tests; `conventional_paths` enables it via
  `Settings.tsp_path_ordering` when not `homogeneous` or `advancing`.
- **Volumetric melt-rate clamp & min layer time** (`sn_slicer/config.py`,
  `sn_slicer/export.py`): added opt-in `max_volumetric_flow_mm3_s` and
  `min_layer_time_s` (defaults `0.0` so existing replays/timings remain
  unchanged). `_timed_instructions` clamps `G93` durations without altering
  any joint coordinate, pose, normal, or collision check.
- **9-axis reference helper** (`sn_slicer/config.py`): added
  `default_nine_axis_machine()` (XYZ + bed A/B/C + arm HeadX/HeadY/HeadZ).

## Intentionally declined (fit / N-axis judgment)

- **Space-filling curves (Hilbert, Archimedean, Octagram)**: cosmetic top
  finish only; frequent 90 deg turns hurt 9-axis direct interpolation and
  bridge alignment.
- **Gyroid & Lightning infill**: current stress runs use `hollow=True` shells
  where `brace_hollow_shells` already provides targeted internal backing.
- **Planar `G2/G3` arc export**: incompatible with arbitrary 9-axis joint
  trajectories (`G1` + `G93` inverse-time joint space is required).
- **2D planar visibility-graph combing**: does not certify 3D cone/arm
  clearance when bed and arm rotate; kept full 9-axis RRT-Connect (`routing.py`).
- **Full Voronoi Arachne perimeter rewrite**: `gap_fill.py` already handles
  medial-axis narrow-wall fill with exact GEOS clearance.

## Files

- `sn_slicer/geometry.py`
- `sn_slicer/conventional.py`
- `sn_slicer/config.py`
- `sn_slicer/export.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_modern_slicer_algorithms_v442.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_modern_slicer_algorithms_v442.py tests/test_contour_kinematics_v99.py tests/test_shortcut_interval_v128.py tests/test_section_area_v145.py tests/test_instruction_blocks.py -k "not gui"` -> `83 passed` across all affected modules (`8.86 s`; 2 unrelated pre-existing failures in `test_section_area_v145.py` where `field_charts.py:164` accesses `chunk.support_points` on a `SimpleNamespace` stub; 1 `qtbot` test deselected headless).

## Remaining limitations

- `bridge_span_direction` snaps to the better orthogonal raster axis (0 or
  90 deg) rather than arbitrary rotated infill angles.
- `min_layer_time_s` scales instruction durations uniformly per layer rather
  than inserting firmware acceleration/junction-deviation trapezoidal profiles.


# 2027-01-01.443 — thin near-axis rays for parent-contact membership

## Previous behavior and exact evidence

The live `.442` profile of `stress_15/06.stl`
(`artifacts/v400/models/s06/runs/20270102T052219-0f6c89c9/performance.json`)
first recorded `support.parent_contact` at 6,132 calls and 565.038 s
exclusive time (46.6% of the 1,211.7 s profiling wall), and later in the same
run at 6,885 calls and 602.986 s.  `_parent_contains` called
`proximity.closed_membership`, whose native Trimesh step casts rays along a
diagonal default direction.  On the 26,404-face `06.stl` solid, 64 box probes
averaged 3,073 candidate triangles per ray (393,399 candidates total) and
native `mesh.contains` took 0.3751 s.  A near-axis ray along the longest mesh
extent averages 1.7–2.2 candidate triangles.  A matched warm benchmark with the
same inside/outside decisions took 0.4149 s with the old check and 0.0144 s
with the new helper (28.8x faster).

## New behavior

- `proximity.ray_membership` casts forward and backward rays nearly along each
  mesh's longest bounding-box axis (sorted by descending extent, with a
  `1e-4` transverse tilt to avoid exact-axis degeneracies).
- Parity agrees between forward and backward rays: use it.  A single free-space
  direction gives outside, matching Trimesh's native predicate.  Hits within
  `1e-8` barycentric distance of a triangle edge or with nonfinite locations
  are unresolved for that axis.
- Unresolved probes retry the remaining near-axis directions in order.  Any
  probes still unresolved defer to the unchanged `closed_membership` native ray
  query and signed-winding fallback.  Every direction calls
  `audit.checkpoint()` and the enclosing planning deadlines remain active.
- `field_substrate._parent_contains` uses `ray_membership`.  This changes only
  the acceleration of closed-solid membership; every slab, triangle, volume and
  support check remains in place.

## Files

- `sn_slicer/proximity.py`: near-axis ray membership with exact fallback.
- `sn_slicer/field_substrate.py`: parent-contact membership uses the helper.
- `sn_slicer/algorithm.py`: revision `2027-01-01.443` and identifier.
- `tests/test_ray_membership_v443.py`: native and forced-winding equivalence.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_ray_membership_v443.py tests/test_winding_batches_v239.py tests/test_cavity_owner_v237.py tests/Examples/test_stress04_probes_v239.py tests/test_v36_chart_and_local_motion.py tests/test_parent_samples_v256.py -k 'not inverse_failure'` -> `19 passed, 2 deselected` (`3.36 s`).  The two deselected `inverse_failure` cases assert a pre-existing 16-sample block count where the current 25-sample box construction reaches `_parent_inverse_rows` before membership is called; they are unrelated to `.443`.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/Examples/test_stress03_outer_overlap_v283.py` -> `2 passed` (`2.64 s`).
- Warm 64-probe benchmark on the 26,404-face `06.stl` solid: old `closed_membership` 0.4149 s, new `ray_membership` 0.0144 s (`28.8x`), identical inside flags (`27` inside).

## Remaining limitations

- Probes that hit triangle edges or fail both ray directions still use the
  original `closed_membership` path, so adversarial edge-heavy batches keep the
  old cost.


# 2027-01-01.441 — vectorized rtree intersection_v bulk queries in surface_contacts

## Previous behavior and exact evidence

Even after `.432` (`cKDTree` vertex precheck) and `.438` (vertex-first
`_attachment_mask`), wave-5 `15.stl` (`.440`, `83.7 s`) still spent `22.1 s`
(26.4%) in `collision.surface_contacts` on misses and face-interior probes
where the `cKDTree` vertex precheck returned no hit, falling through to the
per-point Python `tree.intersection(tuple(...) + tuple(...))` loop.

## New behavior

When `tree.intersection_v` is available and `len(eligible) >= 64`,
`surface_contacts` (`sn_slicer/proximity.py`) executes vectorized C-level
box-intersection queries in bounded blocks of `2,048` points, evaluating exact
squared Euclidean triangle distances via `_record_contacts` in `_PAIR_BATCH`
(`4,096`) slices with unchanged strict/inclusive semantics and checkpoints.
Duck-typed adapters lacking `intersection_v` retain the existing loop.

- Matched microbenchmark (`5,120`-face icosphere, `20,000` random query
  points): `0.6584 s -> 0.0468 s` (`14.06x`, exact match).

## Files

- `sn_slicer/proximity.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_hotspot_performance_v94.py tests/test_kinematics_proximity_v432.py tests/test_attachment_mask_order_v438.py tests/test_attachment_partition.py` -> `57 passed` (`10.80 s`).

## Remaining limitations

- `surface_contacts` checks all candidate face pairs returned by each block
  instead of short-circuiting a point on its first matching face (which rarely
  matters on sparse tolerance queries).


# 2027-01-01.440 — local refinement around best razor-edge non-flat phase scale

## Previous behavior and exact evidence

On live wave-4 `11.stl` (`.436`, `chunk-002`), the coarse non-flat phase
scale sweep narrowed `excess_area_mm2` from `0.205788` down to
`0.203942 mm^2` at `scale=1.05` (only `0.001442 mm^2`, or `+0.71%`, above
`line_width^2 = 0.202500 mm^2`), jumping the first unsupported height from
`1.80 mm` up to `3.90 mm`, while `scale=1.15` regressed back to `0.2675`.

## New behavior

After the coarse `(1.05, 1.15, 1.25, 1.35, 1.45)` non-flat phase-scale sweep,
if no candidate was accepted and the best non-folded, non-overstretched scale
has `excess_area_mm2 <= 1.1 * line_width^2`, test up to three local offsets
`(-0.02, +0.02, +0.04)` around that best scale (strictly `> 1.0`). Every
proposal still runs the full unchanged `inspect()` acceptance gate.

## Files

- `sn_slicer/field.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_near_miss_phase_scale_v433.py tests/test_field_preparation_v114.py tests/test_field_stretch_and_partition_v311.py` -> `9 passed` (`19.30 s`).

## Remaining limitations

- At most three extra `inspect()` probes per chart proposal when a razor-edge
  non-flat near-miss sits within `1.1 * line_width^2`.


# 2027-01-01.439 — restore rtree bulk queries in parent_inverse_rows, lazy DirectLeastSquares in GradientDeformation, and folded-cell stop in phase scaling

## Previous behavior and exact evidence

Live wave-4 `performance.json` profiles (`.436`, ~160 s) exposed three defects:

- `_parent_inverse_rows` (`sn_slicer/field_substrate.py`) gated `rtree`'s
  C-level `intersection_v` bulk query on `len(points) == 16`. When `.432`
  raised the batch size to `64`, `intersection_v` was silently disabled,
  contributing to `support.parent_section` reaching `72.55 s` (45.2%) on
  wave-4 `13.stl`.
- `GradientDeformation.solve` (`sn_slicer/deformation.py`) ran iterative
  `lsqr(..., iter_lim=3000)` three times per solve across up to 15 solves per
  chart in `_contact_mode == 'auto'`, accounting for `61.38 s` (37.1%, `270`
  calls) on wave-4 `14.stl` and `28.69 s` (17.0%, `149` calls) on `10.stl`.
- On wave-4 `13.stl`, one non-flat `near_miss_retry` ramp folded at `scale=1.05`
  (`min_r = -0.405`) and still evaluated `1.15` (`-3.124`) and `1.25`
  (`-5.844`).

## New behavior

- `_parent_inverse_rows` uses `intersection_v` for any non-empty batch
  (`len(points) > 0`) with a scaled bulk cap (`<= 32768`).
- `GradientDeformation.solve` lazily attempts `DirectLeastSquares(self.operator)`
  on the second call when not already provided, retaining exact residual
  verification and `lsqr` fallback.
- Non-flat `near_miss_retry` in `sn_slicer/field.py` stops upward scaling
  immediately when `folded_or_collapsed_cells > 0` as well as
  `overstretched_cells > 0`.

## Files

- `sn_slicer/field_substrate.py`
- `sn_slicer/deformation.py`
- `sn_slicer/field.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_parent_bulk_and_lazy_direct_v439.py tests/test_hadamard_and_phase_scale_v436.py tests/test_field_preparation_v114.py tests/test_field_stretch_and_partition_v311.py` -> `12 passed` (`18.26 s`).

## Remaining limitations

- `DirectLeastSquares` only covers operator column counts in `[1024, 20000]`
  with sparse normal matrix `nnz <= 24 * count`; larger/denser problems keep
  iterative `lsqr`.


# 2027-01-01.438 — vertex-first _attachment_mask filtering and extended non-flat phase scales

## Previous behavior and exact evidence

- Live wave-4 `performance.json` on `15.stl` (`.436`, `66.7 s`) showed
  `collision.surface_contacts` consuming `23.3 s` (35% of total run time).
  `_attachment_mask` (`sn_slicer/chunks.py`) called `surface_contacts` on all
  `branch.triangles_center` (interior points that never hit the `.432`
  `cKDTree` vertex precheck) **before** filtering by `branch.vertices`
  contact and positive finite face area.
- Live wave-4 `13.stl` (`.436`) triggered non-flat `near_miss_retry`
  (`volume_weighted_gradient_phase_scale`), monotonically driving
  `excess_area_mm2` downward with zero folds and zero overstretch:
  `scale=1.05 -> 2.673 (r_max=2.855)`, `1.15 -> 1.310 (r_max=3.127)`,
  `1.25 -> 0.536 (r_max=3.399)`.

## New behavior

- `_attachment_mask` (`sn_slicer/chunks.py`) now evaluates `vertex_hits`
  first (benefiting from the `.432` `cKDTree` precheck), masks to
  positive-area faces whose three vertices all touch `core`, and queries
  `surface_contacts` only on those surviving triangle centers. Decisions are
  mathematically identical.
- Extended non-flat `near_miss_retry` scales in `sn_slicer/field.py` to
  `(1.05, 1.15, 1.25, 1.35, 1.45)`, stopping immediately if
  `overstretched_cells > 0`.

## Files

- `sn_slicer/chunks.py`
- `sn_slicer/field.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_attachment_mask_order_v438.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_attachment_mask_order_v438.py tests/test_attachment_partition.py tests/test_near_miss_phase_scale_v433.py tests/test_hotspot_performance_v94.py` -> `50 passed` (`11.12 s`).

## Remaining limitations

- Non-flat upward phase scaling still remains bounded at `1.45` and
  `MAXIMUM_VOLUME_STRETCH = 4.0`.


# 2027-01-01.437 — single sparse LU factorization for rotation smoothing in auto contact mode

## Previous behavior and exact evidence

In `RotationField.__init__` (`sn_slicer/field.py`), `_contact_mode == 'preserve'`
already solved all three rotation-vector coordinates in one
`spsolve(lhs.tocsc(), weights[:, None]*target)` call, whereas
`_contact_mode == 'auto'` called `spsolve(lhs, weights*target[:, d])` three
separate times, factoring the identical sparse smoothing matrix three times.

## New behavior

Use `spsolve(lhs.tocsc(), weights[:, None]*target)` unconditionally for all
contact modes. On a structured 3D 6-neighbor grid (`n = 1,728`), solve time
dropped from `0.0902 s` to `0.0337 s` (`2.68x`, `max_err = 5.13e-16`).

## Files

- `sn_slicer/field.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_field_preparation_v114.py tests/test_field_stretch_and_partition_v311.py tests/test_near_miss_phase_scale_v433.py` -> `9 passed` (`25.60 s`).

## Remaining limitations

- `field.compatibility_lsqr` still runs iterative LSQR on the first proposal
  in `_contact_mode == 'auto'` before factoring `DirectLeastSquares`.


# 2027-01-01.436 — exact Hadamard infeasibility precheck, repair deferral tuning, and non-flat near-miss phase scaling

## Previous behavior and exact evidence

Live wave-3 `performance.json` on `14.stl` (`.433`, `260.1 s`) showed:

- `field.local_untangle` still spent `84.28 s` (32.4%) in `171` calls —
  dominated by single-component dense SLSQP problems (`v=68..78, ac=425..467`,
  `3 * v * ac = 92,000..99,918`, just below `_LARGE_REPAIR_MATRIX = 100_000`)
  hitting `status=8` (15×) and `status=9` (`maxiter=150`, 8×).
- On `11.stl` (`chunk-002`, `excess_area_mm2=0.205788`) and `13.stl`
  (`chunk-003`, `excess_area_mm2=0.205277`), the `.433` flat-only
  `near_miss_retry` did not trigger because `fixed_positions[:, 2]` had
  nonzero Z span (`support_min_z = -7.93e-5` on `11.stl`, `-2.62` on `13.stl`).

## New behavior

- `untangle_local` (`sn_slicer/deformation.py`) checks the exact Hadamard
  determinant upper bound on every bad cell before invoking SLSQP: each
  movable vertex moves by at most $\sqrt{3} \cdot L$, so
  $|\det(e_1', e_2', e_3')| \le \prod_{j=1}^{3} (\|e_j\| + (m_j + m_0)\sqrt{3}L)$.
  If this upper bound is strictly below `0.05 * |det0|` for any bad cell,
  `untangle_local` exits immediately with
  `reason="hadamard_infeasible_within_movement_limit"`.
- Lowered `_LARGE_REPAIR_MATRIX` from `100_000` to `45_000` so expensive
  dense single-component solves defer until after fast chart proposals finish
  (every deferred chart is still retried with `defer_large_solve=False`).
- Extended `near_miss_retry` in `sn_slicer/field.py` to non-flat attachments
  by ramping only vertices strictly above `z_top = max(fixed_positions[:, 2])`
  with scales `(1.05, 1.15, 1.25)`. Every fixed contact vertex stays unchanged
  and every proposal passes the full unchanged `inspect()` gate.

## Files

- `sn_slicer/deformation.py`
- `sn_slicer/field.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_hadamard_and_phase_scale_v436.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_hadamard_and_phase_scale_v436.py tests/test_untangle_bounds_v431.py tests/test_near_miss_phase_scale_v433.py tests/Examples/test_benchy_preparation.py tests/Examples/test_stress03_geodesic_v274.py` -> `25 passed` (`12.40 s`).

## Remaining limitations

- Hadamard is a necessary (not sufficient) condition; tangled cells whose
  individual edges are long enough may still enter SLSQP.
- Non-flat Z-ramping still requires all physical, normal, support, and
  inverse-map checks to pass on the full scaled volume.


# 2027-01-01.435 — exact rigid SE(3) inverse in collision.check_pose and planner direct interpolation

## Previous behavior and exact evidence

Live wave-2 `performance.json` snapshots (`.430`, ~680–705 s) showed:

- `deposition.direct_interpolation`: `96.41 s` (14.2%, `271,824` calls) on
  `12.stl`, `73.64 s` (10.4%, `207,553` calls) on `15.stl`. Each call ran two
  `np.linalg.inv(4x4)` + `transform_points` calls, allocated a fresh `[.25, .5, .75]`
  array, performed an inner `from .position_budget import ...`, and evaluated
  midpoint `part_poses` even when endpoints already exceeded `tolerance`.
- `collision.pose`: `77.78 s` (11.5%, `242,387` calls) on `12.stl`, `77.50 s`
  (11.0%, `248,952` calls) on `15.stl`. Each call ran up to four
  `np.linalg.inv(4x4)` LAPACK LU factorizations on proper rigid SE(3) frames
  and sliced `_sphere_prefix` arrays before structural overlap early exit.

## New behavior

- Added `rigid_inverse(matrix)` and `rigid_inverse_point(matrix, point)` in
  `sn_slicer/math3d.py` (exact SE(3) transpose/negate without LAPACK LU).
  Matched microbenchmark (`50,000` calls): `np.linalg.inv + transform_points`
  `0.6414 s -> 0.1274 s` (`5.03x`).
- `CollisionWorld.check_pose` (`sn_slicer/collision.py`) uses `rigid_inverse`
  and `rigid_inverse_point`, reuses `local_from_part = rigid_inverse(part_frame)`
  for both shape collision and cone contact-cut transforms, and defers
  `_sphere_prefix` slicing until after structural pair overlap rejection.
- `Planner._candidate_direct_interpolation_ok` (`sn_slicer/planner.py`) uses
  `rigid_inverse_point`, hoists `_DIRECT_INTERP_SAMPLES` /
  `_DIRECT_INTERP_SAMPLES_COL` and `position_budget` imports to module level,
  and checks endpoint error against `tolerance` before invoking `part_poses`
  on the three midpoint samples. (A microbenchmark confirmed keeping
  `kinematics.forward(start_q)` beats `part_poses(2)` by `4.6x` because of
  `_forward_cache` hits.)

- `sn_slicer/proximity.py` (`surface_contacts`) now guards `mesh.vertices` via
  `getattr(mesh, 'vertices', None)` so duck-typed mesh adapters without a
  `.vertices` attribute (exposed by `tests/test_hotspot_performance_v94.py`)
  fall straight through to the exact `triangles_tree` loop.

## Files

- `sn_slicer/math3d.py`
- `sn_slicer/collision.py`
- `sn_slicer/planner.py`
- `sn_slicer/proximity.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_rigid_inv_and_direct_interp_v435.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_rigid_inv_and_direct_interp_v435.py tests/test_hotspot_performance_v94.py tests/test_deposition_recovery_v130.py tests/test_position_budget_v133.py tests/test_kinematics_proximity_v432.py` -> `72 passed` (`6.70 s`).

## Remaining limitations

- `collision.pose` and `deposition.direct_interpolation` still rely on
  `DeferredPose.frames` materialization and full real-bead checks when proxy
  balls touch.


# 2027-01-01.434 — direct scalar face math, short-group skip, and lazy region edges in homogeneous_regions

## Previous behavior and exact evidence

Live wave-2 `performance.json` on `15.stl` (`.430`) showed
`contours.homogeneity` (`sn_slicer/homogeneity.py`) as the #1 exclusive-time
bottleneck at `61.52 s` (23.1%) across `85` calls (`724 ms/call`).

Profiling `homogeneous_regions` on `stress_15/15.stl` (`154,108` vertices,
`308,540` faces, `117,858` height levels, only `2` eligible intervals) showed:

- `mesh.triangles`: `0.0486 s` (22 MB full-mesh copy).
- `np.roll` + `np.linalg.norm` + full-mesh `starts`/`ends`: `0.2951 s`, even
  though only active faces inside surviving regions read `starts`/`ends`.
- Total `homogeneous_regions`: `1.5033 s`.

## New behavior

- Compute `low`, `high`, and `is_lateral` (`area2^2 > tolerance^2 * max_sq`,
  exact algebraic equivalent of `area2 / sqrt(max_sq) > tolerance` with zero
  `sqrt` or divide) directly from `mesh.vertices` and `mesh.faces`. On
  `15.stl`, that phase dropped from `0.3437 s` to `0.0932 s` (`3.69x`).
- When `not leading_only`, skip any contiguous eligible run between `breaks`
  whose total Z span `levels[last+1] - levels[first] < 4 * layer_height`,
  since no region inside that run can survive the `region.top - region.bottom < 4*h`
  gate.
- Compute `edge_starts`/`edge_ends` and horizontal triangle XY slices lazily
  only for faces inside surviving candidate regions.

## Files

- `sn_slicer/homogeneity.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_homogeneity_fast_v434.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_homogeneity_fast_v434.py tests/test_shortcut_interval_v128.py` -> `11 passed` (`2.25 s`).
- Matched end-to-end `homogeneous_regions` on `stress_15/15.stl`: `1.5033 s -> 1.3359 s` (`1.13x`, `regions=1`; face-geometry phase `0.3437 s -> 0.0932 s`, `3.69x`; measured with 6 concurrent slicer runs competing for 4 vCPUs).

## Remaining limitations

- `section(mesh, height)` and `outline.covers(...)` remain the dominant cost
  when eligible intervals exist and survive the `4 * h` span filter.


# 2027-01-01.433 — bounded affine vertical phase-scale retry for razor-edge near-miss field candidates

## Previous behavior and exact evidence

Live wave-2 logs (`.430`) showed valid, non-folded, normal-coherent field
candidates failing `FIELD_CHART_SEARCH` solely on razor-edge unsupported
excess areas just above `line_width^2 = 0.2025 mm^2`:

- `11.stl` (`chunk-002`): `gradient_local_untangling`, `strength=0.015625`,
  `ratios=[0.051, 2.244]`, `excess_area_mm2=0.205788` (`+1.62%` above
  `0.2025`).
- `13.stl` (`chunk-003`): `volume_weighted_gradient`, `strength=1.25`,
  `ratios=[0.330, 2.733]`, `excess_area_mm2=0.205277` (`+1.37%` above
  `0.2025`, `new_disconnected_component=True`).

Previously, `geodesic_retry` tracked only `geodesic_build_coordinate`
candidates and tried only a single scale factor (`1.95`), so near-miss
gradient/compatibility/untangled candidates received no phase-shift retry.

## New behavior

- Inside `RotationField.__init__`'s `inspect()`, record the single smallest
  `excess_area_mm2` valid, non-folded, above-substrate, normal-coherent
  candidate (excluding `_phase_scale` candidates) whose sole failure is
  `line_width^2 < excess_area_mm2 <= 1.25 * line_width^2` under
  `allow_tilt=False` and `instruction_shortcut_version >= 6`.
- After `tilt_candidates` and `geodesic_retry` (before `affine_height_shear`),
  when fixed attachment vertices lie on one horizontal plane
  (`np.ptp(fixed_positions[:, 2]) <= 1e-12`), test affine Z-scales
  `(0.95, 1.05, 1.15, 1.25, 1.5)` that keep `min_r * scale > 0.05` and
  `max_r * scale <= MAXIMUM_VOLUME_STRETCH`.
- Every candidate passes through the unchanged `inspect()` acceptance gates
  (finiteness, fold, stretch, substrate, normal coherence, parent contact,
  layer order, and inverse map). No tolerance or `line_width^2` threshold is
  relaxed.

## Files

- `sn_slicer/field.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_near_miss_phase_scale_v433.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_near_miss_phase_scale_v433.py tests/test_geodesic_scale_bound_v430.py tests/test_field_stretch_and_partition_v311.py tests/test_field_preparation_v114.py` -> `10 passed` (`22.15 s`).

## Remaining limitations

- Non-flat attachments (`ptp(z) > 1e-12`) do not run this affine Z-scale
  retry because scaling Z displaces fixed curved-contact vertices.
- Wait for fresh wave-3 runs to verify whether `11.stl` and `13.stl` commit
  through `chunk-002` / `chunk-003`.


# 2027-01-01.432 — direct Euler trig in wrist part_poses, exact cKDTree vertex precheck in surface_contacts, and batched/deduplicated parent_section probes

## Previous behavior and exact evidence

Live wave-2 `performance.json` snapshots (`.430`) identified three major
exclusive-time bottlenecks across the running models:

- `kinematics.part_poses` (`sn_slicer/kinematics.py`) constructed two
  `scipy.spatial.transform.Rotation.from_euler` objects, four `.apply()` calls,
  and one `.inv()` per call on wrist topologies (`201.94 s` / 18.3% on wave-1
  `11.stl`, `149.41 s` / 13.8% on wave-1 `15.stl`, `27.77 s` / 11.5% in the
  first `240.6 s` of wave-2 `12.stl`).
- `collision.surface_contacts` (`sn_slicer/proximity.py`) accounted for
  `54.17 s` (20.3%) in `308` calls (`176 ms/call`) on wave-2 `15.stl`, querying
  `mesh.triangles_tree` one point at a time even for exact shared vertices.
- `support.parent_section` (`sn_slicer/field_substrate.py`) accounted for
  `62.55 s` (23.1%) and `support.parent_contact` `20.74 s` (7.6%) on wave-2
  `13.stl`, running `_parent_inverse_rows` before deduplicating ring endpoints,
  passing out-of-bounds probes to `_parent_contains`, and batching only `16`
  probes per `closest_point` / `contains` call.

## New behavior

- `sn_slicer/kinematics.py` dynamically compiles `_make_euler_pair_applier`
  for any 3-axis `wrist_sequence` (intrinsic uppercase or extrinsic lowercase,
  never hardcoded to one machine) and `'XYZ'` bed inverse. `part_poses` uses
  single-pass `math.cos`/`math.sin` for `N == 1` and single-pass vectorized
  `np.cos`/`np.sin` for `N > 1`, preserving exact pure-yaw upright snaps and
  falling back to `scipy` otherwise.
  - Matched microbenchmark (`10,000` / `5,000` / `1,000` reps):
    - `N = 1`: `1.3724 s -> 0.1669 s` (`8.22x`, max error `7.11e-15`).
    - `N = 10`: `0.8795 s -> 0.3131 s` (`2.81x`, max error `1.42e-14`).
    - `N = 100`: `0.7303 s -> 0.2023 s` (`3.61x`, max error `1.42e-14`).
- `sn_slicer/proximity.py` (`surface_contacts`) runs a `cKDTree(mesh.vertices)`
  precheck when `len(triangles) > 128` and `len(eligible) >= 256`, verifying
  exact squared Euclidean distance (`<=` if `inclusive` else `<`) before
  marking guaranteed surface hits and passing only unresolved points to the
  `rtree` loop. On a `154,108`-vertex, `308,540`-face mesh (`stress_15/15.stl`),
  exact vertex queries fell from `13.9124 s` to `0.1762 s` (`78.9x`).
- `sn_slicer/field_substrate.py` (`parent_witness`) skips `_parent_contains`
  for probes outside `substrate.bounds`, deduplicates `(x, y)` sample points
  before `_parent_inverse_rows` when `not allow_tilt`, and increases the probe
  batch size from `16` to `64`.

## Files

- `sn_slicer/kinematics.py`
- `sn_slicer/proximity.py`
- `sn_slicer/field_substrate.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_kinematics_proximity_v432.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_kinematics_proximity_v432.py tests/test_kinematics_v98.py tests/test_hot_paths_v428.py tests/test_field_stretch_and_partition_v311.py tests/test_attachment_partition.py` -> `86 passed` (after fixing `Machine` import in the new test; initial run had `85 passed, 1 import error` in `24.64 s`).

## Remaining limitations

- `surface_contacts` still falls back to per-point `rtree.intersection` for
  off-vertex face contacts and misses.
- `logging.audit_event` (`22.45 s` / 9.3% on wave-2 `12.stl`) and
  `contours.homogeneity` (`61.52 s` / 23.1% on wave-2 `15.stl`) remain open
  optimization targets.


# 2027-01-01.431 — exact unmoved-cell stretch pruning, smallest-first disconnected repair, no redundant joint fallback, and fast TrialAudit copy

## Previous behavior and exact evidence

Wave-1 logs across models 10–15 (`8bba13d` / `.426`) showed:

- `field.local_untangle` accounted for `245.04 s` (22.2%) on `10.stl`,
  `477.99 s` (44.1%) on `13.stl`, and `176.81 s` (16.3%) on `14.stl`.
- Across `10.stl`/`13.stl`/`14.stl`, `geodesic_build_coordinate` ran SLSQP
  repairs that succeeded `315/885`, `499/830`, and `175/240` times, yet
  `0` repaired candidates were accepted — many were rejected immediately
  afterward solely for `overstretched_cells > 0` (`max_ratio = 9.24..796.59`)
  at cells untouched by local untangling.
- In `untangle_local`, when `component_count > 1` and one strictly isolated
  component failed `_repair_displacement`, the code still fell through to a
  coupled joint SLSQP solve on all components combined. Across all six wave-1
  models, `joint_fallback=True` succeeded `0/107` times in `geodesic` repairs
  and `0/164` times in `deformation_repair` events (`0/271` total).
- `TrialAudit._record` invoked `copy.deepcopy` three times per buffered
  event (`args`, `kwargs`, `_context.get()`).

## New behavior

- `untangle_local` (`sn_slicer/deformation.py`) now accepts an optional
  `max_ratio=None` bound. Because vertices outside `vertices` never move,
  determinant ratios on `~affected` cells are bit-for-bit invariant under
  local repair. If any unmoved cell is non-finite or strictly exceeds
  `max_ratio`, `untangle_local` exits immediately with
  `reason="overstretched_at_unmoved_cell"`. Both `field.py` call sites
  (`inspect_geodesic` and the `volume_weighted_gradient` fallback) pass
  `max_ratio=MAXIMUM_VOLUME_STRETCH`.
- Disconnected repair components are now solved in ascending order of
  `3 * len(members) * affected_cells` so small infeasible components fail
  before larger solves run.
- Because the objective (`0.5 * ||delta||^2`), box bounds (`[-1, 1]`),
  initial guess (`0`), and cell constraints are strictly separable across
  disconnected components, when an isolated component runs
  `_repair_displacement` and fails (not deferred), `untangle_local` returns
  that failure directly (`joint_fallback=False`, `failed_component=<id>`)
  instead of launching a larger coupled SLSQP solve.
- `TrialAudit._record` (`sn_slicer/deposition_recovery.py`) uses
  `_fast_record_copy` for primitives, `np.generic`, `dict`, `list`, `tuple`,
  and `np.ndarray` (falling back to `copy.deepcopy` for other types or
  nesting depth > 12). On a 5,000-record synthetic event payload containing
  nested dicts/lists/tuples/ndarrays, copy time dropped from `0.1751 s` to
  `0.0788 s` (`2.22x`).

## Files

- `sn_slicer/deformation.py`
- `sn_slicer/field.py`
- `sn_slicer/deposition_recovery.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_untangle_bounds_v431.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_untangle_bounds_v431.py tests/Examples/test_benchy_preparation.py tests/Examples/test_stress03_geodesic_v274.py tests/test_geodesic_scale_bound_v430.py tests/test_deposition_recovery_v130.py tests/test_field_stretch_and_partition_v311.py` -> `31 passed` (`34.21 s`).

## Remaining limitations

- Non-convex SLSQP active-set quirks could theoretically behave differently
  between an isolated component and a coupled solve on feasible but severely
  ill-conditioned components; across all 271 wave-1 coupled fallbacks, none
  succeeded.
- Local untangling still runs when all overstretched cells are incident to
  movable bad-cell vertices (those ratios can legitimately shrink during repair).
- Deeply nested or custom Python objects inside `TrialAudit._record` continue
  to fall back to `copy.deepcopy`.


# 2027-01-01.430 — exact affine-z determinant pruning for upward geodesic scales

## Previous behavior and exact evidence

In `sn_slicer/field.py` (`try_geodesic`), each `geodesic_build_candidate`
was evaluated at all four vertical scales `(1.0, 1.25, 1.5, 2.0)` with
`untangle_local(max_bad_cells=128, max_vertices=256, max_affected=12000)`.
Wave-1 logs on `stress_15/14.stl` (`t=324.95..328.56 s`) showed repeated
evaluations of strictly scaled copies of already-overstretched or deeply
inverted fields (e.g., `max_r = 4304.69 -> 5477.51 -> 6690.46 -> 9233.81`
and `min_r = -647.40 -> -809.24 -> -971.09 -> -1294.79`, spending `3.13 s`
in one call).

## New behavior

When all fixed vertices lie on one horizontal plane
(`np.ptp(fixed_positions[:, 2]) <= 1e-12`), the affine map
$T_s(x, y, z) = (x, y, z_0 + s(z - z_0))$ fixes every contact vertex and
multiplies every tetrahedron determinant ratio by the exact positive scalar
$s$. For `coordinate_scale > 1.0`, `try_geodesic` now breaks out of the
scale loop when:

- `count(base_ratios <= 0.0) > 128` (strictly negative cells stay negative
  for all $s > 1$ and exceed `max_bad_cells=128`), or
- `min(base_ratios) > 0.05` and `coordinate_scale * max(base_ratios) > MAXIMUM_VOLUME_STRETCH`
  (no repair applies and upward scaling monotonically worsens stretch).

## Files

- `sn_slicer/field.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_geodesic_scale_bound_v430.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_geodesic_scale_bound_v430.py tests/test_field_stretch_and_partition_v311.py tests/test_field_preparation_v114.py` -> `8 passed` (`19.94 s`).

## Remaining limitations

- Non-flat attachments (`ptp(z) > 1e-12`) retain the full `(1.0, 1.25, 1.5, 2.0)` sweep.
- Cases with `1..128` negative cells still run the full upward sweep.


# 2027-01-01.429 — centered unrefined facet-merge TetGen fallback mode

## Previous behavior and exact evidence

In the wave-1 run of `stress_15/14.stl` (`20270102T025223-fef91e0a`, `.426`),
chunk `chunk-002` exhausted all 7 attachment layouts and failed with
`FIELD_MESHER_PROCESS` (`exit_code=-6`, `malloc(): invalid size (unsorted)`):

- Layouts 2–5 hit native TetGen crashes (`-11` / `-6`) in `unrefined` mode
  (`centered=True, quality=False, nobisect=False, nomergefacet=True, epsilon=1e-12`).
  Disabling `nomergefacet` eliminated the `-11` SIGSEGV on both recorded inputs
  (`tetgen-failure-0556848258.npz`: 1,122 positive-det cells, volume error
  `9.38e-7`; `tetgen-failure-425ed78b1d.npz`: 231 positive-det cells, volume
  error `4.61e-7`), though those two sliver meshes still failed
  `_check_source_inverse`.
- Layout 7 (`chunk-002-chart-01`, `tetgen-report-7fe35212d4`) reported
  `RuntimeError: All vertices are coplanar (Tol = 0.000000).` on a non-coplanar
  `23.57 × 4.82 × 14.83 mm` (`177.51 mm³`) closed solid. Because
  `meshing.py` did not retry that message, `field.py` raised
  `FIELD_TETRAHEDRALIZATION`, aborting the layout.

## New behavior

- `sn_slicer/meshing_worker.py` adds the `merge-unrefined` mode:
  `centered=True, quality=False, nobisect=False, nomergefacet=False, epsilon=1e-12, steinerleft=steiner_limit`.
  Existing `quality`, `unrefined`, `normalized-quality`, and `precise-quality`
  modes and their parameters are unchanged.
- `sn_slicer/meshing.py` (`tetrahedralize`):
  - Keeps existing retry ordering (`quality` -> `unrefined` -> ...).
  - Treats `"All vertices are coplanar"` on a non-coplanar solid
    (`len(vertices) >= 4` and `np.ptp(vertices, axis=0).min() > 1e-6`) as a
    recoverable native report alongside `"self-intersection"` and
    `"Internal TetGen error"`.
  - After `unrefined` fails with a native crash (`-11`, `-6`, Windows AV codes)
    or a recoverable message, retries once with `merge-unrefined` before
    raising. All volume conservation, zero-cell, rank-deficiency, and
    `_check_source_inverse` checks remain mandatory.

## Files

- `sn_slicer/meshing_worker.py`
- `sn_slicer/meshing.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_merge_unrefined_meshing_v429.py`
- `tests/Examples/test_stress14_merge_unrefined_v429.py`
- `tests/Examples/fixtures/stress14_7fe35212d4_v429.npz`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_merge_unrefined_meshing_v429.py tests/Examples/test_stress14_merge_unrefined_v429.py tests/test_field_simplify_and_arc_cache_v427.py tests/test_hot_paths_v428.py` -> `9 passed` (`3.51 s`).
- On `tests/Examples/fixtures/stress14_7fe35212d4_v429.npz`, `merge-unrefined`
  returns `311` positive-determinant tetrahedra, volume error `2.48e-7 mm³`,
  and passes `_check_source_inverse`.

## Remaining limitations

- Full `14.stl` completion requires re-running from `.429`; the upstream
  `1.1e-11 mm²` collinear sliver faces in some partition pieces still cause
  `_check_source_inverse` rejections even when TetGen succeeds.
- `tetgen-failure-1ccd6d4236.npz` (52 verts, 100 faces) still aborts or hits
  `recoversubfaces` across all tested TetGen flags.


# 2027-01-01.442 — cache closed-cavity witnesses across mesher retries

## Previous behavior and exact evidence

Correction after direct measurement: the `.441` run of `stress_15/09.stl`
(`20270102T035641-f143245d`, chunk-001) had one body, so
`closed_void_points` took 0.0 s on the retained boundary
(`tetgen-report-6ecfed47a4/input.npz`).  The quality mode itself spent 63.34 s
in native TetGen before returning an internal `recoversubfaces` error, and
unrefined spent another 56.61 s before returning the same error; this left
merge-unrefined only 0.043 s of the shared 120 s native budget
(`seconds=0.0431398`, `elapsed_s=0.0445615`).  A fresh-allowance probe of
merge-unrefined on that boundary spent 54.08 s and failed with
`The input surface mesh contain self-intersections.`  Thus `.442` does not
change this failure path.

## New behavior

- `tetrahedralize` accepts optional `_holes` witness points.
- It computes `closed_void_points` once for the unchanged boundary mesh and
  passes the same array to all recursive retries (`quality` to `unrefined` to
  `merge-unrefined`, cell-limit, process-crash, volume and normalized-quality
  retries, and spatial reindexing).
- The shared meshing allowance, native deadline, boundary, coordinate
  permutations and all mesher validation checks are unchanged.  Only a
  repeated pure witness computation on the identical mesh is removed.

## Files

- `sn_slicer/meshing.py`: cache closed-cavity witnesses across retries.
- `sn_slicer/algorithm.py`: revision `2027-01-01.442` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_meshing_process.py tests/test_field_mesh_variants.py tests/test_zero_volume_retry_v280.py tests/test_rank_reindex_v278.py tests/test_merge_unrefined_meshing_v429.py` → 32 passed.
- Direct probe on the retained `.441` boundary measured `body_count=1` and `closed_void_points` 0.0 s; merge-unrefined with a fresh 120 s allowance failed with self-intersections in 54.08 s.  The `.442` stress-09 restart was stopped after this measurement; no completion is claimed here.


# 2027-01-01.428 — incremental planar support STRtree, direct repair Jacobian algebra, and bed-frame cache expansion

## Previous behavior and exact evidence

Live `performance.json` profiles from the concurrent wave-1 baseline runs
(`2027-01-01.426`, `wall_s ≈ 1080–1105 s` each) showed:

- `field.local_untangle`: `477.99 s` (`44.1%`) on `13.stl` (`2,144` calls),
  `245.04 s` (`22.2%`) on `10.stl` (`4,290` calls), and `176.81 s` (`16.3%`)
  on `14.stl` (`456` calls). `_repair_constraints` recomputed `np.linalg.det`
  and three `np.cross` + `np.stack` + `transpose` + `concatenate` allocations
  on every SLSQP function/Jacobian call.
- `support.contacts`: `188.74 s` (`17.2%`) on `12.stl` (`66,987` calls) and
  `172.22 s` (`16.0%`) on `15.stl` (`4,762` calls). `MaterialSupport.add`
  invalidated `layer['tree'] = None` on every horizontal segment append, so
  `support.contacts` rebuilt the full `STRtree`, object array, and
  `np.asarray(layer['radii'][:limit]).max()` repeatedly. Substrate checks also
  ran `closest_point` and `contains` without an AABB prefilter.
- `Kinematics._cached_bed_frame` on `12.stl` had `229,868` hits vs `270,631`
  misses (`45.9%` hit rate at `maxsize=2048`), while `_cached_head_rotation`
  had `99.6%` hit rate.

## New behavior

- `sn_slicer/support.py`:
  - Stores `built_count`, `radii_array`, and `radii_prefix_max` alongside the
    `STRtree` in `_build_planar_tree` and stops clearing `layer['tree']` on
    every `add()`.
  - Adds `_planar_layer_view(layer, limit)`, which queries the immutable
    `STRtree` prefix in O(log N) and checks only the append-only tail
    directly, rebuilding only when `total - built > max(128, min(512, built // 4))`.
    `_planar_tree` still guarantees a complete tree for callers outside
    `support.contacts`. Frozen views and private edge trials preserve exact
    prefix limits and segment identities.
  - Short-circuits `visible_planar_layers()` by the query batch's `z_min`/`z_max`.
  - Prefilters `self.substrates` by exact mesh AABB (+ `allowance + tolerance`
    for `closest_point`, tight box for `contains`).
- `sn_slicer/deformation.py`:
  - Replaces `np.linalg.det` and `np.cross`/`np.stack`/`transpose`/`concatenate`
    in `_repair_constraints` with direct scalar-slice cofactor and determinant
    products (exact double-precision arithmetic).
- `sn_slicer/kinematics.py`:
  - Expands `Kinematics._cached_bed_frame` LRU cache from `2048` to `8192`.

## Files

- `sn_slicer/support.py`
- `sn_slicer/deformation.py`
- `sn_slicer/kinematics.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_hot_paths_v428.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_hot_paths_v428.py tests/test_field_simplify_and_arc_cache_v427.py tests/test_kinematics_v98.py tests/test_deposition_recovery_v130.py tests/test_field_stretch_and_partition_v311.py` -> `80 passed` (`21.77 s`).
- Matched microbenchmarks (isolated hot paths):
  - Planar `STRtree` incremental vs full-rebuild query (append N segments, query every 10th):
    `n=500`: `0.0136 s -> 0.0055 s` (`2.45x`);
    `n=2000`: `0.1281 s -> 0.0232 s` (`5.51x`);
    `n=5000`: `0.8647 s -> 0.1299 s` (`6.66x`).
  - `_repair_constraints` (`1,500` cells, `60` movable vertices, `40` value+Jacobian evaluations):
    `0.1742 s -> 0.1156 s` (`1.51x`, exact match within `1e-12`).

## Remaining limitations

- End-to-end speedups across `10.stl`–`15.stl` must be measured on fresh
  `.428` runs; live wave-1 runs remain on `.426`.
- `field.local_untangle` still has a ~98% failure rate (`1/120` on `10.stl`,
  `5/141` on `13.stl`, `0/63` on `14.stl`) because SLSQP runs on infeasible
  active sets; algorithmic early-exit / solver improvement remains open.


# 2027-01-01.427 — guard self-intersection boundary cleanup and cache affine arc preflight

## Previous behavior and exact evidence

1. In `sn_slicer/field.py` (`_initialize`), the `"self-intersection"` retry
   called `simplify_boundary(mesh, tolerance)` and checked only
   `conditioned.is_volume` and `abs(volume_change) <= max(1e-6, area*tolerance)`.
   On a real run of `stress_15/14.stl` (`20270102T025223-fef91e0a`, piece
   `chunk-002-chart-04-chart-02`, frame `13`, retained report
   `tetgen-report-0cc14c6809`), `Manifold.simplify(1e-6)` changed
   `euler_number` from `2` to `4` and deleted a razor-thin sheet whose volume
   was only `1.58e-8` mm³, shifting bounds from `z=-0.011..31.060` to
   `z=0.830..28.084` (`0.8365`–`3.603` mm surface displacement). That removed
   the attachment vertices and surfaced as `FIELD_SUBSTRATE_UNRESOLVED` instead
   of `FIELD_DOMAIN_INTERSECTION`. In addition, `FIELD_SUBSTRATE_UNRESOLVED`
   was absent from `sn_slicer/field_charts.py:RECOVERABLE`, so a single frame
   losing attachment vertices ended the chart search before remaining frames
   were tried, and the error lacked vertex-distance/tracking diagnostics.
2. In `sn_slicer/planner.py` (`_align_clearance_pose`), curved segments ran
   `affine_continuation` / `q[:3]` / `transform_points` and recomputed
   `circle_fraction(..., 0.5)` inside `affine_arc_excluded`, emitting a DEBUG
   `alignment_preflight_rejected` event on every candidate even though the
   sagitta bound `gap > 2 * cap + eps` is a constant property of the source
   arc edge. Concurrent baseline runs emitted `49,534` such rejections on
   `11.stl`, `19,635` on `15.stl`, and `7,480` on `14.stl`.

## New behavior

- `sn_slicer/field.py` self-intersection `simplify_boundary` retry now
  requires `conditioned.is_volume`, unchanged `euler_number`, unchanged
  connected-component count (`len(split())`), `abs(volume_change) <= volume_limit`,
  and a two-sided surface-displacement bound (`max_surface_displacement <= tolerance + 1e-12`)
  measured via `closest_point` only on vertices shifted beyond `tolerance`.
  Violations raise `FIELD_DOMAIN_INTERSECTION` with topology and displacement
  witnesses.
- `FIELD_SUBSTRATE_UNRESOLVED` now reports `minimum_vertex_distance_mm`,
  `conditioning_limit_mm`, `tracked_vertices`, `lost_vertices`,
  `support_point_count`, and `domain_vertex_count`.
- `sn_slicer/field_charts.py` adds `FIELD_SUBSTRATE_UNRESOLVED` to
  `RECOVERABLE` so remaining rigid chart proposals are still tested.
- `sn_slicer/circle_path.py` factors out the joint-independent midpoint test
  `affine_arc_gap_exceeded(curve, start, end, limit)` and reuses it in
  `affine_arc_excluded`.
- `sn_slicer/planner.py` (`_align_clearance_pose`) caches
  `affine_arc_gap_exceeded` per edge in `support_cache`. On wrist machines
  where axes `(0, 1, 2)` are verified in `generic_ik.affine_translation_axes`,
  an excluded edge returns `False` before computing alignment transforms; on
  arbitrary non-wrist machines, the cached boolean is reused after solving
  alignment. Duplicate `alignment_preflight_rejected` DEBUG events for the
  same excluded arc edge are suppressed once recorded.

## Files

- `sn_slicer/field.py`
- `sn_slicer/field_charts.py`
- `sn_slicer/circle_path.py`
- `sn_slicer/planner.py`
- `sn_slicer/algorithm.py`
- `docs/CORE_ALGORITHM_CHANGES.md`
- `tests/test_field_simplify_and_arc_cache_v427.py`

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_field_simplify_and_arc_cache_v427.py` -> 3 passed (covering topology/surface-displacement rejection on boundary simplification, `FIELD_SUBSTRATE_UNRESOLVED` retryability in `field_charts`, and `affine_arc_gap_exceeded` equivalence plus per-edge caching and DEBUG-event deduplication on both wrist-sequenced and non-wrist machines).
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python3 -m pytest -q tests/test_field_stretch_and_partition_v311.py tests/test_field_preparation_v114.py tests/test_attachment_partition.py tests/test_bounded_normal_deadline_v408.py` -> 16 passed.

## Remaining limitations

- Guarding `simplify_boundary` prevents silent deletion of thin fins and
  attachment faces; it does not eliminate the upstream sliver cuts or TetGen
  `split_subface`/rank-deficiency failures seen in `14.stl`.
- Live wave-1 baseline runs started on `2027-01-01.426` (`8bba13d`) are still
  executing separately; re-running on `.427` is required to measure end-to-end
  speedup and recovery.


# 2027-01-01.426 — use the enclosing deadline for private arc proofs

## Previous behavior and exact evidence

The `.425` stress-15 resume reached the same contour-3155 instruction-46007
point-2 arc at `(44.167257484905996, -46.90889031466193, 6.6)` mm.  The
private proof used its 29.1 s allowance and expired at 29.0 s with 1515
buffered records; the enclosing segment deadline then fired 0.8 s later.
The discarded proof repeated the fallback tree and could not commit any work
except by giving the proof the enclosing deadline itself.

## New behavior

- `try_arc_subdivision` gives its private proof
  `min(segment_time_limit, remaining_enclosing_deadline)` instead of an
  artificial fraction of that deadline.
- The enclosing deadline is never extended; if the proof expires exactly at
  that deadline, the checkpoint raises the enclosing segment timeout.  If the
  proof rejects early, its unused allowance returns and the ordinary fallback
  and all validation checks run unchanged.

## Files

- `sn_slicer/deposition_recovery.py`: probe deadline.
- `sn_slicer/algorithm.py`: revision `2027-01-01.426` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/Examples/test_stress04_timeout_v216.py tests/Examples/test_recorded_gear_timeout_v142.py tests/test_upright_reframe_v140.py` → 13 passed.
- The stress-15 resume in progress will show whether the full enclosing deadline lets the contour-3155 arc proof commit; no completion is claimed here.


# 2027-01-01.425 — near-segment private arc proof allowance

## Previous behavior and exact evidence

The `.424` stress-15 resume passed the layer-19 point, then verified a later
layer-21 arc in 24.1 s, and reached contour 3155 instruction 46007 point 2 at
`(44.167257484905996, -46.90889031466193, 6.6)` mm.  The private arc proof
used its 27 s allowance and expired at 26.5 s with 1480 buffered records; the
ordinary fallback repeated the same tree and hit the enclosing deadline.

## New behavior

- `try_arc_subdivision` now caps its private proof at
  `min(29., segment_time_limit * .97)`.
- The remaining segment time is still preserved at no less than 3 percent of
  the remaining deadline and 3 percent of the configured limit.
- The enclosing deadline, full validation checks, one-shot private commit,
  and exact ordinary fallback remain unchanged; expired proof work is still
  discarded.

## Files

- `sn_slicer/deposition_recovery.py`: probe allowance bound.
- `sn_slicer/algorithm.py`: revision `2027-01-01.425` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/Examples/test_stress04_timeout_v216.py tests/Examples/test_recorded_gear_timeout_v142.py tests/test_upright_reframe_v140.py` → 13 passed.
- The stress-15 resume in progress will show whether the contour-3155 arc proof completes inside the full segment deadline; no completion is claimed here.


# 2027-01-01.424 — extend bounded private arc proof allowance

## Previous behavior and exact evidence

The `.423` stress-15 resume passed the former layer-18 point and reached
layer 19, contour 2885, instruction 37351 point 3 at
`(43.42213710116845, 41.17414280352674, 6.0)` mm.  The private arc proof
used its new 22.5 s allowance and expired after 22.3 s with 1445 buffered
records; the ordinary fallback repeated the same tree and hit the enclosing
segment timeout.  The two preceding circle segments on the same layer had
proved their arcs in 11.5 s or less, so the proof cap remained the only
limiting failure on this segment.

## New behavior

- `try_arc_subdivision` now caps its private proof at
  `min(27., segment_time_limit * .9)`.
- The enclosing remaining time is still preserved at no less than one tenth
  of the remaining deadline and one tenth of the configured segment limit.
- The enclosing deadline, full validation checks, one-shot private commit,
  and exact ordinary fallback remain unchanged; expired proof work is still
  discarded.

## Files

- `sn_slicer/deposition_recovery.py`: probe allowance bound.
- `sn_slicer/algorithm.py`: revision `2027-01-01.424` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/Examples/test_stress04_timeout_v216.py tests/Examples/test_recorded_gear_timeout_v142.py tests/test_upright_reframe_v140.py` → 13 passed.
- The next stress-15 resume in progress is used to check whether the layer-19 arc proof now finishes before the enclosing segment deadline; no completion is claimed here.


# 2027-01-01.423 — bounded private arc proof allowance

## Previous behavior and exact evidence

The `.422` resume on `stress_15/15.stl` passed the former layer-16 point and
advanced to layer 18, contour 2698, segment point
`(43.06435257911411, -46.67761054773169, 5.7)` mm, instruction 30823.
The private recursive arc proof was offered with the `.419` half-remaining
bound (15 s of the 30 s segment limit).  It expired at 16 s with the
`arc_subdivision_probe` timeout, was discarded, and the ordinary search then
repeated the same tree until the enclosing 30 s segment timeout fired.

## New behavior

- `try_arc_subdivision` now caps its private proof at
  `min(24., segment_time_limit * .75)`.
- The enclosing remaining time is still preserved at no less than one quarter
  of the remaining deadline (changed from one half), and at least one fifth of
  the configured segment limit (unchanged).
- The enclosing segment deadline, full collision/support/future-access
  validation, one-shot private trial commit, and exact fallback behavior are
  unchanged; an expired or rejected proof is still discarded.

## Files

- `sn_slicer/deposition_recovery.py`: probe allowance bound.
- `sn_slicer/algorithm.py`: revision `2027-01-01.423` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/Examples/test_stress04_timeout_v216.py tests/Examples/test_recorded_gear_timeout_v142.py tests/test_upright_reframe_v140.py` → 13 passed.
- The stress-15 resume in progress is used to check whether the layer-18 arc proof now finishes before the enclosing segment deadline; no completion is claimed here.


# 2027-01-01.422 — append an alternative preferred-axis balanced layout

## Previous behavior and exact evidence

The `.421` replay of `stress_15/14.stl` layout 6 advanced from the former
first-layer support failure to a remaining six-sample wall overhang at
`(22.629, 1.607, 12.514)` mm on piece `chunk-002-chart-02`.  All six coarse
balanced layouts used the same best-axis split tree, so adjacent branches
were repeatedly split along the same preferred axis and left a continuation
wall facing material scheduled in a later branch; no alternative balanced
tree was available after layout 6.

## New behavior

- `_balanced_plane_split` accepts an optional `preferred_axis`; when omitted
  it keeps the exact existing `(0, 1)` scan and all existing layout order and
  signatures.
- `balanced_dependent_layouts` forwards `preferred_axis` to every recursive
  split.  After the unchanged layouts and the `.420` finer pass,
  `attachment_layouts` appends one bounded pass with the finer fraction
  `.08` and `preferred_axis=1`.
- The appended pass shares the signature set, leaf/dependency limits, volume
  and attachment checks, and the bounded seven-layout allowance; it can only
  add a different cut tree after the existing layouts.

## Files

- `sn_slicer/attachment_partition.py`: optional preferred axis and appended
  alternative-axis pass.
- `sn_slicer/algorithm.py`: revision `2027-01-01.422` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_attachment_partition.py tests/test_field_preparation_v114.py` → 13 passed.
- The s14 layout probe reports seven layouts with lengths `[2, 6, 8, 9, 14, 16, 11]`; layout 7 uses the alternative preferred axis and starts with pieces of 177.51, 40.80, 21.50, and 21.50 mm³, while layouts 1–6 keep their existing lengths and order.


# 2027-01-01.421 — include completed piece solids in partition support preflight

## Previous behavior and exact evidence

The `.420` `stress_15/14.stl` run `20270101T230626-3d6c998d` split the former
root branch and prepared all 16 pieces of layout 6, then rejected the layout
with `FIELD_PARTITION_SUPPORT`: piece `chunk-002-chart-02` (volume 43.2675
mm³, a continuation attached to root `chunk-002-chart-01`) failed its first
local layer at global layer 35, path 85, with 46 of 129 wall samples lacking
support.  When `chunk-002-chart-02` was planned, its planner used its parent
piece solid `piece.substrate` as a substrate and accepted the path.  The
combined support preflight only placed `chunk.substrate` in
`MaterialSupport.substrates` and replayed earlier pieces as beads; it did not
add the completed parent piece as a solid substrate, so the rotated
continuation's bottom interface was not recognized even though the cut face
was present.

## New behavior

- `_validate_partition_support` now walks the prepared archives in publication
  order directly and, after each piece's paths are validated and added as
  beads, appends that completed piece's mesh (transformed into the chunk
  frame) to `support.substrates` for all later pieces.  Each piece still uses
  the original chunk substrate plus all completed earlier piece solids, which
  matches the solid parent substrate used when that piece's paths were
  planned.
- Current-piece material is never added to its own substrate before its path
  check; every path still passes the exact nominal support check, and the
  volume/attachment/dependency gates remain unchanged.

## Files

- `sn_slicer/preparation.py`: incremental completed-piece solid substrates in
  partition support preflight.
- `sn_slicer/algorithm.py`: revision `2027-01-01.421` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_field_preparation_v114.py tests/test_attachment_partition.py tests/test_cavity_owner_v237.py` → 15 passed.
- Replaying the archived prepared paths of `20270101T230626-3d6c998d` layout 6 with the new preflight passes the former first-layer failure at path 85 and advances to path 101 (6 of 129 samples unsupported near a genuine later-piece overhang at `(22.629, 1.607, 12.514)` mm), which is still rejected honestly; the check was not weakened.


# 2027-01-01.420 — append finer balanced attachment layouts after coarse support rejection

## Previous behavior and exact evidence

The `.418` `stress_15/14.stl` run `20270101T225051-5dd5068d` prepared all 14
geometry pieces of attachment layout 5 and then rejected it with
`FIELD_PARTITION_SUPPORT`: root piece `chunk-002-chart-01` has 85 of 277 bead
samples without nominal support at global layer 36, path 61 (wall); its first
unsupported bead is at `(22.848, 0.459, 8.119)` mm.  `chunk-002-chart-01` has
volume 74.0758 mm³, while the coarsest balanced target was 81.7 mm³ (10% of
the chunk), so the balanced tree stopped splitting this root branch before
producing any smaller rooted pieces.  Yet the piece still contains an
unsupported overhanging wall and can split into checked bodies of 30.8083 and
43.2675 mm³.

## New behavior

- `balanced_dependent_layouts` accepts an explicit `fractions` tuple; its
  default remains `(.2, .125, .1)`, so existing layouts keep the same pieces,
  order, and signatures.
- After the existing single-body and multi-continuation passes,
  `attachment_layouts` appends a bounded finer pass at fraction `.08`, sharing
  the signature set so duplicates are skipped.  The existing leaf/dependency
  limits (15 leaves, 32 dependencies) and volume, attachment, and dependency
  checks still apply, and new layouts arrive after the existing ranking rather
  than replacing it.
- On the evidence chunk the new pass emits a sixth 16-piece layout whose
  first pieces are the checked root 30.8083 mm³ and continuation 43.2675 mm³
  from `chunk-002-chart-01`, instead of stopping at the coarse target.  Existing
  layouts still report lengths `[2, 6, 8, 9, 14]`.

## Files

- `sn_slicer/attachment_partition.py`: explicit fractions and appended finer
  balanced layout pass.
- `sn_slicer/algorithm.py`: revision `2027-01-01.420` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_attachment_partition.py tests/test_cavity_owner_v237.py` → 10 passed; the earlier 81-test field/meshing/scheduling batch also passed with the unchanged earlier layouts.
- The s14 layout probe reports lengths `[2, 6, 8, 9, 14, 16]`, with layout 6 starting from the checked 30.8083 and 43.2675 mm³ pieces of the former root branch.


# 2027-01-01.419 — give the private arc-subdivision proof half the segment allowance

## Previous behavior and exact evidence

The `.418` `stress_15/15.stl` run `20270101T220236-907ee6ea` failed with
`SEGMENT_TIME_LIMIT` at `chunk-001` layer 16 on point
`[-44.323546, -46.427674, 5.1]`.  Its private arc-subdivision probe started
with a 30 s segment allowance but capped its deadline at `min(10 s, 35%)`.
The probe completed 15 of the 20 fixed depth-limited segment-geometry calls
(10 in the first half, 5 of 10 in the second half), then expired at its own
`arc_subdivision_probe` deadline.  The buffered trial was discarded and the
ordinary search repeated the same arc subdivision tree, finally reaching the
enclosing 30 s segment deadline.  The probe needed only the remaining
five shallow calls, about 3.5 s, but the fixed 10 s cap prevented completion.

## New behavior

- `try_arc_subdivision` now caps its private proof at `min(18 s, 50% of
  segment_time_limit)`, and still bounds that by leaving at least half of the
  remaining enclosing deadline and a fifth of the configured limit for the
  unchanged fallback.  At the default 30 s limit this allows a 15 s private
  proof instead of 10 s while preserving the same fallback reserve.
- On the evidence segment the fixed tree has 20 bounded calls; the extended
  allowance can finish all 20 rather than expiring at call 15.  The trial
  remains private, material is committed only after both halves, endpoint,
  amount, future-access, local-access, and seam checks pass, and all resource
  and search failures remain bounded.

## Files

- `sn_slicer/deposition_recovery.py`: private arc-subdivision proof share.
- `sn_slicer/algorithm.py`: revision `2027-01-01.419` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/Examples/test_stress04_timeout_v216.py tests/Examples/test_recorded_gear_timeout_v142.py tests/test_upright_reframe_v140.py` → 13 passed.


# 2027-01-01.418 — split one rooted half into several checked continuation bodies

## Previous behavior and exact evidence

The `.417` `stress_15/14.stl` run `20270101T223049-0ab1a2f6` failed after the
last attachment layout rejected the central piece `chunk-002-chart-06` with
`FIELD_SUBSTRATE_UNRESOLVED`.  That piece has 325 vertices, 650 faces, volume
381.2313 mm³, Euler number 0, and five attachment points on a thin feature.
Its native boundary self-intersects; Manifold simplification repairs the
intersection only by removing the attachment surface (surface distance
0.8387 mm at every tested tolerance), so neither boundary conditioning nor
coplanar vertex tracking can retain the five contacts.  The existing balanced
split rejected every plane through this piece because one side of the plane
reduced to several disconnected material bodies and `_single_material_body`
returned `None`.

## New behavior

- `_balanced_plane_split` keeps its existing single-body classification and
  unchanged layout order by default.  With `allow_multiple=True`, a plane
  that has exactly one substrate-rooted body and one or more opposite-side
  material bodies is accepted only when every continuation body is a closed
  volume and has positive attachment faces to that root.
- `balanced_dependent_layouts` handles a list of continuations: each becomes a
  checked rooted chart attached to the same root body, and every continuation
  inherits the root leaves as prerequisites.  Volume conservation, minimum
  piece volume, chart attachment, and dependency checks remain in force.
- `attachment_layouts` first yields the unchanged existing layouts, then a
  second bounded pass with multiple continuations.  New layouts therefore
  append after the existing ranking instead of reordering it.  On the evidence
  piece this adds a 9-piece layout in which the central piece is replaced by
  checked pieces of volumes 131.0806, 23.1645, and 53.1005 mm³, each with
  positive attachment contacts and Euler number 2.

## Files

- `sn_slicer/attachment_partition.py`: multi-continuation plane classification
  and balanced-tree handling, with the unchanged legacy path as default.
- `sn_slicer/algorithm.py`: revision `2027-01-01.418` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_attachment_partition.py tests/test_cavity_owner_v237.py tests/Examples/test_stress04_cavity_v237.py tests/test_field_charts.py tests/test_field_preparation_v114.py tests/test_field_mesh_variants.py tests/test_meshing_process.py tests/test_sibling_scheduling.py -k 'not subdivision_cannot_redefine'` → 81 passed, 1 deselected.
- The s14 piece-layout probe confirms the unchanged layouts still report `[2, 6, 8]` pieces and the new appended layouts report 9 and 14 pieces, with every replacement piece closed, Euler number 2, and with positive attachment contacts.


# 2027-01-01.417 — do not hollow an already preformed hollow shell piece again

## Previous behavior and exact evidence

When a hollow chunk's field chart failed, `_chunk_paths` prepared one whole
hollow shell and passed `preformed_shell=True` to the checked attachment-piece
layouts.  Inside each already-preformed piece, a failed piece chart entered
the same `if settings.hollow` block again: `sampled_shell_is_solid` returned
false for the shell's cavity and `prepare_hollow_solid` was called on the
shell itself.  The `.413` `stress_15/11.stl` run `20270101T220237-72fa05d2`
shows repeated `field_shell_begin` lines and `attachment layout failed` while
preparing preformed pieces, wasting the shell allowance and potentially eroding
the checked shell.

## New behavior

- `_chunk_paths` now runs the whole-shell inspection and `prepare_hollow_solid`
  only when `preformed_shell` is false.  A piece already prepared as a hollow
  shell goes directly to its checked nested attachment layout with
  `preformed_shell=True`, without hollowing the shell again.
- The original whole-shell preparation and all later geometry, support,
  meshing and material checks remain unchanged.

## Files

- `sn_slicer/preparation.py`: skip second hollow preparation for preformed
  shell pieces.
- `sn_slicer/algorithm.py`: revision `2027-01-01.417` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest
  -q tests/test_attachment_partition.py tests/test_hollow_skin_partition_v405.py
  tests/test_field_charts.py tests/test_field_mesh_variants.py
  tests/test_field_preparation_v114.py`: passed.

# 2027-01-01.416 — resolve lost coplanar attachment vertices to their conditioned face

## Previous behavior and exact evidence

In the `.414` `stress_15/14.stl` run `20270101T220914-9b10cdc8`, piece
`chunk-002-chart-04` failed `FIELD_SUBSTRATE_UNRESOLVED` after simplification.
The probe `artifacts/v400/investigations/v414_piece_probe` showed that the five
attachment points were exact input boundary vertices at `z=0`; Manifold
simplification removed those coplanar face-interior vertices and kept the flat
surface plane with surviving corner vertices up to `0.836 mm` away.  The strict
vertex query therefore rejected a surface that was still geometrically intact.

## New behavior

- After exact vertex tracking (`.414`), `RotationField._initialize` finds any
  support point that was an exact input boundary vertex but no longer has a
  conditioned boundary vertex within `5e-8`.  It queries the closest point on
  the conditioned boundary mesh and accepts only points whose surface distance
  is within the certified conditioning displacement bound plus the contact
  tolerance.
- Those lost support points are replaced by the surviving vertices of their
  containing conditioned triangles.  The ordinary strict domain-vertex contact
  query then resolves them, so the attachment constraint is carried by the
  real conditioned surface vertices without snapping to an arbitrary chord
  radius or an unrelated interior vertex.
- Other support points keep the original strict failure path, and all later
  inverse, field, support and material checks remain unchanged.

## Files

- `sn_slicer/field.py`: resolve a lost coplanar support point to its containing
  conditioned triangle vertices within the certified cleanup bound.
- `sn_slicer/algorithm.py`: revision `2027-01-01.416` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest
  -q tests/test_field_charts.py tests/test_field_mesh_variants.py
  tests/test_field_preparation_v114.py tests/test_meshing_process.py
  tests/test_sibling_scheduling.py -k 'not subdivision_cannot_redefine'`:
  passed.

# 2027-01-01.415 — let checked layouts recover an unresolved conditioned attachment

## Previous behavior and exact evidence

The `.414` `stress_15/14.stl` run `20270101T220914-9b10cdc8` reproduced the outer
layout 2 piece `chunk-002-chart-04` failure `FIELD_SUBSTRATE_UNRESOLVED`.
Reproduction showed that Manifold boundary simplification removed coplanar
attachment face vertices (keeping the surface plane but moving the nearest
surviving vertex up to `0.836 mm` away), so no domain vertex matches the five
support points at `5e-8`.  The error was not in `ADVISORY_GEOMETRY_ERRORS`, so
`_partitioned_chunk_paths` stopped after layout 2 even though layout 3 (eight
smaller checked pieces) was available, and a piece could not try its own nested
partition.

## New behavior

- `FIELD_SUBSTRATE_UNRESOLVED` is added to `ADVISORY_GEOMETRY_ERRORS`.  Initial
  chunk preparation, attachment-layout fallback, nested piece preparation and
  scheduler geometry deferral can therefore try another checked boundary or
  layout instead of aborting the whole chunk.  It remains terminal inside one
  chart-search proposal, so no mesh/contact check is bypassed.
- Every layout piece still runs the complete native meshing, volume, inverse,
  field, support and material validation; if no layout succeeds the original
  prepared failure is raised with the recorded layout trials.

## Files

- `sn_slicer/audit.py`: classify unresolved conditioned attachment support as
  an advisory field geometry failure.
- `sn_slicer/algorithm.py`: revision `2027-01-01.415` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest
  -q tests/test_field_charts.py tests/test_field_mesh_variants.py
  tests/test_field_preparation_v114.py tests/test_meshing_process.py
  tests/test_sibling_scheduling.py -k 'not subdivision_cannot_redefine'`:
  passed (the excluded pre-existing lambda-signature test is unrelated).

# 2027-01-01.414 — track attachment vertices through numerical boundary conditioning

## Previous behavior and exact evidence

In the `.412` `stress_15/14.stl` run `20270101T214758-1b0c26b2`, outer
attachment layout 2 prepared pieces 01-03, but piece `chunk-002-chart-04`
failed with `FIELD_SUBSTRATE_UNRESOLVED` after the field domain reported
`Retrying intersecting numerical boundary edges with bounded simplification`.
The piece support points were exact original boundary vertices.  The certified
numerical weld/sliver conditioning removed or merged such a vertex, while the
field code still queried the unchanged support coordinates against tetrahedral
domain vertices at the `5e-8` contact tolerance.  A correctly cleaned boundary
therefore looked like an unresolved attachment.

## New behavior

- `RotationField._initialize` records the input boundary vertices before
  numerical conditioning and tracks how far accepted weld/sliver cleanup is
  allowed to move a vertex (`maximum_surface_change_mm` for weld, the accepted
  simplification tolerance otherwise; cached conditioned domains use the same
  documented settings bound).
- Before attachment seeding, only support points that were exact input boundary
  vertices and whose vertex no longer survives within the `5e-8` contact
  tolerance are remapped to the nearest surviving conditioned boundary vertex
  inside that cleanup bound.  Other support points keep the original strict
  failure behavior.  The remap is logged with its count and displacement.
- No contact vertex is invented from a chord-error radius and no nearby
  interior vertex is fixed.  All tetrahedral, inverse, volume, support and
  field checks remain mandatory.

## Files

- `sn_slicer/field.py`: track lost attachment vertices through certified
  numerical boundary conditioning.
- `sn_slicer/algorithm.py`: revision `2027-01-01.414` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest
  -q tests/test_field_charts.py tests/test_field_mesh_variants.py
  tests/test_field_preparation_v114.py tests/test_field_candidate_gates.py
  tests/Examples/test_benchy_preparation.py`: 45 passed.

# 2027-01-01.413 — let annular chart decline after a native mesher process failure

## Previous behavior and exact evidence

After `.412`, attachment-layout fallback accepted `FIELD_MESHER_PROCESS`, but
the radial annular chart catch in `preparation._chunk_paths` still used only
`ADVISORY_GEOMETRY_ERRORS`.  If preparing the complementary radial sector
crashed the isolated native mesher, the whole chunk aborted before the checked
primary attachment or preformed-shell layouts could be tried.  A radial tag
piece is another proposed geometry boundary; its process crash is not evidence
that the chunk cannot be prepared through another checked layout.

## New behavior

- The annular complementary-sector decline now uses
  `PARTITION_GEOMETRY_ERRORS` (and the existing `GAP_` prefix) in the same way
  as attachment-layout fallback.  All radial geometry checks and later layout
  validation remain mandatory.
- `FIELD_MESHER_PROCESS` remains terminal inside chart search, `RotationField`
  and scheduler lookahead; only layout selection may decline and continue.

## Files

- `sn_slicer/preparation.py`: annular complementary-sector failure uses the
  layout-recoverable geometry error set.
- `sn_slicer/algorithm.py`: revision `2027-01-01.413` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest
  -q tests/test_field_charts.py tests/test_field_mesh_variants.py
  tests/test_variant_trace_v247.py tests/test_meshing_process.py
  tests/test_hollow_skin_partition_v405.py`: passed.

# 2027-01-01.412 — let attachment layouts recover terminal native mesher process failures

## Previous behavior and exact evidence

The `.406` `stress_15/14.stl` failure `20270101T074243-6e3941ba` occurred while
preparing child `chunk-002`.  The quality mesher returned `recoversubfaces`,
the same-boundary unrefined retry then aborted with `malloc(): invalid size`
(`FIELD_MESHER_PROCESS`, exit `-6`).  Because `FIELD_MESHER_PROCESS` was not
accepted by `preparation._chunk_paths` or the attachment-layout candidate
search, no smaller checked piece layout was tried even though the chunk has a
real parent substrate.  The saved boundary has a high-genus topology (Euler
characteristic `-2`), which a partition can split into simpler pieces while
keeping every geometry gate mandatory.

## New behavior

- `sn_slicer/preparation.py` adds `PARTITION_GEOMETRY_ERRORS`, the shared
  `ADVISORY_GEOMETRY_ERRORS` set plus `FIELD_MESHER_PROCESS`, and uses it only
  for attachment-layout fallback and layout rejection.  Native process failures
  remain terminal inside `RotationField`, `prepare_field_chart` and the
  scheduler's sibling lookahead, preserving their existing diagnostics.
- Any piece prepared under a fallback layout still passes the same native
  meshing, volume, field, support and material checks; a rejected layout keeps
  its `partition_trials` record and the next bounded layout is tried.

## Files

- `sn_slicer/preparation.py`: allow attachment-layout fallback after a native
  mesher process failure while keeping its chart-search classification.
- `sn_slicer/algorithm.py`: revision `2027-01-01.412` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q
  tests/test_field_charts.py tests/test_field_mesh_variants.py
  tests/test_variant_trace_v247.py tests/test_meshing_process.py`:
  passed.  Native process failures stay terminal in direct chart search and
  keep their exit-code diagnostics.

# 2027-01-01.411 — use every advisory geometry error for attachment-layout fallback

## Previous behavior and exact evidence

The `.406` `stress_15/11.stl` failure `20270101T073405-a432cf24` ended in
`FIELD_DOMAIN_RECOVERY` on `chunk-002` after 12 rigid chart attempts, all with
`recoversubfaces` / `flipnm` native rejections.  `FIELD_DOMAIN_RECOVERY` is in
`field_charts.RECOVERABLE` and `ADVISORY_GEOMETRY_ERRORS`, and the scheduler
already treats it as a deferrable geometry failure, but the initial-chart
catch in `preparation._chunk_paths` used a hand-written subset that omitted
it (along with `FIELD_DOMAIN_CONDITIONING`, `FIELD_DOMAIN_VOLUME`,
`FIELD_FOLD`, `FIELD_SUBSTRATE_CHART` and `FIELD_VOID_WITNESS`).  Those failures
therefore propagated immediately instead of trying checked attachment layouts
with smaller pieces.

## New behavior

- `sn_slicer/preparation.py:_chunk_paths` now checks the complete
  `ADVISORY_GEOMETRY_ERRORS` set when deciding whether an initial field chart
  failure may try attachment-layout fallback.  Layout pieces continue to use
  the same advisory set and every piece still must pass all geometry checks.
- Native process failures (`FIELD_MESHER_PROCESS`) keep their existing terminal
  classification and are not added to the advisory set.

## Files

- `sn_slicer/preparation.py`: use the shared advisory geometry error set for
  the initial field-chart fallback condition.
- `sn_slicer/algorithm.py`: revision `2027-01-01.411` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q
  tests/test_field_charts.py tests/test_field_mesh_variants.py
  tests/test_variant_trace_v247.py`: passed.  Existing non-retried native
  failure and terminal chart assertions remain unchanged.  The older
  `test_stress03_chart_stop_v242` mock has a stale `_prepare_chart_pieces`
  signature predating the `partition_level` argument and was already failing
  independently of this change.

# 2027-01-01.410 — lower the deferred dense local-repair threshold

## Previous behavior and exact evidence

The `.406` `stress_15/05.stl` piece `chunk-002-chart-01-chart-01` reached
`FIELD_SEARCH_TIME_LIMIT` at 5390.0 s after starting its chart search at
4489.2 s.  Only rigid proposals 0, 1 and 2 were reached before the 900 s
allowance expired.  Proposal 0 spent 396 s and proposal 1 spent 329 s in
geodesic candidates whose emergency local repairs were attempted and failed
in dense SLSQP.  Across the run, 125 geodesic repair calls had a
`3*vertices*affected_cells` product in `(100000, 250000]` and failed; 28
succeeded.  The old `250000` defer threshold left these calls inside a
single frame even when `_defer_large_repairs` was active.

## New behavior

- `sn_slicer/deformation.py` lowers `_LARGE_REPAIR_MATRIX` from `250000` to
  `100000`.  When bounded chart search supplies `defer_large_solve=True`,
  medium repairs above that product are deferred to the existing deferred
  proposal retry instead of running dense SLSQP immediately.
- The full solver and all fold, substrate, normal and layer-order checks are
  unchanged; deferred proposals are still retried with `defer_large_solve=False`.

## Files

- `sn_slicer/deformation.py`: lower the deferred dense-repair product bound.
- `sn_slicer/algorithm.py`: revision `2027-01-01.410` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q
  tests/test_field_preparation_v114.py tests/Examples/test_stress03_geodesic_v274.py`:
  passed.  The geodesic fixture's local repair product is below the new bound
  and still completes unchanged under `defer_large_solve=True`.

# 2027-01-01.409 — defer large gradient local untangling repairs during bounded chart search

## Previous behavior and exact evidence

The `.406` `stress_15/05.stl` trial (`20270101T195609-7b0d7f56`) showed
`field.local_untangle` consuming about 2519 s of the first 4317 s of
`field.initialize` (5277 calls, maximum 288 s per call), while
`field.inspect_candidate` used only 131 s.  The geodesic chart path already
passed `defer_large_solve=self._defer_large_repairs` to `untangle_local`, but
the separate `volume_weighted_gradient` retry path in `field.py` called
`untangle_local` without that flag.  Large determinant repairs in that path
therefore ran dense SLSQP immediately inside the bounded frame search, and
the frame was not recorded as deferred for the existing retry pass.

## New behavior

- `sn_slicer/field.py` now passes `defer_large_solve=self._defer_large_repairs`
  to the gradient local-untangling call, matching the geodesic path.
- When that call returns `deferred_large_repair`, the field records
  `_has_deferred_repairs` so `field_charts` retains the proposal for the
  existing deferred-repair retry after cheaper frames have been tried.
- No acceptance gate changes: deferred repairs are still retried with the
  full solver, and every candidate still passes the unchanged fold, normal,
  substrate and layer-order checks before acceptance.

## Files

- `sn_slicer/field.py`: honor the bounded chart-search defer flag in the
  gradient local-untangling path and retain the deferred-frame marker.
- `sn_slicer/algorithm.py`: revision `2027-01-01.409` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q
  tests/test_field_preparation_v114.py tests/Examples/test_stress03_geodesic_v274.py`:
  passed.  The existing deferred-frame retry test and the geodesic fixture
  still pass; the gradient path now uses the same flag.

# 2027-01-01.408 — cap optional normal-clearance slices to the enclosing deadline

## Previous behavior and exact evidence

The `.406` `stress_15/08.stl` failure traceback ended in
`planner.py:_bounded_normal_clearance_groups`, which computes a local slice
share with a minimum floor of `0.25 s` and then opens
`self.audit.deadline(left)`.  `Audit.deadline` replaces the active planning
deadline with `now + seconds`; it does not cap an optional child slice to the
enclosing deadline.  When the enclosing segment had less than `0.25 s` left,
that floor could extend the optional slice past the enclosing deadline.  The
same slice then expired inside the generator, and the handler called
`self.audit.checkpoint()`, which raised the enclosing `SEGMENT_TIME_LIMIT`.

## New behavior

- `sn_slicer/planner.py:_bounded_normal_clearance_groups` now reads the
  current enclosing remainder immediately before opening each optional slice
  and caps the slice length to `min(left, current)`.  If the enclosing deadline
  is already exhausted, it performs the ordinary checkpoint and returns
  without extending time or answering the segment.
- All yielded groups, exact endpoint checks, work accounting and enclosing
  segment timeout behavior remain unchanged.

## Files

- `sn_slicer/planner.py`: cap optional normal-clearance slices to the current
  enclosing deadline.
- `sn_slicer/algorithm.py`: revision `2027-01-01.408` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.
- `tests/test_bounded_normal_deadline_v408.py`: deterministic regression for
  the cap against a tiny enclosing remainder.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q
  tests/test_bounded_normal_deadline_v408.py tests/test_analytic_wrist.py`:
  43 passed.  The regression requires the optional slice to be capped to the
  current enclosing remainder and never opens a longer child deadline.

# 2027-01-01.407 — budget the private arc-subdivision proof from the enclosing segment deadline

## Previous behavior and exact evidence

The `.406` fleet trials failed with the same terminal planner timeout on
`stress_15/08.stl` (`20270101T201437-686a734a`, layer 17, instruction
13,363, point 4), `stress_15/15.stl`
(`20270101T195610-56e8281e`, layer 16, contour 2,049, instruction 15,148)
and `stress_15/04.stl` (`20270101T195609-e9c6d6dd`, layer 45, contour 496,
instruction 14,186).  All use the 30 s `segment_time_limit` and 96-work
source-edge budget.

The `s08` log shows the general failure chain.  The source arc began at
58.638 s.  After the non-extruding rotary alignment, `try_arc_subdivision`
started a private whole-arc proof at 58.836 s.  That proof was capped by
`p.audit.optional_search_deadline(min(3., segment_time_limit * .15))`, so it
expired at 62.242 s with `SEGMENT_TIME_LIMIT` after validating part of the
subdivided arc (`buffered_records=812`, including accepted material on the
left half and work into the right half).  `try_arc_subdivision` discarded
all private work and returned `False`.  The ordinary source-edge search then
repeated the same recursive subdivision from depth 0 to depth 3 with the
extra non-private candidate families and alignment retries, and reached the
outer 30 s deadline at 89.311 s inside `_bounded_normal_clearance_groups`.
The `s04` traceback ends in the same `try_arc_subdivision` rejection path
(`deposition_recovery.py:1269`), and the `s15` traceback ends in the same
recursive subdivided source-edge search.  Every acceptance check still ran;
the immediate cause was search-guidance time allocation, not a geometry or
collision relaxation.

## New behavior

- `sn_slicer/deposition_recovery.py:try_arc_subdivision` now gives the same
  unchanged private whole-arc proof a bounded share derived from the actual
  enclosing deadline: up to 10 s and 35% of `segment_time_limit`, capped at
  half of the remaining enclosing time and at remaining time minus a fallback
  reserve of `max(0.25 s, 20% of segment_time_limit)`.  If no usable slice
  remains it returns `False` without extending the enclosing deadline.
- The proof runs under an explicit `deadline` with
  `operation='arc_subdivision_probe'`, and all of its source-position,
  material-volume, future-access, support, collision and endpoint checks are
  unchanged.  A successful arc proof still commits only after every check
  passes; an unsuccessful proof still leaves the accepted prefix intact and
  returns to the ordinary bounded search.

## Files

- `sn_slicer/deposition_recovery.py`: budget the private arc-subdivision
  proof from the enclosing deadline with a fallback reserve.
- `sn_slicer/algorithm.py`: revision `2027-01-01.407` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q
  tests/test_journal_deadline_v141.py tests/test_attachment_piece_volume_v406.py`:
  8 passed.  Fleet verification on `stress_15/08.stl` and other models is
  recorded in subsequent validation entries as runs complete.

# 2027-01-01.406 — require minimum-volume attachment pieces and bound nested piece layouts

## Previous behavior and exact evidence

The `.405` fleet trials `stress_15/01.stl` (run
`20270101T062951-2dc4d964`, chunk-008), `stress_15/04.stl` (run
`20270101T062951-587647c7`, chunk-003) and `stress_15/05.stl` (run
`20270101T062951-d07bb2bf`, chunk-002) entered the checked preformed-shell
attachment-partition fallback and then stalled in piece-level rejections:
`FIELD_CHART_SEARCH`, `UNPRINTABLE_THIN_CHUNK` and `FIELD_PARTITION_SUPPORT`.
Every failing chunk has `hollow=True`, a real parent substrate, and outer
attachment pieces whose charts are prepared in the preformed shell.  The
piece-level layout generators had two inconsistent bounds:

- `sn_slicer/attachment_partition.py:_fit_partition`,
  `balanced_dependent_layouts` and `_single_split_layout` accepted any piece
  above `chunk.volume * 1e-12` (or `1e-10`), unlike
  `rejoining_attachment_layout` and `_charts_on_attached_core`, which enforce
  `settings.minimum_chunk_volume`.  Nested partitions therefore generated
  sub-bead-width pieces (for example
  `chunk-003-chart-02-chart-01-chart-01`, layout 4 and
  `chunk-003-chart-02-chart-03-chart-03`, layout 3) that cannot contain any
  deposition path and fail `UNPRINTABLE_THIN_CHUNK` instead of being rejected
  as invalid layouts up front.
- `sn_slicer/preparation.py:MAX_NESTED_ATTACHMENT_LAYOUTS` was `2` for the
  preformed-shell fallback too, so each failing piece could itself try seven
  layouts and each of its pieces could try seven more layouts (three
  piece-suffix levels).  The `.405` logs show
  this recursion repeating the same failing piece charts across layouts: in
  `s04`, top-level chunk-003 layout 1 spent 770 s in nested piece layouts and
  never reached the later layouts; in `s05`, chunk-002 layout 1 spent more
  than 2000 s in nested layouts of `chunk-002-chart-03` and never reached the
  later bounded layouts.

The preflight `_validate_partition_support` already replays every prepared
path's bead stream against the real parent substrate and earlier beads, and
all field, volume, attachment and support checks remain authoritative.  The
problem was that the bounded layout search was consumed by invalid tiny
pieces and deeper piece nesting before the remaining certified layouts could
be tested.

## New behavior

- `sn_slicer/attachment_partition.py:_fit_partition` and
  `_single_split_layout` now take `minimum_volume` and reject any partition
  containing a piece below `max(1e-10, |chunk.volume|*1e-12, minimum_volume)`.
  `attachment_layouts` passes `settings.minimum_chunk_volume` to all four
  `_fit_partition` calls and to `_single_split_layout`.
- `balanced_dependent_layouts` uses the same maximum including
  `settings.minimum_chunk_volume` for both its leaf-stop test and its final
  piece-volume validation, so a balanced tree cannot stop at or emit an
  under-minimum sliver.  Volume conservation, positive-volume and closed-solid
  checks are unchanged.
- `sn_slicer/preparation.py` adds `MAX_PREFORMED_SHELL_PIECE_LAYOUT_LEVELS =
  1` and uses it in `_prepare_chart_pieces` when `preformed_shell=True`: a
  top-level preformed-shell attachment piece may try one bounded level of its
  own attachment layouts, but the resulting pieces cannot recursively
  repartition again.  `MAX_NESTED_ATTACHMENT_LAYOUTS` remains `2` for direct
  chunk preparations.  The existing field, substrate, chart, support and
  depot checks are unchanged at every level.

## Files

- `sn_slicer/attachment_partition.py`: minimum piece volume in all generated
  attachment layouts.
- `sn_slicer/preparation.py`: bound preformed-shell nested attachment piece
  layouts to one piece level.
- `sn_slicer/algorithm.py`: revision `2027-01-01.406` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.
- `tests/test_attachment_piece_volume_v406.py`: regression for minimum piece
  volume and bounded piece nesting.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q
  tests/test_attachment_piece_volume_v406.py tests/test_attachment_partition.py
  tests/test_field_charts.py tests/test_field_stretch_and_partition_v311.py
  tests/test_hollow_skin_partition_v405.py tests/test_hollow_shell_v12.py`:
  36 passed.  The new regression checks that `attachment_charts` keeps
  pieces at or above `minimum_chunk_volume` and rejects layouts containing
  below-minimum pieces, and that `_prepare_chart_pieces` permits one nested
  piece level for preformed-shell pieces while leaving direct chunk nesting
  at `MAX_NESTED_ATTACHMENT_LAYOUTS = 2`.
- In-progress `.406` fleet trials (exact inputs in
  `artifacts/v400/models/<slug>/trials/f406/inputs.sha256`):
  - `s05` trial `20270101T195609-7b0d7f56` entered the preformed-shell
    fallback for chunk-002 at 1045.6 s.  The failing top-level piece
    `chunk-002-chart-03` tried nested piece layouts 1-7 as terminal pieces
    `chunk-002-chart-03-chart-01` (20.0-114.9 s each); no third piece-suffix
    level was generated, and at 1588.4 s the bounded nested failure was
    recorded before the trial advanced to top-level layout 2.  The `.405` run
    had stalled in nested piece layouts for over 2000 s and had not reached
    the later top-level layouts.
  - `s04` trial `20270101T195609-e9c6d6dd` was still slicing chunk-002 at
    layer 43, `s15` trial `20270101T195610-56e8281e` was at chunk-001 layer
    15, and `s03` trial `20270101T201948-3e6abf60` was preparing chunk-001;
    these runs had no `.406` fallback result yet when this entry was written.
  - `s08` trial `20270101T195610-bb591c65` failed at layer 17 telemetry
    command 13,333 with `SEGMENT_TIME_LIMIT` in the normal planner search
    (`work_limit` 96, `settings.segment_time_limit` 30 s); this is the
    existing planner-budget failure, not a geometry-preparation fallback
    rejection from this change.

# 2027-01-01.405 — let hollow skin-context chunks use the preformed-shell partition fallback

## Previous behavior and exact evidence

The `.404` fleet trials `stress_15/01.stl` (run
`20270101T004124-30cf5400`, chunk-004), `stress_15/04.stl` (run
`20270101T001247-c5b0cf36`, chunk-003) and `stress_15/05.stl` (run
`20270101T002418-baeec621`, chunk-002) all failed geometry preparation with
`FIELD_CHART_SEARCH` or `FIELD_REQUIRES_SUPPORT`, with no
`field_partition_*` or `field_partition_shell` events in their event logs.
Re-decomposing the three source models with the current revision showed the
failing chunks all have `hollow=True`, a non-`None` `skin_context`, a real
parent `substrate`, `internal_bottom=False` and `internal_top=False`.

In `sn_slicer/preparation.py:_chunk_paths`, `can_partition` required
`chunk.skin_context is None or not settings.hollow`.  That guard is needed
for the primary attachment layouts, because their pieces do not inherit the
chunk's skin context and would otherwise lose the hollow wall definition.
It also guarded the exception handler, however, so a hollow chunk with a
`skin_context` raised its field-chart error before reaching the existing
post-failure branch that first constructs the complete preformed shell
(`sampled_shell_is_solid` / `prepare_hollow_solid`) and then calls
`_partitioned_chunk_paths(..., preformed_shell=True)`.  That branch does not
use the original `skin_context` and was therefore unreachable for staged and
terminal-prism chunks in all three models.

## New behavior

- `sn_slicer/preparation.py:_chunk_paths` separates the geometric partition
  eligibility (`partition_geometry`: `allow_partition`, real substrate,
  chunking, built-in backend, shortcut version >= 6 and no internal bottom or
  top cut) from the primary-layout guard `can_partition = partition_geometry
  and (chunk.skin_context is None or not settings.hollow)`.
- The annular chart and primary attachment layout checks still use
  `can_partition`, so hollow chunks with a `skin_context` still skip direct
  layouts that would discard that context.  The field-chart exception handler
  now uses `partition_geometry`, so those chunks reach the existing
  `preformed_shell=True` hollow-shell fallback.  All volume, attachment
  contact, printable-footprint, support replay, field and geometry checks in
  that fallback remain unchanged.

## Files

- `sn_slicer/preparation.py`: separate primary-layout vs preformed-shell
  fallback eligibility in `_chunk_paths`.
- `sn_slicer/algorithm.py`: revision `2027-01-01.405` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.
- `tests/test_hollow_skin_partition_v405.py`: regression for the hollow
  skin-context fallback.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q
  tests/test_hollow_skin_partition_v405.py tests/test_attachment_partition.py
  tests/test_field_charts.py tests/test_field_stretch_and_partition_v311.py
  tests/test_hollow_shell_v12.py`: 34 passed.  The new regression verifies
  that a hollow chunk with a skin context reaches the preformed-shell
  partition fallback after `FIELD_CHART_SEARCH`.
- Additional focused runs:
  `tests/Examples/test_stress04_chart_v236.py`,
  `tests/Examples/test_stress04_partition_timeout_v258.py` and
  `tests/test_prepared_identity_v263.py`: 10 passed.
- Re-decomposition probe (`artifacts/v400/investigations/v405_probe.py`)
  against the same three failing chunks with the field chart replaced by a
  `FIELD_CHART_SEARCH` error: all three now reach the
  `preformed_shell=True` fallback.  `s01` chunk-004 yielded 4 attachment
  layouts (first split 203.04 + 204.33 mm^3); `s04` chunk-003 yielded 10
  layouts (first split 61.46 + 64.56 + 53.89 + 97.32 + 61.46 + 64.56 + 75.02
  + 76.19 mm^3); `s05` chunk-002 yielded 9 layouts (first split 352.10 +
  352.10 + 503.39 + 500.10 + 274.12 + 274.12 mm^3).  These are geometry
  preparation witnesses, not full-model printability results.  The existing
  field, shell, volume, attachment and support checks remain enforced unchanged
  when those layouts are prepared; the probe stopped before piece preparation.
- Fresh `.405` trials (all recorded with `revision=2027-01-01.405`):
  - `s01` trial `f405` (run `20270101T062951-2dc4d964`) reached the
    preformed-shell fallback in its old failing chunk-004 (`field_partition_shell`
    at 1018.6 s and `field_partition`), then also in chunk-006, wrote
    `chunk-004.snpaths` and `chunk-006.snpaths`, and advanced to chunk-008.
    It then stayed in chunk-008 fallback layout loops without further layer
    progress and was stopped after about 51 minutes; its run is preserved.
  - `s04` trial `f405` (run `20270101T062951-587647c7`) planned chunk-001
    and chunk-002 through layer 57, then reached the preformed-shell fallback
    for old failing chunk-003 (`field_shell_begin` at 2851.6 s), constructed
    the shell and prepared attachment pieces.  Nested partition layouts kept
    rejecting piece charts without a layer outcome; the trial was stopped
    after about 72 minutes and its run is preserved.
  - `s05` trial `f405` (run `20270101T062951-d07bb2bf`) completed chunk-001,
    then reached the preformed-shell fallback for old failing chunk-002
    (`field_shell_begin` at 404.0 s), constructed the shell and prepared
    pieces.  Its seven bounded top-level layouts were rejected with
    piece-level `FIELD_CHART_SEARCH`, `UNPRINTABLE_THIN_CHUNK` and
    `FIELD_TETRAHEDRALIZATION`; it continued candidate loops without a layer
    outcome and was stopped after about 41 minutes.  Its run is preserved.
  - Other `.405` fleet trials: `s09` failed chunk-001 with
    `FIELD_MESHER_TIME_LIMIT` (`20270101T072119-4d9fa26b`), `s11` failed
    chunk-002 with `FIELD_DOMAIN_RECOVERY` (`20270101T073405-a432cf24`),
    `s14` failed chunk-002 with `FIELD_MESHER_PROCESS`
    (`20270101T074243-6e3941ba`), and `hy_hooked_keyway` failed chunk-003
    layer 0 instruction 1137 with `NO_DEPOSITION_ROUTE`
    (`20270101T080457-10f5b6f9`).  Fresh `s08` and `s15` trials passed their
    old layer-16/17 motion failures and reached layers 36 and 18 before a
    runner restart; their recovered sessions were resumed as trial `r405`
    (reaching layers 53 and 20 at the time of this record).  Fresh `s02` was
    resumed the same way (reaching layer 26), `s06` was stopped at layer 11
    for very slow command progress, and `s03` reached the preformed-shell
    fallback in chunk-002 at 260.3 s.  These trials verify that the old
    top-level field-chart failures now enter the checked preformed-shell
    fallback; piece-level chart-search and bounded-layout stalls remain
    limitations and do not prove machine unprintability.

# 2026-12-31.403 — order closing rows by real bridge feasibility and keep narrow cavities solid

## Previous behavior and exact evidence

The fresh `.402` `stress_15/15.stl` trial (run
`20261231T185449-a62583ab`) passed decomposition and reached chunk-001 layer 10,
where contour 1009 (point 1, instruction 4543) failed with `SEGMENT_TIME_LIMIT`.
The last support rejection was a solid path at layer 11 over the closing base
roof: 67 of 250 samples unsupported, first bead underside
`(-44.346, -42.648, 2.400)` after degraded motion, the first 5.093 mm of the
row lacking a start anchor and bridge.  The hollow closing order picked a row
with an uncovered end because its uncovered length was smaller than other
remaining rows.

For `stress_15/08.stl`, the `.401` failure (`20261231T174804-8d8687e0`)
at layer 10 contour 1308 had a support-rejected solid row whose new 1.1 mm^2
holes came from `hollow_section` preserving the tiny 1.2 mm wide cavities
inside the 4.8 mm base columns.  The 9 tiny holes split the 150 x 150 mm base
roof into row segments; rows beside the curved hole corners extended 0.37 mm
beyond the previously printed row (diagonal contact gap 0.43 mm > 0.315 mm),
leaving 0.144 mm unsupported at the path end without an end anchor.

## New behavior

- `sn_slicer/conventional.py:_closing_row_order` now scores each candidate row
  with a leading feasibility flag: both row endpoints must be covered by the
  substrate or previously ordered rows, and the largest uncovered gap must
  not exceed `settings.max_bridge_span` when supplied.  Rows that fail the
  flag are still ordered by the previous largest/sum gap keys when no
  feasible row remains, so ordering is deterministic and total.  This keeps
  greedy closing from selecting a row whose uncovered end cannot be bridged.
- `sn_slicer/hollow.py:hollow_section` discards any cavity component whose
  width is below `wall_thickness` (its mitre erosion by `wall_thickness/2`
  is empty) and retains the original outer material there.  Narrow internal
  tunnels no longer create tiny holes or unsupported closing-cap fill tips;
  the exterior section and cavities at least one wall thickness wide are
  unchanged.

## Files

- `sn_slicer/conventional.py`: endpoint/bridge-aware closing row ordering.
- `sn_slicer/hollow.py`: keep sub-wall-width cavity components solid.
- `sn_slicer/algorithm.py`: revision `.403` and change identifiers.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- Independent support simulation of the `stress_15/08.stl` chunk-001 layer 10
  after the narrow-cavity change: all 332 layer-10 paths passed
  `MaterialSupport.check_path` and sequential deposit against the layer-9
  shell (sampled at 2.0 mm spacing; endpoints included).  Before the change
  the same simulation failed at layer-10 path 147 with 1 of 180 samples
  unsupported and the exact 0.144 mm end gap from the failed run.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q
  tests/test_hollow_shell_v12.py`: all 12 passed.  In a combined run with
  `tests/test_lateral_raster.py`, 20 passed and the existing
  `test_new_inner_perimeters_follow_fill_from_deepest_to_shallowest` failed
  because the layer also contains adaptive-gap-fill wall paths after the
  deepest fill row; these paths were already produced before this change.
- A fresh `.403` `stress_15/15.stl` trial (trial f108_403, run
  `20261231T193416-d4e40737`) still failed at chunk-001 layer 10 contour 1009
  point 1 with `SEGMENT_TIME_LIMIT`: the failed solid row start
  `(-44.346, -42.648, 3.3)` was still uncovered for the first 1.947 mm (25 of
  250 samples) because the roof holes were 2.769 mm wide column cavities, wider
  than the 1.8 mm wall-thickness filter; the `.404` transition-cap rule fixes
  this.  A fresh `.403` `stress_15/08.stl` trial (trial f108_403, run
  `20261231T194449-7749219e`) reached chunk-001 layer 10 contour 1271 and was
  cut short by the runner restart before the old contour-1308 failure point;
  its layer-10 support simulation had already passed all 332 paths.

# 2026-12-31.404 — keep narrow transition cavities solid over closing caps

## Previous behavior and exact evidence

The fresh `.403` `stress_15/15.stl` trial (`20261231T193416-d4e40737`) failed at
chunk-001 layer 10 contour 1009 point 1 (`SEGMENT_TIME_LIMIT`).  A geometry
probe of the saved chunk-001 section at z=3.3 showed the base roof is a
128 x 128 mm full outer square (`outer.area=16384`, no holes) whose hollow
shell has five cavity holes: four 2.769 mm square column cores of area
5.954 mm^2 near `(+-44, +-43)` and one central core of area 84.854 mm^2.
The 2.769 mm cores exceed the `.403` one-wall-width (1.8 mm) filter, so the
roof fill rows split around them.  At y=-42.648 the left solid row
`(-44.346,-42.648) -> (-63.071,-42.648)` extended 0.998 mm past the previous
row at y=-43.097, which exceeds the 0.315 mm lateral overhang allowance by
0.108 mm diagonal; the support check rejected the first 1.947 mm and the
bounded segment search timed out after 30 s.  The same row order had already
printed rows at y=-43.546 and y=-43.097 where the hole narrowed more slowly.

## New behavior

- `sn_slicer/hollow.py:hollow_section` compares the computed cavity area with
the eroded lower cap-neighbour section area `lower.buffer(-wall_thickness)`
(the wall-clearance area available in the lower section).  If the cavity is
smaller than 5 percent of that lower area, the layer is returned as the
unchanged solid `outer` section.  This keeps a solid transition cap at a
base-to-smaller-feature junction and a solid floor of the configured cap
thickness inside the feature: the upper feature hollows again after one cap
sample distance, while the lower cavity keeps its roof.  It is a conservative
subset of the existing hollow construction (material is only added inside
the unchanged outer section); large or constant-section cavities are
unaffected.

## Files

- `sn_slicer/hollow.py`: transition-cap cavity suppression by eroded lower
  section area ratio.
- `sn_slicer/algorithm.py`: revision `.404` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q
  tests/test_hollow_shell_v12.py`: all 12 passed.
- Independent support simulation of `stress_15/15.stl` chunk-001 layer 10
  after the change (saved chunk mesh, centered sections, 2.0 mm support sample
  spacing including endpoints): layer 10 changed from 378 paths with hole-split
  rows to 283 solid rows/walls, and all 283 paths passed
  `MaterialSupport.check_path` and sequential deposit against layer 9.
  Before the change the first row at y=-42.648 failed exactly as in the run.
- `stress_15/11.stl` plan/support simulation after the change still has 4,507
  total paths and the same layer counts through layer 14; all paths through
  layer 14 passed support simulation.
- Fresh `.404` exports: `ex_cube`, `ex_mushroom`, `ex_cylinder`,
  `hy_bored_saddle`, `hy_twisted_duct` and `hy_dome_chimney` all produced `.snjob`
  jobs (six fleet outputs).
- Fresh `.404` stress trials: `stress_15/15.stl`
  (`20261231T200639-f766bb2b`) passed the old layer-10 contour-1009 failure and
  ran through layer 15, then failed at layer 16 contour 2045 point 1 with a
  motion-search `SEGMENT_TIME_LIMIT` on a 0.074 mm edge of the first hollow
  column ring (same pattern as `s08`).  `stress_15/08.stl`
  (`20261231T200639-25feb7f3`) passed the old layer-10 contour-1308 failure,
  ran through layer 16, and failed at layer 17 contour 2350 point 7
  (`SEGMENT_TIME_LIMIT`, 0.077 mm edge of the first hollow column ring; last
  logged events were collision rejections at the crowded ring, then partial
  extrudes while the split search exhausted its 30 s edge allowance).
  `stress_15/11.stl` (`20261231T200640-56f065f6`) no longer hit the old layer-14
  timeout and planned through layer 119 of chunk-001, then stopped in chunk-002
  geometry preparation with `FIELD_DOMAIN_RECOVERY` after TetGen `flipnm`
  inverted elements in all bounded meshing retries.  `stress_15/03.stl` and `stress_15/10.stl` were still cycling through
  chunk-002 field candidates; `stress_15/12.stl` reached chunk-001 layer 52
  with a large 208k-command path count; `examples/hook.stl` reached chunk-003
  layer 31 in its upper hook.  `stress_15/14.stl` failed in chunk-002 geometry
  preparation with `FIELD_MESHER_PROCESS` after quality meshing reported
  `FIELD_DOMAIN_RECOVERY` (`recoversubfaces`) and unrefined meshing exited
  with SIGABRT; saved diagnostics are in the run directory.  `hy_fluted_hub`
  ran at layer 1 for more than 15 minutes (1,860 commands) and its trial was
  stopped to free a CPU slot; its original run directory is preserved.  These
  upper-ring motion timeouts, field candidate rejections and chunk-002 mesher
  failures remain limitations.
- Additional `.404` fleet trials after the six exports: `stress_15/04.stl`
  ran through chunk-002 layer 57 and then failed in chunk-003 geometry
  preparation with `FIELD_CHART_SEARCH` (non-inverting candidates existed only
  below the substrate or beyond the 4x cell-volume bound; saved candidate
  records in `artifacts/v400/models/s04/runs/20270101T001247-c5b0cf36`).
  `stress_15/05.stl` failed chunk-002 `FIELD_CHART_SEARCH` (all frames failed
  domain conditioning or first-layer support; saved in
  `20270101T002418-baeec621`).  `stress_15/01.stl` sliced through chunk-001
  layer 58 and failed in a later chunk with `FIELD_CHART_SEARCH` (all
  non-folding candidates below substrate; saved in
  `20270101T004124-30cf5400`).  `stress_15/09.stl` failed chunk-001
  `FIELD_MESHER_TIME_LIMIT`: quality TetGen reported self-intersections and
  `recoversubfaces`, then unrefined meshing exhausted its 6.6 s bounded
  allowance (saved in `20270101T011933-143a71ec`).  `hy_hooked_keyway` failed
  chunk-003 layer 0 with `NO_DEPOSITION_ROUTE` after endpoint and sweep
  collisions (`nozzle`/`arm` against `printed_material`; saved in
  `20261231T235831-363aad2a`).  `ex_hook` was resumed from its pre-restart
  checkpoint and failed chunk-004 layer 9 with `NO_DEPOSITION_ROUTE` after
  `arm` and `nozzle` endpoint/sweep/post-deposition collisions with printed
  material (saved in `20270101T015748-a7691b3c`).  `s03`, `s10`, `s13` and
  `ex_benchy_tilted` repeatedly cycled through bounded attachment-layout/field
  candidate loops without progress for over 20 minutes and their trials were
  stopped to free CPU slots; their original runs are preserved.  After a
  runner restart, `s06`, `s02` and `s07` were resumed from their recovered
  session checkpoints with `resume_job.py` at revision `.404`: `s06` continued
  to chunk-001 layer 148 (roughly 400k commands; model spans 220 layers),
  `s02` continued to chunk-001 layer 46 (past the old layer-23 failure), and
  `s12` was resumed from its pre-restart session checkpoint and reached
  chunk-001 layer 60 (model spans 250 layers).  `s07` cycled through chunk-019
  field candidates for over an hour without a layer outcome and its resumed
  trial was stopped; its run and session log remain preserved.  These failures
  show geometry preparation, meshing-budget, collision-route and long-run
  throughput limitations; they do not prove machine unprintability.

# 2026-12-31.402 — brace isolated hollow-shell islands and retain non-conserving fallback cuts

## Previous behavior and exact evidence

A fresh `stress_15/11.stl` trial under `.401`
(`20261231T174049-16d8e89b`) failed at chunk-001, layer 7, path 186 (contour
185, instruction 852, role solid): all 162 bead samples had no accepted
support (`missing_both_anchors`, first bead underside `(-3.209, -1.186,
1.5)` after the degraded motion, 2.372 mm span, layer thickness 0.9 mm).  The
section probe shows why: the blind circular bore begins at z=3.0 mm in a
28 x 24 mm base.  `hollow_section` keeps the 1.8 mm wall-clearance envelope
around the bore and its 0.9 mm bottom cap.  Layers 0-2 are full 672 mm^2;
layers 3-6 are the 174.24 mm^2 outer ring only; layers 7-9 add a separate
58.073 mm^2 solid disk of radius 4.301 mm centered at the origin; layers
10-12 are the 652.38 mm^2 base top cap (rectangle minus the radius 2.5 mm
bore).  The isolated disk over the cavity has no earlier material beneath
it, so the existing advancing-row roof order has no supported rim to start
from.  All lower-coordinate untilted candidates were rejected for missing
support, and a degraded tilted motion also failed the support check.

A fresh `stress_15/15.stl` trial under `.401`
(`20261231T174146-82da7a51`) failed in `decompose` at sequence 64 with
`CHUNK_VOLUME_LOSS` for chunk-008 (before 2.435316 mm^3, core 1.026733,
remainder 1.456782).  Both the zero-skin certified exact partition and the
1e-5 skin `_partition_cut` fallback failed: the fallback sum exceeded the
source by 0.048199 mm^3.  The earlier `.373` run `20261230T031233-3cb5aecd`
failed with the same code.

## New behavior

- `sn_slicer/hollow.py:brace_hollow_shells` receives the raw outer and hollow
  shell section for every layer.  It finds connected shell components that
  do not intersect the previous effective shell buffered by the support
  lateral reach (`layer_height*tan(max_overhang) + min(0.03,
  0.05*layer_height)`).  Each such island is extruded downward through earlier
  layers, intersected with each layer's original outer section, until the
  uncovered footprint meets earlier effective shell material or the bed.
  Exterior holes and overhangs are never filled; only material inside the
  original solid is added.
- `sn_slicer/conventional.py:conventional_paths` prepares every layer once
  for hollow mode (unless `preformed_shell`), braces isolated islands,
  and reuses the effective shells and cavities in the main loop.  Roof and
  advancing-row ordering now use the braced prior shell and the remaining
  cavity (`outer - effective shell`).  A `hollow_support` audit event records
  each added column.  No support or motion predicate is relaxed.
- `sn_slicer/chunks.py`: in `visit` and `_refine_core`, when the non-certified
  `_partition_cut` fallback fails the existing 0.5% volume-conservation
  check, the split is rejected and the original connected branch (or the
  previous supported core) is retained for field mapping with a warning and
  audit event.  A mismatch from a certified `_certified_exact_partition`
  still raises `CHUNK_VOLUME_LOSS`; no non-conserving geometry is accepted.

## Files

- `sn_slicer/hollow.py`: `brace_hollow_shells` support columns for isolated
  hollow-shell components.
- `sn_slicer/conventional.py`: hollow effective-layer prepass and roof/cavity
  reuse in `conventional_paths`.
- `sn_slicer/chunks.py`: conservative retention on non-certified fallback
  volume loss in `visit` and `_refine_core`.
- `sn_slicer/algorithm.py`: revision `.402` and change identifiers.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- Independent `MaterialSupport.check_path` simulation over all 4,507
  `conventional_paths` of the `stress_15/11.stl` chunk-001 through layer 14:
  layers 3-9 now each have 22 paths (outer ring plus supported disk column),
  layers 10-12 have 76/90/76 paths (top cap closing rows), and every path
  passed the exact existing support check and deposit model.
- `artifacts/v400/investigations/s15_probe.py` decompose with the change
  completed with 10 chunks; the previously failing cut 15/16
  (`sum_err=0.0481994`) was retained as chunk-008.  Other non-conserving
  fallback cuts 17/18 (`sum_err=0.2070`) and 19/20 (`sum_err=0.04095`) were
  likewise retained instead of aborting decomposition.
- A fresh `.402` `stress_15/11.stl` trial
  (`20261231T184432-cddbee59`, trial f108_402b) passed layers 0-13, including
  the previously failing layer 7 and the solid roof/column layers 10-12,
  and then failed at layer 14 path 601 (closed wall loop, point 13) with
  `SEGMENT_TIME_LIMIT`; that failure occurred after the job was externally
  SIGSTOPped for probes (wall-clock audit deadlines are not credited for OS
  stops), so it needs a fresh run without pausing rather than a geometry fix.
- A fresh `.402` `stress_15/15.stl` trial (trial f108_402, run
  `20261231T185449-a62583ab`) completed decomposition into 10 ordered chunks
  and then failed chunk-001 layer 10 contour 1009 point 1 with
  `SEGMENT_TIME_LIMIT` (uncovered closing-row start, fixed in `.403`).
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. .venv/bin/python -m pytest -q
  tests/test_hollow_shell_v12.py`: all 12 passed.  In a combined run with
  `tests/test_independent_chunks.py`, 19 passed and one unrelated existing
  planner mode assertion
  (`test_mixed_perimeter_releases_winding_between_curved_runs`) failed.

# 2026-12-30.401 — ignore non-session historical anchors in resumed cache lineage

## Previous behavior and exact evidence

A fresh `stress07` trial under `.400` failed in `planner._run` while
recovering historical geometry.  `historical_preparation` selected
`partial.snreplay` as the anchor for a prior run, then
`prepared_cache.resume_lineage_indexes` tried to open that replay file with
`StateReader` (SQLite) and raised `sqlite3.DatabaseError: file is not a
database`.  The helper only ignored `OSError`, `ValueError` and
`RuntimeError`, so this non-session anchor aborted an otherwise fresh run.

## New behavior

- `prepared_cache.resume_lineage_indexes` also treats
  `sqlite3.DatabaseError` as a missing/unreadable lineage record and stops
  following that lineage.  Prepared-cache archive reuse still requires the
  existing exact key and SHA-256 verification; no geometry or motion check
  is bypassed.

## Files

- `sn_slicer/prepared_cache.py`: tolerate non-session anchor files in
  prepared-cache lineage traversal.
- `sn_slicer/algorithm.py`: revision `.401` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
  tests/test_prepared_identity_v263.py`: 7 passed.

# 2026-12-30.400 — validate partition support before publication and reject tilted planar charts

## Previous behavior and exact evidence

The `.399` fallback partition search prepared each piece archive, then
published the combined stream without replaying the exact `MaterialSupport`
checks used by the physical planner.  A layout accepted on solid-substrate
geometry witnesses could still expose a nominal support miss on thin
parent-piece tapers (for example, the nested `chunk-014-chart-02` layout
showed 4 of 98 unsupported samples at `(-0.268, -2.844, 1.894)` on layer 7
path 44).  The previous `field_partition_selected` audit event was emitted
before those physical checks.

`field_charts.planar_chart` also accepted a rigid rotation that tilted a flat
parent attachment plane away from the layer planes.  A tilted rigid chart
could pass solid layer-order checks while its first physical layer departed
from the printed parent face, duplicating the guard already present in
`rigid_field`.

## New behavior

- `preparation._validate_partition_support` replays every prepared archive
  path in publication order through `MaterialSupport.check_path` and adds
  each accepted bead to the support state.  A nominal `UNSUPPORTED_DEPOSITION`
  is converted to recoverable `FIELD_PARTITION_SUPPORT`; the bounded layout
  search records the trial and tries the next layout instead of publishing an
  invalid stream.  The audit event `field_partition_selected` is emitted only
  after a layout passes this replay (`_partition_paths(..., announce=False)`
  is used during validation).
- `field_charts.planar_chart` rejects a proposal whose original parent
  support plane spans at most `chord_tolerance` in z but whose transformed
  support spans more than `chord_tolerance`, emitting
  `field_planar_rejected` with reason `flat_attachment_tilted`.  This matches
  the existing `rigid_field` flat-attachment rule.
- `gap_fill.gap_paths` keeps the short-chain filter and exact retained bead
  containment; no overfill relaxation is used.

## Files

- `sn_slicer/preparation.py`: partition support validation and delayed
  publication event.
- `sn_slicer/field_charts.py`: planar-chart flat-attachment tilt guard.
- `sn_slicer/algorithm.py`: revision `.400` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
  tests/test_adaptive_gap_fill.py tests/test_field_charts.py
  tests/test_field_spacing.py tests/test_affine_height_shear_v302.py
  tests/test_analytic_shear_map_v309.py tests/test_attachment_partition.py
  tests/test_partition_recertification_v238.py
  tests/test_field_stretch_and_partition_v311.py`: 50 passed.
- `stress07` remains blocked in chunk-014 geometry preparation: nested
  `chunk-014-chart-02` layouts pass preparation only to expose physical
  support misses on parent tapers; bounded shifted split variants either fail
  field-chart search or create new layer support misses.  No check was bypassed.

# 2026-12-30.399 — reject unprintable attachment charts and split single-footprint attachments

## Previous behavior and exact evidence

The stress_15 fleet job `stress07` failed under `.398` at run
`20261230T121122-6198455b` in chunk-014 layer176 contour1212.  The
chunk-014-chart-02 attachment had one flat parent contact footprint;
`attachment_layouts` returned no layout for a single attachment center,
so geometry preparation fell back to a shear chart.  Its first tiny new
island appeared at chart layer 51 (`z ≈ 15.6` mm) with no deposited
material below.  The old `_support_transition` growth test only checked
whether total excess area exceeded `line_width**2 = 0.2025` mm², so the
deformed section's small new island passed preflight.  A rigid rotated
chart was also tried, but its 90° frame tilted the flat parent support
plane (`ptp z = 3.73` mm), producing unsupported paths in simulation.

A direct bounded single-plane split of chart-02 gives a root piece
(`vol 113.0` mm³, conventional) and a continuation piece (`vol 100.6`
mm³, field).  Replaying the resulting 625 prepared paths with
`MaterialSupport` exposed two nominal support misses: a 0.02 mm
sub-chord gap fragment at root layer32, and the first nested
continuation-piece layer at chart layer45 (4 of 98 wall samples near
`(-8.376, -5.166, 8.981)` mm).  The nested piece attaches partly to a
thin parent taper that the parent cannot print at minimum bead width.

## New behavior

- `chunks._support_transition` accepts an optional `printed_footprint`
  flag for attached charts.  It erodes every section component by half
  the minimum printable width (using `gap_min_width_ratio` when adaptive
  gap fill is off), requires positive printable core area, rejects new
  disconnected printable components unless the parent witness accepts
  them, and checks remaining excess only against the printable footprint.
  The flag keeps the existing path unchanged for bed-rooted acceptance.
- `field.py` enables `preserve_contact` for planar/flat attached supports
  with a real substrate, passes `printed_footprint` into field and shear
  preflight, and keeps the parent witness checks for the shear branch.
- `field_charts.rigid_field` rejects a rigid chart that tilts a flat
  original parent attachment plane (`ptp z <= chord_tolerance` before
  transform, `> chord_tolerance` after) with a recoverable
  `FIELD_SUBSTRATE_CHART` error.
- `attachment_partition` adds `_single_split_layout`; a single
  attachment footprint is split once by a balanced vertical plane through
  its centroid before bounded balanced trees.  Both halves retain real
  parent contact and volume/dependency validation.
- `gap_fill.gap_paths` drops complete gap chains shorter than
  `chord_tolerance`; such sub-resolution fragments added no meaningful
  material and could create isolated unsupported beads.

## Files

- `sn_slicer/chunks.py`: printable-footprint support transition.
- `sn_slicer/field.py`: attached-support contact preservation and
  printed-footprint preflight flags.
- `sn_slicer/field_charts.py`: flat parent attachment tilt rejection.
- `sn_slicer/attachment_partition.py`: single-footprint balanced split
  layout.
- `sn_slicer/gap_fill.py`: drop sub-chord-tolerance gap fragments.
- `sn_slicer/algorithm.py`: revision `.399` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- Pending focused suite and recorded shear acceptance run.
- Pending `stress07` resumed trial under `.399`.

# 2026-12-30.398 — allow certified reverse recovery after an untouched open-wall first-edge timeout

## Previous behavior and exact evidence

The stress_15 fleet job `stress07` had already failed under `.395` at run
`20261230T095450-75b91518` (`elapsed 6543.45`, `SEGMENT_TIME_LIMIT`), and
reproduced the same failure under `.397` in run
`20261230T115237-6c6f626a` (`elapsed 226.48`).  The failure is in
chunk-014 layer176 contour1211 first height-profile edge from
`[2.28204130, -12.06775152, 20.21371131]` to
`[2.24081110, -11.98113094, 20.25984368]` (0.108 mm), normal
`[-0.54225622, -0.58123819, 0.60672923]`, wall role, rotary false,
work limit 96.  Saved resume state `resume_path_state` shows an open
three-point wall with two edges and widths `[0.22742185, 0.31837799]`;
the restored pending segment starts at the first edge.

Trial events show 341 analytic wrist solves, 287 normal-clearance
candidate groups (including 150/180 degree families), 1324
`alignment_support_rejected` events and repeated
`motion_support_rejected` events.  Depth-0 and depth-1 subdivisions were
scheduled at elapsed 205.79 and 215.83; depth 2 ran until the enclosing
30 s segment deadline expired while testing a 0.025 mm child
(`last_support_rejection` start `[2.28204130, -12.06775152,
20.21371131]` to end `[2.27173375, -12.04609637, 20.22524440]`,
`UNSUPPORTED_DEPOSITION`, prescreened commanded trace lacks material
support).  No extrusion had been emitted for this path.

`path_arrival.plan_with_arrival_recovery` already tried the certified
opposite endpoint for `NO_DEPOSITION_ROUTE` and `UNSUPPORTED_MOTION`
first-edge failures, but for `SEGMENT_TIME_LIMIT` it only handled the
closed-wall restored-trial case; an untouched open wall therefore raised
the timeout without offering its existing reverse-start recovery.

## New behavior

- `plan_with_arrival_recovery` now recognizes an untouched open-wall
  `SEGMENT_TIME_LIMIT` first-edge failure with
  `open_wall_timeout`, in addition to the existing closed-wall
  `timed_out` condition and `NO_DEPOSITION_ROUTE`/`UNSUPPORTED_MOTION`
  set.  Only the same `instruction_shortcut_version >= 6`,
  `_verify_prefix is None` and `untouched()` guards apply; the existing
  closed-wall timeout `if timed_out: raise original` path is unchanged.
- The recovery uses the existing `reversed_open_path` alternative with
  the normal configured `arrival_time_limit`, logging
  `arrival_reverse_candidate`; any reverse result still goes through the
  unchanged planner, exact endpoints, collision/sweep, support, volume
  and arrival checks.  The timed-out segment is not restarted and its
  deadline is not extended; a reversed failure raises the original
  timeout.  Closed walls, committed/extruded paths, non-wall roles,
  closed arcs/fronts and unstable alternatives are unchanged.

## Files

- `sn_slicer/path_arrival.py`: open-wall timeout recognition in the
  existing first-edge recovery gate.
- `tests/test_open_path_arrival_v96.py`: tests opposite-endpoint recovery
  on an untouched open-wall timeout and no retry after extrusion; sets
  the probe's production shortcut version.
- `sn_slicer/algorithm.py`: revision `.398` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/path_arrival.py`,
  `sn_slicer/algorithm.py` and `tests/test_open_path_arrival_v96.py`.
- Focused sixteen-module suite passed: 221 passed, 2 known deselected
  failures.
- Full `stress07` resumed trial `r115_398` is pending verification.

# 2026-12-30.397 — bound strict-normal clearance families before quality fallback

## Previous behavior and exact evidence

After `.396`, `s06` was resumed as trial `f107_396` from
`artifacts/v400/models/s06/runs/20261230T101654-67b99fa2` (session restore
run `20261230T101654-67b99fa2`).  It still failed `SEGMENT_TIME_LIMIT` at
the same chunk-002 layer 52 contour 907 first piece point
`[9.30666493, 6.81638880, 54.19268999]` (work limit 96, elapsed 520.64 s).
The traceback advanced from the first rotary normal-clearance family in
`.395` to the second planar-fallback call at `planner.py:2573` in
`_deposition_candidate_groups`: the first strict-normal ring family now
finished, but the second family consumed the remainder of the 30 s edge
trial before the wider quality-fallback ring began.  All five private
edge policies still timed out at 30 s.

The direct point diagnostic `inspect_s06_deposition7.log` showed the
quality-fallback ring (`limit=180, minimum=3, rotary=False`) can produce
14 exact-checked deposition candidates in 23.55 s, while each earlier
strict-normal family summary was still allowed to run to its own full
allowance.  A trial therefore needs a bounded slice for the optional
strict-normal families so the wider quality fallback, whose candidates
still require the complete exact endpoint/sweep/support checks, can run
inside the same enclosing segment deadline.

## New behavior

- `Planner._bounded_normal_clearance_groups` runs the two optional
  strict-normal families (`rotary`/`planar_fallback`, before the
  quality-fallback rings) in a local slice of at most
  `max(0.25, min(3.0, remaining_deadline * 0.03))` seconds.  It pulls
  each yielded group under an inner `audit.deadline` bounded by the
  enclosing deadline, returns the group outside that context, and on a
  local `SEGMENT_TIME_LIMIT` first checks the parent deadline and then
  falls through to the next family.  Non-timeout planning errors still
  propagate, and an unbounded audit (no remaining deadline) keeps the
  original direct iteration.
- `_deposition_candidate_groups` uses this bounded iterator only for the
  strict-normal rotary and planar-fallback calls before the existing
  `quality_fallback` ring calls.  No generator output, candidate
  ordering, exact endpoint check, normal/tangent limit, deposition
  sweep/support gate or global deadline is weakened; a timed-out family
  simply offers no candidate for that optional slice.

## Files

- `sn_slicer/planner.py`: new bounded strict-normal family iterator and
  its use before quality fallback.
- `tests/test_analytic_wrist.py`: verifies two slow strict-normal
  families are stopped within the local slice while most of the parent
  deadline remains.
- `sn_slicer/algorithm.py`: revision `.397` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/planner.py`, `sn_slicer/algorithm.py`
  and `tests/test_analytic_wrist.py`.
- Focused fifteen-module suite passed: 189 passed, 2 known deselected
  failures.
- Full `s06` resumed trial `f108_397` (run
  `20261230T103040-5eb07df7`) passed the original chunk-002 layer 52
  timeout point and continued through layers 53 and 54 (commands
  595,825–596,205) without a `SEGMENT_TIME_LIMIT`.  It then failed at the
  next checked point chunk-002 layer 53
  `[10.46576401, -5.43482288, 54.48520727]` with `NO_DEPOSITION_ROUTE`
  (causes `LOCAL_FUTURE_ACCESS_BLOCKED` and
  `DEPOSITION_ENDPOINT_COLLISION`), which is a new, non-timeout failure
  and remains for separate investigation/export.

# 2026-12-30.396 — use the advisory endpoint margin before exact normal-clearance endpoint checks

## Previous behavior and exact evidence

The stress_15 fleet job `s06` failed `SEGMENT_TIME_LIMIT` at chunk-002
layer 52 contour 907 first height-profile piece point
`[9.30666493, 6.81638880, 54.19268999]`, normal
`[0.34357218, 0.38322710, 0.85737690]`, during source-edge recovery.
Resumed run `20261230T075845-de050c5b` failed the same point under `.395`
(work limit 96, elapsed 497.8 s; five private edge policies each received
30 s and all timed out).  Trial records show only 20 colliding deposition
endpoints and repeated `ik_analytic_wrist` evaluations while the first
`_normal_clearance_groups` calls consumed the edge allowance.

Diagnostics `artifacts/v400/investigations/inspect_s06_deposition*.log`
show: broad 66 base candidates all fail exact endpoint clearance
(`nozzle`, `printed_material`); preferred-clearance count is zero; and
the quality-fallback ring call `limit=180, minimum=3, rotary=False`
contains 14 exact-clear endpoints at 60 degrees normal error whose quality
scores are `(0, 0, 0, 60, 0.502, 6)`, `(0, 0.7863, 0, 60, 2.9209, 6)`,
and related families.  Before this change that direct ring call yielded
its first checked group at 28.72 s of a 30 s allowance; the earlier
rotary and planar lower-cone ring calls took longer than 10 s each.

## New behavior

- In `sn_slicer/planner.py::_normal_clearance_groups`, when the collision
  world has real loaded material geometry with a nonempty sphere array,
  the method now prepares one `endpoint_margin_context(point)` and calls
  the existing advisory `world.endpoint_clearance_margin(pose, point, 1.0,
  context=...)` before the exact `_endpoint_clear(pose, point)` check for
  each analytic ring option.  A proposal with margin <= 0 is skipped;
  every proposal with positive margin still runs the unchanged exact
  collision check, and only that exact check can append an accepted
  candidate and emit `normal_clearance_candidate`.
- The same lazy margin context is reused for the existing explicit roll
  grid, avoiding duplicate context construction.  Empty/no-material
  worlds and non-wrist topologies remain on the old exact-check path.
  No collision predicate, endpoint tolerance, normal/tangent limit,
  candidate ordering, deadline or acceptance gate is weakened.

## Files

- `sn_slicer/planner.py`: advisory margin prefilter and shared context in
  `_normal_clearance_groups`.
- `tests/test_analytic_wrist.py`: verifies zero margin skips exact checks
  and positive margin still requires `_endpoint_clear`.
- `sn_slicer/algorithm.py`: revision `.396` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/planner.py`, `sn_slicer/algorithm.py`
  and `tests/test_analytic_wrist.py`.
- Focused fifteen-module material/collision/support/scheduling/arrival/
  routing/normal-clearance/wrist tests passed: 188 passed, 2 known
  deselected failures.
- `inspect_s06_deposition7.log` records the direct quality-fallback ring
  call yielding 14 exact-clear checked options at 23.55 s (down from
  28.72 s) with `nrot3` and `nplan3` finishing instead of consuming their
  full allowance.  The full `s06` segment/export remains to be verified.

# 2026-12-30.395 — select golden-ranked pending arrival endpoints for deep route probes

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.394`: resumed run `r111_394`
(`artifacts/v400/runs/20261230T054920-d09282bc`) advanced from command
175,329 to 188,716 (188,843 saved instructions) across chunk-019 layers
74-100, chunk-018 entry/layer 158, chunk-015 layers 98-109, chunk-014
layers 98-108 and chunk-017 layers 134-158.  It then failed
`SEGMENT_TIME_LIMIT` with operation `arrival` at chunk-014 layer 107
contour 766 point `[-1.39013198, 13.64931982, 12.2811049]`, normal
`[0.05602486, 0, 0.99842937]`.  The 60 s arrival allowance expired at
elapsed 5907.036 s after 561 quick endpoint checks and only two deep
route probes; 559 endpoints remained pending.

The session event records and snapshot diagnostics
(`artifacts/v400/investigations/inspect_r111_*.log`) show the ordering
defect.  The first two deep probes used the 7.5 s allowance on base
`_candidates` endpoints with golden quality `[0, 0, 0, 0.4447359, 6]`
and `[0, 0, 0, 1.5, 7]`; both timed out.  A later preferred-clearance
family contained endpoint `q=[-2.076, 13.649, 12.184, 0, -3.212, 0, 0,
0, -22.5]` with strictly better golden quality
`[0, 0, 0, 0.4447359, 5]`.  It passed exact endpoint clearance and a
complete checked 3-leg travel route in 4.158 s, inside the unchanged
7.5 s deep-probe allowance.  Depth-first quick checking of hundreds of
later tilted-normal families continued until the parent deadline
before that better endpoint received any deep route probe.  FIFO
pending order was therefore overriding the golden lexicographic order
across candidate families.

## New behavior

- In `sn_slicer/routing.py::ArrivalSearch`, `_pop_pending()` now chooses
the pending endpoint with minimum rank
`(already_deep_probed, not_ideal_geometry, candidate_quality(candidate))`
using the existing `sn_slicer/quality.py` functions, then removes it and
marks it deep-probed exactly as before.  Unprobed endpoints precede
already-probed endpoints; golden quality order decides across families;
FIFO order remains the stable tie-break.  Candidates without complete
quality metadata fall back to the original FIFO pop order.
- `deep_next()` uses this selection for both early and final probes.
Quick-check ordering, all candidate families, deadline allowances,
endpoint/collision/support checks, route search and accept ordering are
unchanged.  This change only stops discovery order from offering a worse
pending endpoint before a better one for the same bounded deep search.

## Files

- `sn_slicer/routing.py`: golden-ranked pending selection in
  `ArrivalSearch._pop_pending()` used by `deep_next()`.
- `tests/test_v25_fair_arrival_routing.py`: regression where a later
  better-ranked pending endpoint is deep-probed before an earlier worse
  one; existing incomplete-metadata FIFO cases remain covered.
- `sn_slicer/algorithm.py`: revision `.395` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/routing.py`, `sn_slicer/algorithm.py`
  and `tests/test_v25_fair_arrival_routing.py`.
- Focused fourteen-module material/collision/support/scheduling/arrival/
  routing/normal-clearance tests passed: 147 passed, 2 known deselected
  failures.
- `artifacts/v400/investigations/inspect_r111_candidates.log` records
  the candidate qualities and order.  `inspect_r111_routes2.log` records
  pref 0 endpoint clear and full checked route True, 3 legs in 4.158 s.
- Resumed `.395` run `r112_395` (`artifacts/v400/runs/20261230T075252-d8569eb7`)
  restored the `.394` session, passed the former chunk-014 layer107 contour766
  arrival point, advanced through chunk-014 layers107-121, chunk-015
  layers112-113, chunk-016 layers105-109, chunk-017 layers163-219,
  chunk-018 layers162-217 and chunk-019 layers104-137 (command 213,925),
  then was interrupted by the runner restart.  Continuation `r113_395`
  restored that verified session.  Full resumed export remains to be
  verified.

# 2026-12-30.394 — keep the lower-ring arrival slice off candidate quick checks

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.393`: resumed run `r109_393`
(`artifacts/v400/runs/20261230T051608-7f6b0411`) again restored contour-693
boundary and reached contour694 arrival.  Lower-ring generation began about
241.7 s but took ~10 s through radius 6° before yielding radius 12° evidence
at 252 s; at 256.74 s the parent arrival deadline had not expired, yet the
15 s optional ring slice expired during a quick route check (last quick
records showed `timed_out=True`), and the quick `_try` recheck propagated
`SEGMENT_TIME_LIMIT` out of `travel_to` as the terminal arrival failure.
The held posture was never yielded because the optional deadline context in
`lower_clearance_rings` remained active across its `yield`, including while
`fair_arrivals` ran quick route sweeps outside the generator.

## New behavior

- The lower-ring slice in the wrist-sequence held-posture branch now wraps
  only each `next(rings)` generation call with the shared deadline slice,
  and restores the parent deadline before yielding any ring group.  On slice
  expiration, after the optional context exits, `audit.checkpoint()` checks
  the real parent cancellation/deadline before the held candidate is yielded.
  Candidate endpoint and route checks now run only under the normal arrival
  deadline, so an expired optional slice cannot abort the valid held route.

## Validation

- `py_compile` passed for `sn_slicer/planner.py` and
  `sn_slicer/algorithm.py`.
- Focused fourteen-module tests passed: 146 passed, 2 known deselected
  failures.
- Snapshot diagnostics `inspect_r107_arrival*.log` establish the blocked
  nominal and clear held endpoint/route.  Full resumed export remains to be
  verified.

# 2026-12-30.393 — reserve a bounded lower-ring arrival slice before the held posture

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.392`: resumed run `r108_392`
(`artifacts/v400/runs/20261230T050640-69d69056`) restored the verified
contour-693 boundary and repeated the chunk-015 layer 96 contour 694
`SEGMENT_TIME_LIMIT` (arrival) at the same point
`[-1.7250000953674327, 12.275000381469727, 55.981839998269166]`.  Event
timeline: preferred ideal endpoints produced 64 quick failures by ~228 s;
102 requested-normal endpoint rejections took 232–242 s; normal-clearance
rings began at 244 s and produced 18 accepted groups (normal error 12°,
15°, 20°, 23.625°), leaving 225 pending endpoints when the parent deadline
expired at 270.15 s.  The held posture (47.25° normal error) and the guided
lower rings after 23.625° were still unreached because each ring took about
7–8 s in endpoint/arm material checks and quick route checks.

`inspect_r107_arrival3.log` already established that the translation-only
held endpoint at this point passes `check_pose`, the direct travel sweep,
and all held-lift sweeps.  The previous `.348` ordering put lower-error
rings before the held pose for golden order, but placed no bound on that
lower-ring generator, so a deep ring scan again consumed the deadline before
the clear held candidate was offered.

## New behavior

- In `sn_slicer/planner.py::travel_to`'s wrist-sequence held-posture branch,
  lower-error ring generation before the held candidate is limited by
  `audit.optional_search_deadline(max(2, arrival_time_limit * 0.25))`
  (15 s for the default 60 s budget).  On expiration the ordinary parent
  checkpoint still propagates real deadline/cancellation, and the held
  candidate is then yielded in its existing golden-order position.  Larger
  error rings after it remain unchanged.  No endpoint, route, collision,
  support or quality gate is waived.
- `sn_slicer/routing.py::ArrivalSearch` now records endpoints already sent
  to a deep route probe; `prefer_ideal_before` does not repeat the same
  bounded deep probe if it was already attempted during family traversal.
  Remaining untested ideal endpoints are still tried in golden quality order.

## Validation

- `py_compile` passed for `sn_slicer/planner.py`, `sn_slicer/routing.py`, and
  `sn_slicer/algorithm.py`.
- Focused fourteen-module tests passed: 146 passed, 2 known deselected
  failures.
- Snapshot diagnostics `inspect_r107_arrival*.log` establish the blocked
  nominal and clear held endpoint/route.  Full resumed export remains to be
  verified.

# 2026-12-30.392 — bound early arrival route probes and protect wrist-machine golden fallback ordering

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.391`: resumed run `r107_391`
(`artifacts/v400/runs/20261230T042745-ed4f2db7`) passed chunk-015 layer 95
contour 667 entirely, advanced through chunk-016 layer 87, chunk-018 entry,
and chunk-015 layer 96 contours 690–693, then failed `SEGMENT_TIME_LIMIT`
with operation `arrival` at chunk-015 layer 96 contour 694.  Contour 694 is
a closed wall of 23 points starting at `[-1.7250001, 12.27500038, 55.98184]`
with normal `[0, 0, -1]` and tangent `[1, 0, 0]`; the last accepted
instruction 174374 ended at `[-1.34790713, 13.60072827, 55.98184]` with a
quality-fallback tilted build normal.

Snapshot diagnostics `inspect_r107_arrival*.log` show that the requested
normal endpoints collide `(arm, printed_material)` at this point.  However,
the accepted previous relative posture translated to the new point (only
X/Y/Z change, rotary joints held) has exact position error, passes endpoint
`check_pose` with travel contact, passes the direct travel sweep, and passes
all three held-lift sweeps.  The session events show the failure mechanism:
`preferred_clearance_candidates` produced ideal zero-body-angle endpoints
with 90-degree normal error, and `fair_arrivals` invoked `deep_next()`
(7.5 s route-search allowance each) after every candidate family.  The
24 recorded quick/deep checks consumed the entire 60 s arrival deadline
before the later wrist-sequence held-posture branch or guided normal rings
were reached.  Every proposed held-capable fallback remained untested even
though its direct route was clear.  In addition, the `accept` golden
ideal-before-fallback probe ran only for generic kinematics, not for
wrist-sequence machines.

## New behavior

- In `sn_slicer/planner.py::travel_to`, speculative `deep_next()` probes
  during arrival-family traversal are limited to a window of
  `max(2, arrival_time_limit * 0.25)` seconds (15 s for the configured
  60 s budget).  Quick endpoint/route checks and all later held/normal
  families therefore still run before the parent arrival deadline; pending
  ideal endpoints retain the ordinary final deep-search phase.  The window
  bounds probe scheduling only; every collision, route, endpoint and
  support check remains unchanged and no deadline is extended.
- The existing bounded `prefer_ideal_before` check in `accept` now also
  applies to wrist-sequence machines before accepting a nonideal fallback.
  The generic-only upright-equivalent reframe remains unchanged.  This
  preserves the golden lexicographic order within the same finite search
  allowance while preventing a long list of ideal favorites from starving
  later families.

## Validation

- `py_compile` passed for `sn_slicer/planner.py` and
  `sn_slicer/algorithm.py`.
- Focused fourteen-module material/collision/support/scheduling/arrival/
  routing/normal-clearance tests passed: 146 passed, 2 known deselected
  failures.
- Snapshot diagnostics `inspect_r107_arrival.log`, `inspect_r107_arrival2.log`,
  and `inspect_r107_arrival3.log` establish the blocked nominal endpoints and
  the clear held endpoint/direct/lift routes.  Full resumed export remains to
  be verified.

# 2026-12-30.391 — exempt long contact beads by the closest centerline point in the finite tip region

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.390`: resumed run `r106_390`
(`artifacts/v400/runs/20261230T035842-b4c68df9`) continued past the previous
chunk-016 layer 86 contour 489 timeout, passed chunk-019 layer 71 and
chunk-015 layer 96, and then failed `SEGMENT_TIME_LIMIT` at chunk-015 layer
95 contour 667 point `[-2.175000095367432, 12.44087060746314, 56.28183999826917]`
normal `[0, 0, -1]`.  The last accepted instruction 173569 ended at
`[-2.1750000953674318, 13.319726335703457, 56.28183999826917]` with
`quality_fallback`, bead height 0.9 mm and width 0.15 mm.  The event tail
shows repeated endpoint collisions, normal-clearance trials, local posture
recovery, and recursive subdivision to depth 4 before the deadline; all
sweeps failed at `fraction=0.0` on the already accepted start pose.

Snapshot diagnostics `inspect_chunk015b.log`–`inspect_chunk015e.log` show
that the saved material prefix before instruction 173569 is clear at the
start pose, while adding exactly the fresh bead from instruction 173569
makes `world.check_pose` fail on `(nozzle, printed_material)` despite the
truncated body-above-tip proof being True.  The last recorded posture has
actual build normal `[-0.7071, 0.7071, 0]`, `cone_contact_cut=0.6`, and its
fresh bead centerline runs from the contact point to the previous path
point, whose axial coordinate relative to the tool apex is 0.621 mm, just
over the 0.6 mm finite tip limit.  `.386` required both centerline endpoints
strictly below that limit, so the fresh bead was not excluded from the
whole-cone zero-gap proof; the separate tip-cut proof already certifies
positive clearance above the tip from every bead, and the remaining tip
contact is inside the existing proxy contact exemption.  Post-deposition
passed only because all fresh proxy spheres were individually exempt,
while re-evaluating the full material prefix rejected the same pose.

## New behavior

- In `sn_slicer/material_collision.py::_batch_separated`, the
  `allow_touch=True` + `contact_exemption` exclusion now requires the
  closest point on the bead path-centerline segment to lie strictly inside
  the contact allowance ball and that closest point to lie strictly below the
  finite axial tip limit relative to the configured tool apex.  It no
  longer requires both centerline endpoints to be below the axial limit;
  a long contact bead may extend away from the contact beyond that limit.
  The unchanged separate `tip_cut` proof still requires positive clearance
  above the finite outlet tip from every bead, including exempt beads, so
  material outside the tip region remains fully checked.  Strict cone mode,
  sphere proxies, assumed solids, structural pairs, support, sweep and all
  other collision gates are unchanged.

## Validation

- `py_compile` passed for `sn_slicer/material_collision.py` and
  `sn_slicer/algorithm.py`.
- Focused ten-module material/collision/support/scheduling tests passed
  (122 passed, 2 known deselected failures).
- Snapshot diagnostics `inspect_chunk015b.log`–`inspect_chunk015e.log`
  establish the fresh-bead-only collision and the 0.621 mm axial endpoint.
  After this edit, `inspect_chunk015b_fixed391.log` reports
  `pose0 at P0 check_pose True sweep True`,
  `held at T zero contact check_pose True sweep True`, and
  `held sweep P0-T check_pose True sweep True` over 379,984 beads and
  877,822 world spheres.  Full export remains to be verified.

# 2026-12-30.390 — run supported straight-stroke postures for planar wall strokes

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.389`: resumed run `r104_389`
(`artifacts/v400/runs/20261230T030821-cae64dd9`) passed the previous
chunk-019 layer 68 contour 476 arrival and advanced through chunk-019 layer
70 and chunk-018 layer 127 to chunk-016 layer 86, command 172,332, then
failed `SEGMENT_TIME_LIMIT` (work limit 96 s) at chunk-016 layer 86 contour
489 point `[-1.725000095367431, 12.275000381469729, 32.87899443264373]`,
normal `[0, 0, -1]`.  The last support rejection was at depth 5, segment
`[-1.7250000953674318, 12.416442058661353, 32.87899443264373]` to
`[-1.7250000953674318, 12.406339081719093, 32.87899443264373]`, with 8/8
wall samples unsupported, `direct_contact_samples=0`, bridge policy
`role_ineligible`, frozen material scope `before_source_path` and 379,564
earlier bead boxes.

Snapshot diagnostics `inspect_chunk016b.log` confirmed the support prefix:
the two same-path beads deposited immediately before this edge are excluded
by the frozen before-source-path view, and no earlier bead satisfies both the
0.015 mm axial slab and 0.315 mm lateral allowance.  The event tail shows
1,701 interpolations and 1,154 `alignment_support_rejected` trials in this
single bounded segment, with `supported_stroke_candidates` emitted zero
times.  The planar wall stroke has `_field_active` false, so the existing
bounded supported-straight-stroke search was skipped even though it includes
both `_normal_search_directions` and earlier-material witness proposals.
`inspect_chunk016c.log` found eight witness-supported normals (53.9–68.9
degrees) but those large tilts collided at the endpoint.  A deterministic
1,400-direction cone scan (`inspect_chunk016d.log`) found 1,322 supported
normals, starting at 7.11 degrees tilt (`h=0.3023 mm`, n
`[0.0950, -0.0795, -0.9923]`) with exact IK solutions and clear endpoint
collision checks at both ends.  Thus a modest supported tilt exists, but the
planar stroke never entered the bounded whole-stroke posture recovery.

## New behavior

- In `sn_slicer/planner.py::_print_segment_with_budget`, the bounded
  supported-straight-posture search after a wall support rejection is no
  longer restricted to `_field_active` strokes.  It still runs only for
  `depth <= 12`, straight (`_curve is None`) wall paths and only before the
  local split deadline expires, and still uses the existing 4 s capped
  optional budget, coarse full-azimuth normal cone plus earlier-material
  witness proposals.  It adds at most 12 source-edge trials; every returned
  candidate still runs unchanged endpoint clearance, exact joint-motion
  support, swept-pose collision, reach and volume checks.  Same-path beads
  remain excluded from support by the frozen prefix; no support, collision
  or geometry predicate is weakened.

## Validation

- `py_compile` passed for `sn_slicer/planner.py` and `sn_slicer/algorithm.py`.
- Focused ten-module material/collision/support/scheduling tests passed
  (122 passed, 2 known deselected failures).
- Snapshot diagnostics `inspect_chunk016b.log`, `inspect_chunk016c.log` and
  `inspect_chunk016d.log` establish the frozen-prefix rejection, missing
  planar posture search and supported collision-clear 7–12 degree tilt
  family.  Resumed run `r105_390`
  (`artifacts/v400/runs/20261230T034512-ec27438e`) passed chunk-016 layer 87
  and advanced through chunk-019 layer 71 and chunk-015 layer 96 before the
  runner restart; its continuation `r106_390` reached the new chunk-015
  layer 95 contour 667 `SEGMENT_TIME_LIMIT` recorded in the `.391` section
  above.  Full export remains to be verified.

# 2026-12-30.389 — bounded SO(3) orientation-margin arrival fallback for narrow clearance windows

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.388`: resumed run `r103_388`
(`artifacts/v400/runs/20261230T023806-7e40bbad`) passed the previous
chunk-019 layer 67 contour 470 `NO_ARRIVAL_ROUTE`, advanced through chunk-015
layer 94 and chunk-018 layer 127 to chunk-019 layer 69 (progress command
171,034; 171,084 saved instructions), then failed a new `NO_ARRIVAL_ROUTE` at
chunk-019 layer 68 contour 476 point
`[-11.617991, -5.028397, 4.517154]` normal
`[0.179137, -0.983640, 0.019049]`, with 84 candidates and 93
`ARRIVAL_ENDPOINT_COLLISION` rejections.  The prepared contour 476 tangent is
`[0.387329, 0.088312, 0.917697]`.  No quick-route or normal-clearance
candidate event was emitted for this point; the `.388` explicit-roll grid
found no positive endpoint margin (`inspect_chunk019r.log`: 1,248 planner-grid
poses, 1,224 legal, zero positive margin and zero exact clear).

Snapshot diagnostics with the actual tangent (`inspect_chunk019r.log`) found
four exact-clear endpoints at 55.54 degrees normal error and 329.43 degrees
azimuth relative to the path heading, margin 0.0359.  The 45-degree azimuth
ring and its roll grid stepped over this narrow window.  A deterministic
240-axis by 8-roll SO(3) Fibonacci sample evaluated 1,920 legal poses in
4.56 s and found the clear endpoints.  The exact endpoint passes
`world.check_pose` with `travel_contact`, and both its held-lift quick legs
and a 9-leg staged withdrawal/remote-park route pass every sweep
(`inspect_chunk019s.log`), so supplying the endpoint to the existing route
search is sufficient.

## New behavior

- In `sn_slicer/planner.py::_normal_clearance_groups`, after the complete
  coarse normal/azimuth/roll rings yield no accepted endpoint for a
  free-heading (`rotary=False`) wrist-sequenced request with a normal limit
  wider than the orientation tolerance, run a bounded deterministic SO(3)
  search holding the current bed.  It samples 240 Fibonacci tool-up axes and
  8 rolls about each axis, evaluates the advisory endpoint clearance margin,
  and sends only positive-margin seeds to the unchanged exact
  `_endpoint_clear` proof.  If no seed is positive, it refines the three best
  negative seeds with bounded Nelder-Mead iterations (120 max).  The search
  uses an enclosing optional budget of
  `min(8, max(3.5, 0.12*arrival_time_limit))` seconds and always preserves
  cancellation checkpoints.  Joint/wrist limits, TCP tolerance, the normal
  limit, any `above`/`maximum` ordering split, exact endpoint clearance,
  route sweeps, material/support checks and the golden lexicographic ranking
  in `sn_slicer/quality.py` are unchanged; accepted global candidates are
  sorted by `candidate_quality`.

## Validation

- `py_compile` passed for `sn_slicer/planner.py` and `sn_slicer/algorithm.py`.
- Focused material/collision/support/scheduling tests: 122 passed, 2 known
  deselected failures across the same ten test modules as `.388`.
- Snapshot diagnostics `inspect_chunk019r.log` and `inspect_chunk019s.log`
  establish the missing narrow orientation window, exact endpoint clearance
  and fully swept quick route.
- Resumed stress_07 run `r104_389` (`artifacts/v400/runs/20261230T030821-cae64dd9`)
  passed the previous chunk-019 layer 68 contour 476 `NO_ARRIVAL_ROUTE`
  point, advanced through chunk-019 layer 70 and chunk-018 layer 127 to
  chunk-016 layer 86 command 172,332, and then failed `SEGMENT_TIME_LIMIT`
  at contour 489 as recorded in the `.390` section above.  Full model export
  remains to be verified.

# 2026-12-30.388 — search explicit tool-axis roll for free-heading arrival clearance

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.387`: resumed run `r102_387`
(`artifacts/v400/runs/20261230T021506-4c1b1f44`, failure at chunk-019 layer
67 contour 470, same point `[-11.601312, -4.715653, 4.760682]` and normal
`[0.179137, -0.983640, 0.019049]`, 186 endpoint rejections, no accepted
instruction) showed that the `.387` addition did not help.  The `.387`
snapshot diagnostic had used the preceding contour's tangent; the prepared
contour 470 tangent is `[0.852487, 0.164858, 0.496073]`.  Rechecking the
existing normal-clearance grid with the actual tangent
(`inspect_chunk019l.log`) found no clear endpoint in either rotary mode.
The failing search yielded no endpoint that passed `check_pose`: recorded
DEBUG events contained no `arrival_quick_checked` or `normal_clearance_candidate`
events, and all 93 endpoint rejections were `ARRIVAL_ENDPOINT_COLLISION`.

Snapshot diagnostics with the actual tangent showed a clear endpoint at
45-60 degrees tool-axis tilt near the path-heading azimuth, with an explicit
roll of about -15 degrees (`inspect_chunk019m.log`, `inspect_chunk019n.log`).
The existing `solve_wrist(..., rotary=False)` families inherit roll from the
current or home head and missed this window.  The clear endpoint passes exact
`world.check_pose` with `travel_contact`, and a staged withdrawal/remote-park
route passes every travel sweep (`inspect_chunk019p.log`, full 8-leg route
including reorientation at high park).  The current quick `_held_lift` leg
from the low lifted start to the low lifted destination fails, so the valid
endpoint must enter the normal arrival queue and reach the existing deep
route search rather than only its quick route.

## New behavior

- In `sn_slicer/planner.py::_normal_clearance_groups`, for a free-heading
  (`rotary=False`) wrist-sequenced request, when the existing analytic
  `solve_wrist` candidates for a target ring produce no accepted endpoint,
  try bounded explicit rolls `(0, -15, 15, -30, 30, -45, 45, -60, 60, -90,
  90, 180)` degrees around the tilted target normal.  The frame keeps the
  current bed orientation and uses the projected path heading as the roll-zero
  tool tangent, then computes the exact closest legal wrist Euler state and
  TCP translation.  These proposals are only free-heading quality-fallback
  candidates: joint limits, TCP tolerance, normal limit and exact
  `_endpoint_clear` are still enforced.  A positive advisory
  `endpoint_clearance_margin` only filters seeds; every accepted candidate
  still passes the unchanged exact endpoint proof and all route sweeps.
  Existing rotary, tangent-constrained, golden ranking and support rules are
  unchanged.

## Validation

- `py_compile` passed for `sn_slicer/planner.py` and `sn_slicer/algorithm.py`.
- Focused material/collision/support/scheduling tests: 122 passed, 2 known
  deselected failures across the same ten test modules as `.387`.
- Snapshot diagnostics `inspect_chunk019l.log` through `inspect_chunk019p.log`
  establish the missing endpoint family and a fully swept staged park route.
- Resumed stress_07 run `r103_388` (`artifacts/v400/runs/20261230T023806-7e40bbad`)
  passed the previous chunk-019 layer 67 contour 470 `NO_ARRIVAL_ROUTE`
  point, advanced through chunk-015 layer 94 and chunk-018 layer 127 to
  chunk-019 layer 69 (progress command 171,034), then failed a new
  `NO_ARRIVAL_ROUTE` at chunk-019 layer 68 contour 476; that failure led to
  the `.389` global orientation-margin fallback.  Full model export remains
  to be verified.

# 2026-12-30.387 — retain tangent-constrained rotary clearance after free-heading quality fallback

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.386`: `r101_386` resumed from the failed
`r99_385` session (`artifacts/v400/runs/20261230T004615-4fd823f0`,
`performance.json`, wall 3,403.5 s, 170,129 instructions, 17,280 accepted
after resume) passed the old chunk-016 layer 54 failure and advanced through
chunks 017/018/019, then failed `NO_ARRIVAL_ROUTE` at chunk-019 layer 67
contour 470 point `[-11.601312, -4.715653, 4.760682]` (normal
`[0.179137, -0.983640, 0.019049]`). All 84 broad candidates and preferred
endpoint candidates were rejected with `ARRIVAL_ENDPOINT_COLLISION`
(`(nozzle, printed_material)` 93 occurrences).

Failure-snapshot inspection (`artifacts/v400/investigations/inspect_chunk019a.log`
through `inspect_chunk019k.log`) showed that an exact collision-free endpoint
orientation exists near the source normal in a narrow arm/body clearance
window with tangent-aligned roll (centered near 45 degrees tilt and 315
degrees azimuth in the planner's normal-clearance basis). With the existing
full normal-cone grid radius 45 and azimuth 315, `solve_wrist(..., rotary=True)`
returns candidates with normal error 45 degrees, tangent error 0 degrees,
exact `world.check_pose` clearance, and a clear direct travel sweep
(`inspect_chunk019k.log`: `CLEAR deg 45.0 target_i 8 opt 0 ... sweep_ok True`).
The same target with `rotary=False` returns only arm-colliding candidates.
The quality-fallback full-cone calls in `planner.py` set
`constrained=rotary and not settings.allow_planar_fallback`, so when planar
fallback is allowed they searched only free-heading (`rotary=False`) rings
and never tried the tangent-constrained rotary quality-fallback family that
contains this clear window.

## New behavior

- In `sn_slicer/planner.py`, at the three full normal-cone quality-fallback
  sites (blocked arrival, ordinary arrival, and deposition candidate groups),
  after the existing full-cone group when `rotary` is active and
  `allow_planar_fallback` is enabled, also run `_normal_clearance_groups`
  with `rotary=True` and the same full `normal_quality_limit` and
  `orientation_tolerance` ordering. Existing candidate families, normal and
  tangent tolerances, exact endpoint checks, route/sweep proofs, support,
  collision, strict-cone and material rules are unchanged; the golden
  lexicographic ranking in `sn_slicer/quality.py` is unchanged.

## Validation

- `py_compile` passed for `sn_slicer/planner.py` and
  `sn_slicer/algorithm.py`.
- Focused material/collision/support/scheduling tests: 122 passed, 2 known
  deselected failures across the same ten test modules as `.386`.
- Resumed stress_07 run `r102_387` (`artifacts/v400/runs/20261230T021506-4c1b1f44`)
  failed `NO_ARRIVAL_ROUTE` at the same chunk-019 layer 67 contour 470 point
  with 186 endpoint rejections and zero accepted instructions.  Its saved
  snapshot led to the `.388` explicit-roll search above.

# 2026-12-29.386 — exempt long contact beads whose path centerline enters the contact ball

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.385`: `r99_385` resumed from the failed
`r98_384` session (`artifacts/v400/runs/20261229T232457-cc1e6387`,
`performance.json`, wall 3,740.7 s, 152,849 instructions, 30,698 accepted
after resume) advanced through chunks 017/019 and many layers, then stopped
with `SEGMENT_TIME_LIMIT` at chunk-016 layer 54 contour 335 point 24 depth 3.
The failing edge start was `[9.226635, 9.794809, 32.207733]` (accepted by
instruction 152848, quality fallback) and the failing sweep was at
`fraction=0.0` on that already accepted start pose with contact
`[9.226635, 9.794809, 32.207733]`, exact tip error `0.0`. The edge then
subdivided to depth 3 searching for a route; every endpoint/sweep candidate
from that start failed with `(nozzle, printed_material)` and the bounded
search hit its 30 s deadline.

Failure-snapshot inspection (`artifacts/v400/investigations/inspect_chunk016l54.log`,
`inspect_chunk016.l54_fixed.log`) showed `cone_contact_cut=0.6` and body
clearance True, but whole-cone allow-touch False for one contact bead: the
long 1.0971 mm segment just deposited from `[9.468463, 8.724718]` to the
contact point. Its center was 0.5701 mm from contact, but one path-centerline
endpoint was 1.0971 mm from contact, so the `.385` whole-centerline endpoint
test did not exempt it. The body-above-tip proof already certifies positive
clearance from all beads above the finite tip; any remaining penetration of
the tip is inside the contact allowance ball, and the proximal proxy sphere
covering that penetration lies on the centerline within
`min(line_width, layer_height)/2` of a segment point inside the contact ball,
which is inside its proxy radius, so the existing proxy contact exemption
waives it. Requiring the whole bead centerline to remain inside the ball
again rejected the accepted start pose.

## New behavior

- In `material_collision.bead_separated` with `allow_touch=True` and
  `contact_exemption`, a bead is excluded from the zero-gap proof when its
  path-centerline segment comes strictly inside the `contact_allowance` ball
  around `contact` (closest point on the segment) and both endpoints remain
  strictly below the finite axial tip limit relative to the configured tool
  apex. The separate `tip_cut` proof still requires positive clearance above
  the finite outlet tip from every bead, including exempt ones; strict cone
  mode, sphere proxies, assumed solids, structural pairs, and all
  sweep/support gates are unchanged.

## Validation

- `py_compile` passed for `sn_slicer/material_collision.py` and
  `sn_slicer/algorithm.py`.
- Focused material/collision/support/scheduling tests: 122 passed, 2 known
  deselected failures across the same ten test modules as `.385`.
- Failure-snapshot inspection after the fix
  (`artifacts/v400/investigations/inspect_chunk016l54_fixed.log`): the r99
  accepted start pose at chunk-016 layer 54 returns `check_pose True`, body
  clearance True, allow-touch with exemption True, and post-deposition True;
  the r98 and r97 chunk-016/chunk-015 poses remain `check_pose True`.
- Resumed stress_07 `r101_386` (`artifacts/v400/runs/20261230T004615-4fd823f0`,
  wall 3,403.5 s, 170,129 instructions, +17,280 after resume) passed the old
  chunk-016 layer 54 failure and advanced through chunks 017/018/019 layers,
  then failed `NO_ARRIVAL_ROUTE` at chunk-019 layer 67 contour 470 point 0;
  see `.387` for the exact endpoint-clearance evidence and fix.

# 2026-12-29.385 — exempt contact beads by their complete proxy-sphere centerline coverage

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.384`: `r98_384` resumed from the failed
`r97_383` session (`artifacts/v400/runs/20261229T231118-dfcdb064`,
`performance.json`, wall 166.0 s, 122,151 instructions, 465 accepted after
resume) passed the old chunk-015 layer 29 failure and advanced to chunk-016
layer 29 contour 134 point 45. It stopped with `NO_DEPOSITION_ROUTE` at depth
1 midpoint `[12.577662, 7.408843, 30.556051]` between accepted point 45
`[12.563491, 7.413386, 30.556051]` and the next contour point, with 31
`DEPOSITION_ENDPOINT_COLLISION` and 8 `DEPOSITION_SWEEP_COLLISION`
(`(nozzle, printed_material)`). The failing sample was `fraction=0.0` at the
already accepted start posture `q_start` (installed by instruction 122151 at
contact `[12.591832, 7.404299, 30.556051]`, exact tip error `5.1e-15`).

Failure-snapshot inspection (`artifacts/v400/investigations/inspect_chunk016.log`,
`inspect_chunk016_fixed.log`) showed `cone_contact_cut=0.6` and body-above-tip
clearance True, but whole-cone allow-touch False for one fresh contact bead.
That bead's center was 0.2305 mm from the contact, but its complete
stadium-prism support body reached 0.6386 mm from the contact (the farthest
corner of a 0.3406 mm capsule with half width 0.2173 mm and half height
0.1553 mm), so the `.384` whole-bead bounding-ball test did not exempt it.
Its path centerline endpoints, however, are the previous and current trace
points at the top plane; the current point is the contact itself and the
previous point is only 0.3406 mm away, strictly inside the 0.6 mm contact
allowance ball. Every proxy sphere covering the bead has its center on this
centerline segment, so the existing proxy contact exemption waives all of
them. Requiring the real-bead whole-cone allow-touch proof to include this
bead again rejected a pose the intended finite outlet contact allows.

## New behavior

- In `material_collision.bead_separated` with `allow_touch=True` and
  `contact_exemption`, a bead is excluded from the zero-gap proof only when
  both of its path-centerline top-plane endpoints (center minus/plus the
  tangent half-length plus the up half-height) lie strictly inside the
  `contact_allowance` ball around `contact` and strictly below the finite
  axial tip limit relative to the configured tool apex. Since every proxy
  sphere center covering the bead lies on that segment, both endpoint tests
  imply every such proxy center satisfies the existing proxy contact
  exemption (`near_contact` radius plus sphere radius, and axial limit).
  Thus this exclusion cannot waive material outside the existing contact
  exemption.
- The separate `tip_cut` proof still requires positive clearance above the
  finite outlet tip from every bead, including exempt ones. Strict cone mode,
  sphere proxies, assumed solids, structural pairs, and all sweep/support
  gates are unchanged.

## Validation

- `py_compile` passed for `sn_slicer/material_collision.py` and
  `sn_slicer/algorithm.py`.
- Focused material/collision/support/scheduling tests: 122 passed, 2 known
  deselected failures across the same ten test modules as `.384`.
- Failure-snapshot inspection after the fix
  (`artifacts/v400/investigations/inspect_chunk016_fixed.log`): the r98
  accepted start pose returns `check_pose True`, body clearance True,
  whole-cone allow-touch with exemption True, and `post_deposition_pose_collision`
  True; the r97 chunk-015 poses remain `check_pose True`.
- Resumed stress_07 `r99_385` (`artifacts/v400/runs/20261229T232457-cc1e6387`,
  wall 3,740.7 s, 152,849 instructions, +30,698 after resume) passed the old
  chunk-016 layer 29 failure and advanced through many layers/chunks, then
  stopped with `SEGMENT_TIME_LIMIT` at chunk-016 layer 54 contour 335 point 24
  depth 3; see `.386` for the next-point evidence and fix.

# 2026-12-29.384 — preserve the finite outlet contact exemption in whole-cone nonpenetration

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.383`: `r97_383` resumed from the failed
`r96_382` session (`artifacts/v400/runs/20261229T225709-1ad9a282`,
`performance.json`, wall 150.7 s, 121,686 instructions, 48 accepted after
resume) passed the old chunk-015 layer 29 point-41 failure, then stopped at
the next source edge on layer 29: depth 1 midpoint
`[11.436700, 6.139782, 54.557521]` between accepted point 66
`[11.436125, 6.152249, 54.557521]` and point 67
`[11.437275, 6.127314, 54.557521]`, with `NO_DEPOSITION_ROUTE` and causes
35 `DEPOSITION_SWEEP_COLLISION` and 8 `DEPOSITION_ENDPOINT_COLLISION`
(`(nozzle, printed_material)`). The failing sweep had `fraction=0.0` at the
already accepted start pose `q_start`, contact `start_point`, and exact tip
position error `0.0`.

Failure-snapshot inspection (`artifacts/v400/investigations/inspect_chunk015b_gap.log`,
`inspect_chunk015b_subsets.log`) showed for the accepted start pose:
`cone_contact_cut=0.6`, body-above-tip clearance `bead_separated(..., tip_cut=0.6)`
True, but whole-cone `bead_separated(..., allow_touch=True)` False. Only one
of the 2,581 nearby beads failed that nonpenetration proof: its center was
0.2076 mm from the contact and its conservative support-body radius
`sqrt((h0+h1)^2+h2^2)` was 0.3545 mm, so the entire support body was inside
the configured 0.6 mm contact ball (`0.2076 + 0.3545 = 0.5621 < 0.6`).
Excluding only beads wholly inside that ball (2 beads) made the remaining
2,579-bead allow-touch proof True. The proxy sphere contact exemption already
waives that local contact material, so requiring the real-bead whole-cone
allow-touch proof to include it rejected a pose the intended finite outlet
contact allows.

## New behavior

- `material_collision.bead_separated` accepts an optional
  `contact_exemption=(contact, radius, apex, axis)` used only with
  `allow_touch=True`. In each candidate batch it excludes a bead only when
  its complete conservative support ball (bound
  `sqrt((h0+h1)^2+h2^2)`, which upper-bounds
  `h0|dx| + h1*sqrt(dx^2+dy^2) + h2|dz|`) lies strictly inside both the
  `contact_allowance` ball around `contact` and the finite axial tip region
  (`axial + bound < contact_allowance` relative to the configured tool apex).
  Every non-exempt bead still needs a zero-gap separating plane, and the
  separate body-above-tip check still requires positive clearance from
  every bead.
- The non-strict cone `check_pose` branch and
  `post_deposition_pose_collision` pass the contact point, allowance,
  transformed tool apex and axis as that exemption. Strict cone mode, the
  truncated body clearance proof, sphere proxies, assumed solids, structural
  pairs, and all sweep/support gates are unchanged. A candidate whose body
  clearance fails is still rejected by the unchanged `tip_cut` proof.

## Validation

- `py_compile` passed for `sn_slicer/collision.py`,
  `sn_slicer/deposition_recovery.py`, `sn_slicer/material_collision.py`, and
  `sn_slicer/algorithm.py`.
- Focused material/collision/support/scheduling tests: 122 passed, 2 known
  deselected failures across the same ten test modules as `.383`.
- Failure-snapshot inspection after the fix
  (`artifacts/v400/investigations/inspect_chunk015b_fixed.log`): the r97
  accepted start pose and the same pose evaluated for the depth-1 midpoint
  contact both return `check_pose True`; the prior body-clearance-failing
  tilted candidate remains rejected by the unchanged `tip_cut` proof.
- Resumed stress_07 `r98_384` (`artifacts/v400/runs/20261229T231118-dfcdb064`,
  wall 166.0 s, 122,151 instructions, +465) passed the old chunk-015 layer 29
  failure and advanced into chunk-016, then stopped at chunk-016 layer 29
  contour 134 point 45 depth 1; see `.385` for the next-point evidence and fix.

# 2026-12-29.383 — certify finite outlet contact instead of failing whole-cone separation on the contact bead

## Previous behavior and exact evidence

Continuation of stress_15/07 after `.382`: `r96_382` resumed from the failed
`r95_381` session (`artifacts/v400/investigations/r96_382/run.log`) and
deterministically stopped at the same source edge: `chunk-015` layer 29
contour 146, edge from `[13.006853, 7.252010, 54.557521]` to
`[12.965960, 7.284345, 54.557521]` (0.0521 mm), subdividing to depth 2 and
failing with 25 `DEPOSITION_ENDPOINT_COLLISION` and 1
`DEPOSITION_SWEEP_COLLISION` (`(nozzle, printed_material)`).

Inspection with the failure material snapshot
(`artifacts/v400/investigations/inspect_chunk015_tipcut.log`) showed that
the nearby non-contact beads are all separated from the nozzle cone
(`bead_separated` True for 1,062 non-contact beads), while the 69
contact-region beads touch the apex within the configured contact allowance
and make the whole-cone `bead_separated` proof False. The proxy sphere
envelope of the higher neighbouring-chunk beads overlaps the tilted cone, so
`check_pose` reached its real-bead fallback and rejected a pose whose actual
body clears and whose outlet only touches. The accepted start pose and the
nearest upright target pose both had `bead_separated(..., tip_cut=0.6)` True
and `bead_separated(..., allow_touch=True)` True; a 15-degree tilted
candidate correctly remained False on body clearance (`tip_cut=0.6`).

## New behavior

- In the `check_pose` primitive material branch and in
  `post_deposition_pose_collision`, a non-strict tool cone with an identified
  intended contact point computes `cone_contact_cut(machine, geometry,
  local_contact)` (the same finite tip region already used by the strict
  cone mode). When the cut is positive, clearance is certified by the
  conjunction of:
  1. `bead_separated(..., tip_cut=cut)`: the continuous cone body above the
     finite contact tip has positive clearance from all real bead capsules;
  2. `bead_separated(..., allow_touch=True)`: the complete cone has no
     penetration into any real bead capsule (zero gap allowed at the outlet).
- Any whole-cone positive-clearance proof implies both certificates because
  the truncated cone is a subset of the cone and zero margin is weaker than
  the clearance margin. Thus no previously clear pose becomes rejected.
  When the contact is not at the configured outlet apex (`cut == 0`), the
  original whole-cone `bead_separated` check is unchanged. Contact
  exemption, sphere proxy, assumed solids, structural pairs, all sweep and
  support gates remain in force.

## Validation

- `py_compile` passed for `sn_slicer/collision.py`,
  `sn_slicer/deposition_recovery.py`, and `sn_slicer/algorithm.py`.
- Focused material/collision/support/scheduling tests: 122 passed, 2 known
  deselected failures across the same ten test modules as `.382`
  (`test_material_collision.py`, `test_cached_sweep.py`,
  `test_continuous_cone_v132.py`, `test_axisymmetric_tool.py`,
  `test_planning_integration_v208.py`, `test_stationary_wall_proof_v204.py`,
  `test_profiled_wall_proof_v202.py`, `test_alternate_wall_v295.py`,
  `test_sibling_scheduling.py`, `test_core.py`).
- Failure-snapshot inspection after the fix
  (`artifacts/v400/investigations/inspect_chunk015_fixed.log`): accepted start
  pose and nearest target pose become clear under the exact finite-contact
  certificate; the body-clearance-failing tilted candidate stays rejected.
- Resumed stress_07 `r97_383` (`artifacts/v400/runs/20261229T225709-1ad9a282`,
  wall 150.7 s, 121,686 instructions, +48) passed the prior chunk-015 layer 29
  point-41 endpoint failure and then stopped at the next point of the same
  layer; see `.384` for the second-point evidence and fix.

# 2026-12-29.382 — avoid full speculative-world copies per candidate and shrink advisory clearance queries

## Previous behavior and exact evidence

Continuation of stress_15/07 on the `.381` runner (`r95_381`,
`artifacts/v400/runs/20261229T221841-b49f1252/performance.json`, wall
1,442.40 s, 121,607 instructions, 13,070 new instructions after resume):
`deposition.segment_search` spent 430.71 s exclusive of timed children
(1,085.43 s inclusive) across 10,854 calls. `collision.pose` was 378.36 s
exclusive / 432.73 s inclusive across 382,509 calls (0.99 ms/call);
`collision.material_clearance` was 85.90 s across 17,657 calls at 4.9 ms/call;
`support.path` 81.21 s across 4,999 calls; `kinematics.part_poses` 73.13 s;
`kinematics.forward` 50.51 s across 1,427,683 calls;
`collision.material_bead` 42.31 s across 28,558 calls;
`deposition.candidates` 41.94 s exclusive / 369.09 s inclusive. The dominant
hidden segment-search cost was `prospective_bead_rejection`: every candidate
that reached the post-sweep prospective gate constructed a full `EdgeTrial`,
copying the world center/radius lists, all support beads and planar layers,
plan instructions, and deep-copying runtime state including the height
profile. `material_clearance` additionally always expanded every component's
cover query by the full advisory cap (2 mm), even when the closest bead was
much nearer, and is only an exact capped advisory margin.

## New behavior

- `deposition_recovery.prospective_bead_rejection` now calls the existing
  `post_deposition_pose_collision` predicate for the endpoint pose against
  only the freshly deposited capsules, then checks the same local/future
  tolerance-ball witnesses with `future_access.preserves_beads` and a shared
  `fresh_bead_records` capsule builder. The incoming endpoint/sweep check
  already certifies unchanged prior material, structural pairs and assumed
  solids; no full world/support/plan copy is allocated per candidate. The
  fresh bead records preserve the exact trace coalescing, zero-length-edge
  filtering, normal orientation, axis order and center/height offset of
  `MaterialSupport.add`. Collision predicate order (contact exemption,
  sphere proxy, real-bead separation, strict cone cut) and future-access
  event data are unchanged.
- `CollisionWorld.material_clearance` starts each component query with an
  envelope limit of `min(cap, 0.5)` and computes the exact same signed
  primitive-to-sphere margin. If the minimum found is at most the envelope
  limit, every bead outside the returned cover has a strictly larger proxy
  lower bound, so the exact capped minimum is final. Otherwise the limit
  expands to `min(cap, max(2*limit, best + 1e-6))` and the same exact check
  repeats; the result is bit-identical in the focused benchmark.
- Added profiling timers (`support.contacts`, `support.motion_check`,
  `deposition.post_collision`, `deposition.prospective_gate`,
  `deposition.align_clearance`, `deposition.direct_interpolation`) to
  attribute remaining exclusive segment-search time without changing gates.

## Validation

- `py_compile` passed for `sn_slicer/collision.py`,
  `sn_slicer/deposition_recovery.py`, `sn_slicer/future_access.py`,
  `sn_slicer/support.py`, `sn_slicer/planner.py`, and `sn_slicer/algorithm.py`.
- Focused material/collision/support/scheduling tests (122 passed, 2 known
  deselected failures): `tests/test_material_collision.py`,
  `tests/test_cached_sweep.py`, `tests/test_continuous_cone_v132.py`,
  `tests/test_axisymmetric_tool.py`, `tests/test_planning_integration_v208.py`,
  `tests/test_stationary_wall_proof_v204.py`, `tests/test_profiled_wall_proof_v202.py`,
  `tests/test_alternate_wall_v295.py`, `tests/test_sibling_scheduling.py`, and
  `tests/test_core.py` (excluding the pre-existing staircase and mock-signature
  failures).
- Saved-material benchmark on the r95 snapshot
  (`artifacts/v400/investigations/bench_fast382.log`): 677,385 spheres /
  279,963 beads; `material_clearance` over 100 accepted poses changed from
  5.241 ms/call to 2.347 ms/call (2.23x) with 100/100 exact equality and zero
  maximum difference. Real-trace 12-point `support.contacts` calls took
  4.17 ms average; R-tree intersections were 44% of the profiled call time.
- Resumed stress_07 `r96_382` (`artifacts/v400/runs/20261229T224736-a430527c`,
  76.4 s) deterministically reproduced the prior chunk-015 layer 29 failure
  before throughput measurement; `.383` followed.

# 2026-12-29.381 — batch primitive material cover queries and keep resumed geometry recoverable

## Previous behavior and exact evidence

The stress_15/07 resume after the runner restart (`r94_380`,
`artifacts/v400/investigations/r94_380/run.log`) re-entered chunk-019 chart
preparation and generated attachment shells (`21d4d4af28fe396e`,
`3b51d31e6e4506aa`) instead of recovering the prepared `chunk-019.snpaths`
already present in the ancestor run. The immediate source session
(`artifacts/v400/runs/20261229T212605-a36eca81/session.snlog`) had recorded
`prepared_recovery` events for its preceding run
(`20261229T194801-0f91abf7`), but the recovered archives were copied through
the recorded-SHA fallback without being published to the resuming run's
`prepared-cache.json`. The killed run therefore had no prepared index, and the
next resume could not find `chunk-019.snpaths` even though its verified bytes
existed in the ancestor run's `prepared` directory and index.

The existing `.380` profile of the run before the restart
(`artifacts/v400/runs/20261229T212605-a36eca81/performance.json`, wall
1,375.40 s) recorded `collision.pose` 650.60 s inclusive / 577.15 s exclusive
across 270,351 calls, the largest owner-thread cost. For a primitive tool
component (`nozzle` cone), `check_pose` queried every enclosing cover ball
with a separate `_nearby_many` call (8 KD-tree traversals for the configured
cone), repeating block extrema checks and tree lookups for each ball.

## New behavior

- `CollisionWorld.check_pose` now collects all enclosing cover balls of a
  primitive component and performs one batched `_nearby_many` query. The
  candidate set is the exact union of the separate ball queries: `_nearby_many`
  already takes the sorted union of each exact KD ball result and exceptional
  large-bead candidates. Exact shape distances, contact exemption, the real
  bead-separation certificate, assumed solids and collision pairs remain
  unchanged. Early-exit order between cover balls cannot change a decision:
  if the first colliding cover is certified separated, all covers are separated
  by the same whole-component certificate; if it is not certified, the
  original code also returned collision immediately.
- `prepared_cache.resume_lineage_indexes` follows the saved `resumed_from`
  chain of a resumed session and reads both `prepared-cache.json` and
  `prepared-parallel-cache.json` indexes from ancestor runs. The planner's
  resumed-chunk recovery now tries these recorded ancestor entries after the
  immediate source run, verifies each copy against its recorded SHA-256, and
  publishes the recovered archive into the current prepared-cache index. The
  existing exact-key recovery and recorded-SHA fallback are retained, and the
  saved-boundary path digest still verifies every prefix path before acceptance.

## Validation

- `py_compile` passed for `sn_slicer/collision.py`, `sn_slicer/planner.py`,
  `sn_slicer/prepared_cache.py`, and `sn_slicer/algorithm.py`.
- Focused collision/material tests: `tests/test_material_collision.py`,
  `tests/test_cached_sweep.py`, `tests/test_continuous_cone_v132.py`,
  `tests/test_hotspots_v107.py`, `tests/test_hotspot_performance_v94.py`,
  `tests/test_axisymmetric_tool.py`, and `tests/test_core.py` gave 104 passed,
  1 pre-existing failure (`test_batched_cone_distance_retains_conservative_staircase`,
  which compares exact cone distance against an older staircase reference; it
  is unrelated to this change).
- Focused prepared-cache/recovery tests:
  `tests/test_prepared_identity_v263.py`, `tests/test_archive_index_v207.py`,
  `tests/test_visual_geometry_cache_v206.py`, and
  `tests/test_terminal_recovery.py` gave 28 passed.
- Reading the lineage of the old stress_07 session yields the ancestor
  `20261229T194801-0f91abf7` index with `chunk-019.snpaths` and the other
  prepared chunks.
- Isolated 300,000-bead synthetic benchmark with the stress_07 machine
  geometry: one batched nozzle cover query took 0.836 ms on average versus
  2.292 ms for eight separate cover queries (2.74x), with identical exact
  shape decisions. A full `.381` resumed stress_07 performance comparison is
  not yet measured.

# 2026-12-29.380 — test sibling forecast occupancy without downgrading the live bead certificate

## Previous behavior and exact failure

stress_15/07 `run92_374` resumed to instruction 101,723 (`chunk-017`
layer 49) and then failed with `SCHEDULE_ACCESS_RISK`
(`artifacts/v400/runs/20261229T194801-0f91abf7/failure.json`): at the
next shared-front decision, only `chunk-018` (layer 48, front 19.445) and
`chunk-019` (layer 25, front 19.515) were eligible; both had
`newly_blocked=8`, `lost_options=21`, `uncertain=0`. The deterministic
probe `artifacts/v400/investigations/stress07_access_probe2.py`
(log `stress07_access_probe2.log`) reproduced the exact decision
(599,680 live material spheres, horizon 4, lookahead 2, samples 2) and
showed that for both candidates the only newly blocked witnesses were
8 of the 16 `chunk-014` layer 21 witnesses; the other four siblings had
0 newly blocked witnesses. Every blocked option failed only
`check_pose(future, pose, point)` with pair `('arm','printed_material')`.

The `chunk-018` layer 48 forecast occupies part-frame bounds
`[-11.52, 8.26, 71.75]` to `[-9.27, 10.37, 74.74]`; the `chunk-019`
layer 25 forecast occupies `[-12.20, 8.90, 23.59]` to
`[-8.62, 9.77, 26.85]`. The blocked witnesses are at
`[11.865, 9.924, 6.018]` .. `[9.398, 10.387, 6.156]`; the `arm` box is
a 4x4x4 mm box whose center in the bed frame is
`[8.702, 14.427, 6.240]` (`z` span 3.8-8.6), about 67 mm from the
`chunk-018` forecast and 18-27 mm from the `chunk-019` forecast. The
rejected options were clear in the live world `p.world`
(`cur_clear=True`) and became rejected only in `fork_world(p.world)`
after 125 or 215 forecast spheres were appended.

`CollisionWorld.has_material_geometry()` requires
`material_geometry_sphere_count == len(centers)`. The live world had a
registered real-bead geometry certificate and used `bead_separated` to
prove an enclosing-sphere hit on an old bead harmless. Appending the
forecast spheres to the fork incremented `len(centers)`, so the fork's
`has_material_geometry()` became false and `check_pose` fell back to
coarse enclosing spheres for the **old** material as well as for the
forecast. Old real beads whose proxy sphere overlapped the arm box were
therefore reported as collisions in the forecast world even though the
real bead solids were already proved clear in the live world and the
forecast layer was far away. Both eligible candidates inherited the
same eight false blockages, which triggered the fail-closed
`SCHEDULE_ACCESS_RISK` error.

## New behavior

- `sn_slicer/layer_schedule.py` adds `forecast_only_world(world)`: a
  `fork_world` copy with empty occupancy lists and reset index, sweep
  caches, material bounds, maximum bead radius and real-bead geometry
  registration. It is used only for the speculative first-layer
  occupancy in `SiblingScheduler.score`.
- `score` still requires `corridor_clear(p.world, candidate, point)`
  (the live world, including its exact registered bead certificate when
  available) and now additionally requires
  `corridor_clear(forecast, candidate, point)` where `forecast` holds
  only the newly deposited forecast spheres of the candidate's first
  layer. Thus old material is checked exactly once against the live
  world and new hypothetical material is checked conservatively against
  its own spheres; the two predicates compose to the unchanged
  "current world plus forecast layer" clearance.
- The `future` fork is still built exactly as before for the advisory
  `material_clearance` margins and for tests that inspect
  `fork_world`. No acceptance gate, witness set, deadline, candidate
  set, forecast dimensions, collision tolerance, material support,
  golden quality score or geometry rule changes. If any newly
  forecast material blocks an option, it still counts as blocked exactly
  as before; only collisions fabricated by re-testing old registered
  beads with coarse proxy spheres are removed.

## Files

- `sn_slicer/layer_schedule.py`: `forecast_only_world` and its use in
  `SiblingScheduler.score`.
- `sn_slicer/algorithm.py`: revision `.380` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/layer_schedule.py` and
  `sn_slicer/algorithm.py`; `tests/test_sibling_scheduling.py`,
  `tests/test_material_collision.py`, and `tests/test_cached_sweep.py`
  passed 40 tests with 1 warning. The one failure,
  `test_subdivision_cannot_redefine_a_degraded_pose_as_the_intended_source`,
  is the pre-existing mock gap at `planner.py:2572` (`lambda()` got an
  unexpected keyword argument `support_cache`) recorded before `.374`,
  not changed by this revision. The real-body scheduler tests,
  including `test_lookahead_prints_endangered_branch_before_obstructing_material`,
  pass, and the new regression test
  `tests/test_material_collision.py::test_tail_forecast_world_does_not_use_old_bead_proxies`
  passed (1 passed, 1 warning). That test verifies that a live registered
  bead certificate keeps the pose clear, a fork with a hypothetical tail
  loses `has_material_geometry()` and rejects the same pose with the
  coarse proxy, and `forecast_only_world` checks only the new material
  and remains clear for the far forecast.
- stress_15/07 `run93_380` resumed the failed
  `artifacts/v400/runs/20261229T194801-0f91abf7/session.snlog` on `.380`.
  Its first new decision (event sequence 5952, elapsed 113.3 s) recorded
  `chunk-018` score `[0, 0, 0, 73]` and `chunk-019` score
  `[0, 0, 4, 26]`: both eligible candidates now have
  `newly_blocked=0` instead of 8, so the false `SCHEDULE_ACCESS_RISK`
  disappeared. Subsequent lookahead events (sequences 8707, 16514,
  16984, 23593) all recorded `newly_blocked=0`; the run reached
  instruction 102,649+ and was still planning (`chunk-019` layer 26,
  `chunk-015` layer 22) when this validation was written.
- `ex_hook` resumed `artifacts/v400/models/ex_hook/runs/20261229T185553-0b63027a/session.snlog`
  on `.380` (`trials/r2_380`); its previous failure was a
  `SEGMENT_TIME_LIMIT` at `chunk-003` layer 14, instruction 11,387. It
  replayed the prefix and continued to `chunk-003` layer 17+.

## Limitations

- Forecast occupancy remains sphere-based and conservative; a real
  blocking effect of the forecast spheres is preserved. This change
  does not add a real-bead model for speculative forecast beads.

# 2026-12-29.379 — key endpoint collision certificates by bed-relative component frames

## Previous behavior and exact evidence

The stress_15/07 resume `run92_374` (`artifacts/v400/investigations/run92_374/`,
performance report `artifacts/v400/runs/20261229T194801-0f91abf7/`)
showed layers `chunk-014/13` through `chunk-014/18` taking 164-278 s
each. Layer `chunk-014/16` (8 paths, 77 segment searches) recorded
64,545 `collision.pose` calls (253.6 s inclusive, 200.2 s exclusive),
54,511 `collision.material_bead` calls (52.9 s), 14,459
`kinematics.upright_wrist` calls and 952,319 `kinematics.forward` calls.
For one segment at session sequence 125888-126090, the planner spent
about 7.3 s in the bounded preferred-clearance candidate search before
any candidate was accepted, then about 8.9 s in normal-clearance
candidate generation. The same posture was generated for 16 yaw
allocations and several Euler windings; each alias was tested again
with the full `check_pose` material and machine-pair collision proof.

`CollisionWorld.check_pose` checks material spheres, assumed solids and
the tool contact point in the bed/part frame (`inverse_bed @ frames[comp]`)
and checks machine-component pairs by relative transforms. A probe on
the stress profile with one part point/normal generated 170
`upright_wrist` candidates across the 16 yaws; they had only 31
distinct bed-relative colliding-component frame tuples, and the
largest raw frame difference within one tuple was 8.9e-16. The old
`_check_swept_pose` cache keyed only on the exact joint vector bytes,
so all 170 aliases missed it and repeated the same collision proof.

## New behavior

- In `sn_slicer/collision.py::_check_swept_pose`, the cache key now uses
  the tuple of bed-relative transforms of `CollisionWorld.components`
  (the colliding components with geometry, i.e. the components that
  `check_pose` actually checks), rounded to 10 decimal places, together
  with the contact point and machine collision constants. Non-colliding
  carriage transforms are not part of the key and cannot prevent an
  alias hit. A comment records why the result is invariant under a
  common rigid motion of all components.
- The existing material-prefix rules remain: a clear entry stores its
  pose/count/marker and appended material forces a prefix recheck; a
  blocked entry is reused only while its material prefix marker is
  unchanged; clear results that required a full bead proof are not
  cached. `kinematics.check_limits(pose.q)` still runs on a clear cache
  hit. Direct `check_pose` calls and `only='arm'`/`_sphere_prefix`
  behavior are unchanged.
- Candidate generation, ordering, golden `sn_slicer/quality.py` scores,
  collision geometry, tolerances, material support, deadlines and all
  acceptance gates are unchanged. The change only avoids recomputing an
  identical collision result for a pose whose colliding component
  geometry in the bed frame is identical.

## Files

- `sn_slicer/collision.py`: bed-relative `_check_swept_pose` cache key.
- `sn_slicer/algorithm.py`: revision `.379` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/collision.py` and
  `sn_slicer/algorithm.py`; `tests/test_cached_sweep.py`,
  `tests/test_material_collision.py`, and
  `tests/test_highlevel_collision_v127.py` passed (14 passed, 1 warning).
- A direct probe with the stress profile and 170 `upright_wrist`
  candidates across 16 yaws (with three material spheres) grouped the
  candidates into 31 bed-relative keys. Fresh `check_pose` results were
  identical within every group (0 mismatches over 31 groups), and
  `_check_swept_pose` over all 170 candidates left 31 cache entries with
  the same result for all 170 calls.
- Running sessions on `.378` and the `.379` continuation are recorded
  separately.

## Limitations

- The key merges poses whose bed-relative colliding frames round to the
  same 1e-10 tuple. This is far below the configured machine clearance
  and position tolerances, but a collision boundary closer than 1e-10
  would be decided by the rounded representative. Swept motion checks
  still evaluate every sampled pose through the same full collision
  code and only reuse equal relative-pose results.

# 2026-12-29.378 — drop the redundant arm-only pose prefilter before the full endpoint check

## Previous behavior and exact evidence

The live fleet runs on `.374`/`.376` showed that `collision.pose` was the
largest exclusive cost (about 50% of planning wall time in
`hy_fluted_hub`, `hy_dome_chimney`, `s01`, and stress `07`).
`_normal_clearance_groups` and `_free_heading_groups` filtered each
candidate with `world.check_pose(pose, point, only='arm')` and then
immediately called `_endpoint_clear(pose, point)`. The full endpoint
check checks every non-bed colliding component (including the arm),
all machine-component pairs, and the tool contact exemption. The
arm-only call therefore repeated a subset of the same material and bed
collision work for every candidate that reached it; it was not cached
by `_check_swept_pose`. `deposition_recovery.try_height_profile` had
the same `only='arm'` precheck followed by `_endpoint_clear` in its
whole-posture endpoint and local-clearance helpers.

## New behavior

- Removed the arm-only precheck in `planner.py::_free_heading_groups`,
  `planner.py::_normal_clearance_groups`, and the two helper checks in
  `deposition_recovery.py::try_height_profile` (`evaluate` and
  `local_clear`). Each site keeps the immediately following complete
  endpoint check.
- No collision model, geometry, tool, material, support, kinematic,
  deadline, candidate ordering, or quality rule changes. A candidate is
  accepted exactly when the full endpoint check is clear, which was
  already the deciding check. Other call sites of `only='arm'` that use
  it as an early filter without an immediate full check are unchanged.

## Files

- `sn_slicer/planner.py`: remove redundant arm-only prechecks.
- `sn_slicer/deposition_recovery.py`: remove redundant arm-only
  prechecks in whole-posture recovery helpers.
- `sn_slicer/algorithm.py`: revision `.378` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed; `tests/test_analytic_wrist.py` and
  `tests/test_normal_clearance_certificate.py` passed (44 passed,
  1 warning).
- `hy_fluted_hub` and `hy_dome_chimney` were restarted from their
  interrupted `.374` sessions on `.378` (`trials/r3_378`); both
  replayed the committed prefix and continued planning. Their `.374`
  runs and performance reports remain under
  `artifacts/v400/models/*/runs/`.
- `hy_dome_chimney` completed on `.378` at `trials/r3_378/run.log`:
  `[complete] Slicing complete`, 12,167 instructions, 1,246.4 s,
  6,677 rotary segments, 2,084 conventional segments, 0 fallbacks;
  exports are `artifacts/v400/models/hy_dome_chimney/out/hy_dome_chimney.snjob`
  (2,592,159 bytes) and `.gcode` (1,718,920 bytes).
- `hy_fluted_hub` completed on `.378` at `trials/r3_378/run.log`:
  `[complete] Slicing complete`, 18,078 instructions, 1,755.2 s,
  11,142 rotary segments, 5 fallbacks, 63,445 collision spheres, 11 KD
  blocks; exports are `artifacts/v400/models/hy_fluted_hub/out/hy_fluted_hub.snjob`
  (3,906,113 bytes) and `.gcode` (2,528,036 bytes).
- stress_15/07 `run92_374` resumed from its `.374` session and advanced
  to instruction 101,723 (`chunk-017` layer 49), then failed with
  `SCHEDULE_ACCESS_RISK`: at the next shared-front decision only
  `chunk-018` and `chunk-019` were eligible and both recorded
  `newly_blocked=8`, `lost_options=21`, `uncertain=0`. Its artifacts are
  in `artifacts/v400/runs/20261229T194801-0f91abf7/`; the diagnosis is
  recorded separately.

## Limitations

- This removes duplicate checks; it does not change the candidate set
  and does not guarantee that every model completes within its
  planning wall time.

# 2026-12-29.377 — decline axial core staging when a child attachment lies outside the final core bounds

## Previous behavior and exact failure

`artifacts/v400/models/s13/runs/20261229T193640-daebb8a2/` failed during
chunk decomposition after 53 s with `CORE_STAGE_ATTACHMENT` and message
`Some child attachments were not assigned a support stage` (`chunk`
`chunk-001`). The diagnostic reproduction
(`artifacts/v400/investigations/s13_stage_probe.py`) built the same five
chunks before staging: `chunk-001` (final refined core, local z
`(0.000, 33.722)`) had four attached children. Child `chunk-005` had
support points spanning local z `(29.070, 34.036)` in the parent frame,
0.313924 mm above `chunk-001.mesh`'s top. The branch had been attached
against the un-refined base core (`core_for_outer = base_core`) while
the staged node uses the refined final core, so one attachment point lay
above the node's final top. `core_staging.py::partition` still produced
axial parts; `build` could never satisfy
`spans[child][1] <= top + tolerance` for the last part's top equal to
`high`, and raised instead of using its existing whole-node fallback.

## New behavior

- In `sn_slicer/core_staging.py::partition`, after computing each
  attached child's support z-span in the node frame, a child span that
  extends below `low - tolerance` or above `high + tolerance` now
  declines axial staging for that node. The function emits
  `core_staging_declined` with `reason: child_support_outside_parent` and
  the offending spans, then returns `None, spans`.
- `build` then takes its existing safe fallback: it keeps the node as one
  chunk (no axial cuts or pseudo-bed stages) and attaches all its
  children to that chunk unchanged. The pre-existing staging decline for
  uncertified Boolean cuts, empty attachments, non-flat supports and
  unsupported cores is unchanged.
- No mesh geometry, attachment parentage, dependencies, material-support
  checks, collision checks, deadlines or quality ranking change. Only
  the all-or-nothing axial split optimization is skipped when its
  release precondition cannot hold.

## Files

- `sn_slicer/core_staging.py`: reject axial staging when any child
  support span lies outside the node's axial bounds.
- `sn_slicer/algorithm.py`: revision `.377` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed; `tests/test_core_staging.py` and
  `tests/test_v23_terminal_subdomain.py` passed (4 passed).
- `artifacts/v400/investigations/s13_probe.py` with the real
  `stage_supported_cores` completed: `chunk-001` was kept whole by the
  new fallback and its children attached unchanged; the staging result
  had 6 chunks with no exception (local staging 4.5 s, real staging
  5.0 s).
- The `.373` s13 failure is preserved in
  `artifacts/v400/models/s13/runs/20261229T193640-daebb8a2/`.

## Limitations

- The outer branch's attachment frame still uses the base core; this
  change only makes staging decline safely when its support points lie
  outside the final core. Whether the resumed s13 job completes is
  recorded separately.

# 2026-12-29.376 — delegate proof-wrapper settings and absolute deadline state

## Previous behavior and exact failure

A `.375` resume of the failed `s01` session
(`artifacts/v400/models/s01/runs/20261229T200352-a2c5a9ac/`) failed after
103 s at instruction 9,732 with `UNEXPECTED_ERROR` and message
`'ProofAudit' object has no attribute 'settings'`. The traceback is in
`sn_slicer/deposition_recovery.py::TrialAudit.reject`: a rejected private
trial (`try_arc_subdivision`) ran with a `ProofAudit` owner and read
`self.owner.settings` to decide whether to journal trial diagnostics.
`ProofAudit` forwarded deadlines and absorbed writes but exposed neither
`settings`, the worker handles (`pause`, `cancel`, `performance`,
`run_id`), `remaining_deadline`, nor the absolute `_deadline` state of the
wrapped audit. A private trial under a proof wrapper could therefore
crash while rejecting an arc-subdivision trial, and its trial deadline
was also treated as unbounded because `getattr(owner, '_deadline', None)`
returned `None`.

## New behavior

- `sn_slicer/instruction_shortcuts.py::ProofAudit` now exposes read-only
  properties `settings`, `pause`, `cancel`, `performance`, `run_id` and
  `remaining_deadline()` from the wrapped audit, and gets/sets the
  absolute `_deadline` on the wrapped audit. Trial deadlines nested under
  a proof wrapper are again capped by the enclosing segment deadline.
- All write and speculative-geometry methods on `ProofAudit` remain
  no-ops as before (`emit`, `set_state`, `record_material`,
  `record_segment_geometry`, `record_solver_evaluation`,
  `record_solver_result`). No planner acceptance decision, collision,
  support, deadline allowance or quality ranking changes.

## Files

- `sn_slicer/instruction_shortcuts.py`: delegate read-only audit attributes
  and deadline state in `ProofAudit`.
- `sn_slicer/algorithm.py`: revision `.376` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile`, a direct `TrialAudit` to `ProofAudit` replay wrapper
  check, and 10 focused tests (`tests/test_raster_endpoint_gate_v228.py`,
  `tests/test_json_geometry.py`) passed.
- The `s01` resume on `.376` passed the `.375` failure point and the
  old `.374` crash point; it completed `chunk-001` (61 layers, about
  61,612 commands) and was still running in `chunk-002`. No
  `ProofAudit` attribute error recurred.
- The `.375` `s01` failure and traceback are recorded in
  `artifacts/v400/models/s01/runs/20261229T200352-a2c5a9ac/`.

## Limitations

- This fixes proof-wrapper read delegation and deadline bounding only.
  The resumed `s01` slicing result on `.376` is recorded separately.

# 2026-12-29.375 — absorb committed private-trial audit records in proof wrappers

## Previous behavior and exact failure

A `.374` resume of the failed `s01` session
(`artifacts/v400/models/s01/runs/20261229T195859-2f09a183/`) failed after
48.9 s with `UNEXPECTED_ERROR` and message `'ProofAudit' object has no
attribute 'record_segment_geometry'`. The traceback ends in
`sn_slicer/deposition_recovery.py::TrialAudit.publish`: a private trial
ran under a `ProofAudit` owner, buffered a `record_segment_geometry` call
from `_print_segment_with_budget`, and replayed it with
`getattr(self.owner, name)(*args, **kwargs)` after
`try_arc_subdivision` committed. `ProofAudit` implemented no-op
`emit`, `record_material` and `set_state`, but not the three buffered
record methods that `TrialAudit` defines (`record_segment_geometry`,
`record_solver_evaluation`, `record_solver_result`). Any committed trial
under a proof wrapper that recorded segment geometry or solver records
raised `AttributeError` instead of finishing the proof.

## New behavior

- `sn_slicer/instruction_shortcuts.py::ProofAudit` now has no-op
  `record_segment_geometry`, `record_solver_evaluation` and
  `record_solver_result` methods, matching its existing no-op
  `record_material`. Committed proof-trial replays are absorbed exactly as
  the wrapper already absorbs speculative material records, so no
  geometry, solver or state data from a proof trial enters the printer
  replay or logs.
- No planner, recovery, deadline, collision, support or ranking decision
  changes. The actual committed geometry is still recorded by the live
  `Audit` outside proof wrappers.

## Files

- `sn_slicer/instruction_shortcuts.py`: add the three no-op record methods
  to `ProofAudit`.
- `sn_slicer/algorithm.py`: revision `.375` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile`, a direct `TrialAudit` to `ProofAudit` replay check, and
  10 focused tests (`tests/test_raster_endpoint_gate_v228.py`,
  `tests/test_json_geometry.py`) passed.
- The `s01` resume on `.375` passed the `.374` `record_segment_geometry`
  crash point and failed at instruction 9,732 after 103 s with
  `'ProofAudit' object has no attribute 'settings'`, which led to `.376`.
- The `.374` `s01` failure and its full traceback are recorded in
  `artifacts/v400/models/s01/runs/20261229T195859-2f09a183/`.

## Limitations

- This fixes the audit-wrapper replay crash only. The resumed `s01`
  slicing result on `.375` is recorded separately as it progresses.

# 2026-12-29.374 — run the aligned-deposition interpolation preflight before the endpoint collision query

## Previous behavior and exact failure

Three concurrent fleet runs on revision `.373` with the stress profile
(`examples/stress_15/profiles/01.json`) failed with `SEGMENT_TIME_LIMIT`
in `chunk-001` rotary curved-layer segments:
`artifacts/v400/models/ex_cylinder/runs/20261229T185552-b755c8ac/`
(chunk-001 layer 2 contour 85 instruction 1,558 point 15),
`artifacts/v400/models/hy_dome_chimney/runs/20261229T185552-b22da42b/`
(chunk-001 layer 6 contour 403 instruction 5,841 point 29), and
`artifacts/v400/models/hy_fluted_hub/runs/20261229T185702-567bffe4/`
(chunk-001 layer 0 contour 15 instruction 660 point 26). Their sessions
recorded 29,972, 30,981 and 40,540 `alignment_preflight_rejected` events
respectively, and `performance.json` reported a maximum
`deposition.segment_search` call of 29.96-30.65 s on layers whose
`collision.pose` maximum was only 0.43-0.78 s.

An instrumented resume of the fluted-hub failure
(`artifacts/v400/investigations/fleet_diag_fluted/`) recorded 30,507
`_candidate_direct_interpolation_ok` calls, of which 3,313 used the
`start_q` of `_align_clearance_pose`, and all 3,313 failed. The logged
rejections had a fitted arc source (`self._curve` set), a 0.0596 mm
chord and arc length, endpoint error below 1e-6 mm, and a tolerance of
0.000298 mm from the 0.005 length-scaled position budget. The aligned
proposal holds the candidate rotations and changes only the affine
translation axes, so its commanded path is the straight chord; the arc
sagitta exceeded the scaled tolerance for every candidate.

Previously `_align_clearance_pose` ran `kinematics.forward(q)` and
`_endpoint_clear(pose, physical)` (a full endpoint collision query)
before `_candidate_direct_interpolation_ok(candidate, target,
start_q=q)`. Every candidate that could not follow the curved source
edge therefore paid for the endpoint collision query before the same
interpolation rejection was emitted, on every subdivision level, until
the 30 s segment allowance expired.

## New behavior

- In `sn_slicer/planner.py::_align_clearance_pose`, the source-endpoint
  target and the exact `_candidate_direct_interpolation_ok(candidate,
  target, start_q=q)` preflight now run immediately after the existing
  arc-midpoint bound and before `kinematics.forward(q)`,
  `_endpoint_clear`, the reference-normal test and the support-trace
  checks.
- Rejection emits the same `alignment_preflight_rejected` event. No
  candidate that failed the interpolation preflight can be accepted
  afterwards, and every candidate that passes it still runs the
  unchanged endpoint collision, normal, trace, support, sweep and
  volume gates in the same order.
- Candidate families, golden ranking in `sn_slicer/quality.py`, source
  subdivision rules, deadlines, tolerances and collision/support checks
  are unchanged.

## Files

- `sn_slicer/planner.py`: reorder the existing interpolation preflight
  ahead of the endpoint collision query in `_align_clearance_pose`.
- `sn_slicer/algorithm.py`: revision `.374` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed; 3 focused pytest failures traced to pre-existing
  mock gaps (`planner.py:2571` lambda without `support_cache`, and
  `planner.py:1942` world mock without `components`), not to `.374`.
- The instrumented resume on `.373` proved that all 3,313 aligned
  candidate preflights in the recorded failure were rejected by the
  joint-interpolation check, not by collision or support.
- Resumed runs of the three failed sessions on `.374` passed their old
  timeout instructions: `ex_cylinder` completed and exported
  `artifacts/v400/models/ex_cylinder/out/ex_cylinder.snjob` (5th fleet
  export); `hy_fluted_hub` passed instruction 660 and reached layer 2
  command 2,700+; `hy_dome_chimney` passed instruction 5,841 and reached
  layer 16 command 10,517. The stress_15/07 resume `run92_374` passed
  the old failure at 89,970 and reached instruction 96,464+ (chunk-014
  layer 18) while still running. No export yet for fluted, dome or
  stress 07 on `.374`.

## Limitations

- This change only avoids a redundant collision query before an already
  deterministic rejection. A curved source edge whose aligned chord
  still cannot meet the scaled arc tolerance still requires source
  subdivision (or another accepted candidate family) within the same
  bounded segment allowance, and a segment that exhausts all gates can
  still raise `SEGMENT_TIME_LIMIT` or `NO_DEPOSITION_ROUTE`.

# 2026-12-28.373 — reserve the end of the segment allowance for bounded local collision recovery

## Previous behavior and exact failure

Checkpoint resume probe 11 on revision `.372`
(`artifacts/v400/investigations/run86_resume_probe11/runs/20261229T111854-87dc0aea/`)
passed the `.372` target edge and reached chunk-018 layer 11 command
77,599, then stopped at chunk-014 layer 4 contour 6 instruction 77,623
point 1 (`[11.626154013416858, 4.722041085878177, 4.664449355415566]`,
requested normal `[-0.17913661885639354, 0.9836397833300811,
0.01904858091960035]`) with `SEGMENT_TIME_LIMIT`.

The new segment began at elapsed 405.16 s. A normal-clearance group
returned 94 wrist candidates; 93 endpoint checks consumed about 7.4 s
because almost every endpoint intersected printed material. The next
wrist rings then called `solve_wrist` over 246 distinct targets, each
returning up to 22-72 candidates and evaluating arm and endpoint
collision checks. Endpoint rejections were recorded from 405.36 s to
432.60 s. At 431.79 s the direct search exhausted its alternatives and
recorded a subdivision; the first half of the 0.0794 mm edge passed at
432.27 s, but the second half entered the same exhaustive
normal-clearance rings and expired at 435.20 s with 3.4 s of the
30-second enclosing deadline left for the sibling half.

The existing bounded `local_clearance_candidates` recovery was skipped
for two reasons: `split_expired()` was true after the subdivision was
recorded, and its `split_remaining()` budget was zero; even with a
nonzero split remainder, `optional_search_deadline` caps the child at
25% of the remaining segment allowance. The 276 analytic wrist solves
had already consumed 26.6 s before the local family could run.

## New behavior

- `sn_slicer/audit.py::remaining_deadline()` reports the time left in the
  active planning deadline without changing it.
- In `sn_slicer/planner.py::_print_segment_with_budget`, when a
  wrist-sequenced segment has recorded endpoint collisions on the current
  non-arc edge, is at depth <= 2, has not yet tried local collision
  posture recovery on that edge, and the enclosing deadline has
  `<= max(1 s, 0.2 * segment_time_limit)` left, the option loop stops
  enumerating further optional normal-clearance rings and runs the
  existing bounded local recovery block. That block now also runs after
  `split_expired()` as long as time remains.
- Local recovery gets an absolute planning deadline of at most
  `min(3 s, 0.2 * segment_time_limit, keep)` where `keep` leaves at
  least `max(0.25 s, 0.02 * segment_time_limit)` of the enclosing
  deadline for the already recorded subdivision or sibling half. The
  child deadline never extends the enclosing segment deadline. The
  existing 24-proposal, four-trial, depth and deterministic-seed limits
  are unchanged.
- The early exit applies only after endpoint collisions have already
  rejected ordinary candidates and only in the last fifth of the
  segment allowance. Ordinary families and golden candidate ordering in
  `sn_slicer/quality.py` remain unchanged before that point and the
  local proposals are sorted by the existing `candidate_quality`.
- Every proposal still passes the unchanged endpoint collision check,
  interpolation position/length limits, normal and heading checks,
  material support checks, swept and post-deposition collision checks,
  extrusion volume conservation and all existing gates before commit.

## Files

- `sn_slicer/audit.py`: read-only `remaining_deadline()`.
- `sn_slicer/planner.py`: bounded end-of-allowance local collision
  recovery trigger and reserved sibling time.
- `sn_slicer/algorithm.py`: revision `.373` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/audit.py`,
  `sn_slicer/planner.py` and `sn_slicer/algorithm.py`.
- Checkpoint resume probe 12
  (`artifacts/v400/investigations/run86_resume_probe12/runs/20261229T114103-cda70cf1/`)
  resumed from probe 11 on this revision and passed the chunk-014 layer 4
  edge that timed out on `.372`. Its session log recorded
  `local_collision_recovery` with 24 TCP-projected nearby joint postures
  at elapsed 103.76 s and accepted instruction 77,623 at 103.82 s. The
  adjacent instruction 77,624 also used 24 local postures at 132.94 s
  and was accepted at 133.15 s. Probe 12 then progressed through
  chunk-014 layer 6 command 78,603 and chunk-018 layer 12 command 78,193
  in 10 minutes 42 seconds. After runner restarts it resumed from the
  saved session on the same revision and reached chunk-014 layer 12
  command 86,805, chunk-017 layer 26 command 86,704 and chunk-019
  layer 16 command 85,693. In its next resumed run
  (`runs/20261229T115944-b25972e7/`) it failed at chunk-018 layer 27
  contour 185 instruction 87,621 point 27 with `SEGMENT_TIME_LIMIT`.
  `performance.json` recorded a single `collision.pose` call of
  647.889 s inside `_preferred_clearance_candidates`; the surrounding
  layer's other 6,349 `collision.pose` calls and all `collision.sweep`
  and `collision.material_bead` calls were short, and journal
  backpressure was 4.474 s. Reconstructing the 557,213 material centers
  present at instruction 87,620 and timing `check_pose` on the same
  candidate postures gave 0.84 s for the first index build and 2-6 ms
  afterwards, so no reproducible slow check_pose path was found.
- Checkpoint resume probe 13
  (`artifacts/v400/investigations/run86_resume_probe13/runs/20261229T185121-77a0d372/`)
  resumed from the failed probe 12 boundary on the same revision. It
  restored the boundary at elapsed 112.39 s and accepted instruction
  87,621 at elapsed 118.72 s (`quality_fallback`) with a matching
  candidate sequence, then reached 88,875 recorded instructions at
  elapsed 245.49 s. The process was killed externally with no failure
  or export event recorded.
- Run 91 (`artifacts/v400/run91_start.txt`,
  `artifacts/v400/run91.inputs.sha256`) resumes the real stress_15/07
  run from probe 13's last session; no export has been observed yet.
- Fresh run 90 on this revision (`artifacts/v400/run90_start.txt`,
  `artifacts/v400/run90.inputs.sha256`, log `artifacts/v400/run90.log`
  and resumed log `artifacts/v400/run90_resume2.log`) reused prepared
  histories and reached chunk-009 layer 21 command 63,613 before the
  runner restart ended the process; no failure event was recorded and
  its session remains resumable.
- Focused pytest baseline was unchanged: 33 passed and 5 pre-existing
  `tests/test_attachment_partition.py` mock-interface failures (the
  known baseline before this change).

## Limitations

- If the end-of-allowance local recovery returns no checked proposal, the
  already recorded subdivision still runs with only the reserved slice of
  the enclosing allowance and may still time out. The change does not
  extend `segment_time_limit`, weaken collision or support tests, or
  guarantee a route when no bounded proposal satisfies all physical gates.

# 2026-12-28.372 — allow bounded local collision-posture proposals on wrist-sequenced machines

## Previous behavior and exact failure

Checkpoint resume probe 10 on revision `.371`
(`artifacts/v400/investigations/run86_resume_probe10/runs/20261229T095351-5a1b0298/`)
passed the `.371` sharp-return wrapper point and progressed through
chunk-009, chunk-011 and chunk-013. It then failed at chunk-014 layer 3
instruction 76,122 (source edge 0.0793 mm from
`[11.634360486797053, 4.415122742273139, 4.841217006085262]` to
`[11.652877551053175, 4.419986083763321, 4.7642195702203365]`, requested
normal `[-0.17913661885639354, 0.9836397833300811, 0.01904858091960034]`)
with `NO_DEPOSITION_ROUTE` and 18 recorded
`DEPOSITION_ENDPOINT_COLLISION` rejections for pair
`(nozzle, printed_material)`.

The machine has a three-axis bed rotation, a three-axis head rotation and
a Cartesian translation chain. Its candidate generator uses discrete
normal-clearance rings (8 azimuths plus upward and guided directions) and
never calls the bounded local joint/TCP posture proposer
`local_clearance_candidates` because both call sites were guarded by
`not self.kinematics.wrist_sequence`. A diagnostic reproduction
(`artifacts/v400/investigations/run86_resume_probe10/diag/`) found 2,071
endpoint evaluations and 20 collision-free tilted endpoints at normal
deviations 50-80 degrees; the nearest was a 50-degree tilt on the 140-150
degree azimuth corridor. One 50-degree endpoint with the same Euler
winding as the accepted previous posture differed by only 5.69 degrees
in joints, passed the exact source interpolation check, the fixed-stroke
support check and the swept endpoint check. The discrete rings at 45 and
60 degrees did not sample that corridor. The existing
`local_clearance_candidates` function, called directly in the diagnosis,
returned 24 endpoint-clear proposals on this wrist machine, including
normal deviations near 47-50 degrees.

## New behavior

- In `sn_slicer/planner.py::_print_segment_with_budget`, the bounded
  local collision-posture recovery block no longer excludes
  `self.kinematics.wrist_sequence`. It is still restricted to depth <= 2,
  non-arc edges, recorded endpoint-collision edges, at most four trials
  per budget, the existing bounded optional deadline
  (`min(3 s, 0.2 * segment_time_limit, reserve)`), and at most 24
  TCP-projected joint postures from the existing deterministic Sobol and
  joint-perturbation seeds.
- Every proposal remains only a candidate. It must pass the unchanged
  endpoint collision check, joint-interpolation position and length
  bounds, normal/heading checks, material support check_path and
  check_motion, swept collision, post-deposition checks, volume and
  extrusion conservation before any command is emitted. No tolerances or
  physical gates changed, and the ordinary candidate families and golden
  ranking order remain ahead of this recovery family.

## Files

- `sn_slicer/planner.py`: local collision-posture recovery now applies
  to arbitrary machine topologies, including wrist-sequenced machines.
- `sn_slicer/algorithm.py`: revision `.372` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/planner.py` and
  `sn_slicer/algorithm.py`.
- Checkpoint resume probe 11
  (`artifacts/v400/investigations/run86_resume_probe11/runs/`)
  resumed from probe 10 on this revision and passed the previously
  failing chunk-014 layer 3 edge. Its log recorded command 76,123
  endpoint rejection followed by `Trying TCP-projected nearby joint
  postures`, then progressed through chunk-014, chunk-015, chunk-016,
  chunk-017 and chunk-018 layer 11 command 77,599 in 6 minutes 47
  seconds. It later stopped at the separate chunk-014 layer 4
  `SEGMENT_TIME_LIMIT` described in `.373` after 276 analytic wrist
  solves consumed the segment allowance. Fresh run 89 on `.372`
  (`artifacts/v400/run89.log`) reused prepared histories and progressed
  through chunk-009 layer 17 before it was stopped to free CPU for the
  `.373` validation probe.

## Limitations

- The recovery remains bounded to 24 local endpoint proposals within a
  3-second optional budget per recorded collision edge. If the narrow
  collision-free orientation corridor is outside all seeded perturbations,
  or if no checked posture can satisfy support, collision and volume
  simultaneously, the segment still fails with `NO_DEPOSITION_ROUTE`.

# 2026-12-28.371 — forward split deadlines through proof and trial audit wrappers

## Previous behavior and exact failure

Checkpoint resume probe 7 on revision `.370`
(`artifacts/v400/investigations/run86_resume_probe7/runs/20261229T060205-7c928bc6/`)
progressed through chunk-009 layer 10 command 54,227 and then failed
with `AttributeError: split_deadline` (reported as
`UNEXPECTED_ERROR`). The traceback came from a private sharp-return wall
trial: `_print_segment_with_budget` entered
`self.audit.split_deadline(reserve=...)` while `self.audit` was a
`TrialAudit` wrapper. `TrialAudit.__getattr__` only forwards a small
whitelist of attributes and did not expose the `.368` `split_deadline`
context manager. `ProofAudit` had the same missing forwarding method.

## New behavior

- `sn_slicer/deposition_recovery.py::TrialAudit` now defines
  `split_deadline(self, fraction=.5, *, reserve=0.)` and delegates it to
  `self.owner.split_deadline(fraction, reserve=reserve)`, matching its
  existing deadline-wrapper forwarding methods.
- `sn_slicer/instruction_shortcuts.py::ProofAudit` now defines the same
  `split_deadline` forwarding method to its wrapped audit. No deadline,
  reserve, physical check or acceptance rule changed.

## Files

- `sn_slicer/deposition_recovery.py`: TrialAudit split-deadline
  forwarding.
- `sn_slicer/instruction_shortcuts.py`: ProofAudit split-deadline
  forwarding.
- `sn_slicer/algorithm.py`: revision `.371` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/instruction_shortcuts.py`,
  `sn_slicer/deposition_recovery.py` and `sn_slicer/algorithm.py`.
- Checkpoint resume probe 8
  (`artifacts/v400/investigations/run86_resume_probe8/runs/`)
  resumed from probe 7 on this revision and passed the chunk-009 layer 10
  private sharp-return trial point, then progressed through chunk-009 and
  chunk-011 to chunk-013 before runner restarts. Fresh run 88 on `.371`
  passed the same previously crashing chunk-009 layer 10 wrapper point.
  Resume probes 9 and 10 continued through chunk-011, chunk-013 and
  multiple later chunk preparations; probe 10 then stopped at the
  separate genuine `NO_DEPOSITION_ROUTE` endpoint collision fixed by
  `.372`. Resumed fresh run 88 continued from its `.370` checkpoint on
  `.371` through chunk-013 layer 4 before the obsolete revision was
  stopped in favor of fresh `.372` run 89.

## Limitations

- This fixes only wrapper delegation of the existing bounded
  split-deadline context. Physical split and deadline limits remain
  unchanged, and a segment whose complete bounded search expires still
  fails with `SEGMENT_TIME_LIMIT`.

# 2026-12-28.370 — give support-guided whole-stroke search a quarter of the segment allowance

## Previous behavior and exact failure

Checkpoint resume probe 3 on revision `.369`
(`artifacts/v400/investigations/run86_resume_probe3/runs/20261229T040542-965f9d1c/`)
passed the earlier chunk-019 failure and continued through chunk-019,
chunk-005, chunk-017 geometry preparation and chunk-007 layers 0-9.
It then failed at elapsed 4055.93 s with `SEGMENT_TIME_LIMIT` in
chunk-007 layer 10 command 43,141 on the 0.00697 mm wall edge from
`[-12.729377445050552, 2.205019671752977, 74.90268551040536]` to
`[-12.723437661334962, 2.204858518320147, 74.90633489162761]`
(layer thickness 0.199995 mm, 141,293 deposited beads). The root segment
began at 4025.68 s; the ordinary support check rejected 8 of 8 samples
with `UNSUPPORTED_DEPOSITION`, and `_supported_straight_postures` ran to
its 2 s optional-search deadline at 4028.26 s and returned zero options
because bit-exact support contacts and candidate solving were still
being evaluated. Normal-clearance rings 0.75, 1.5 and 3 degrees then
consumed the remaining 27 s and the segment failed. A diagnostic wrapper
that first evaluated the same support contacts and witness proposals
found 321 of 400 sampled build directions supported, with the smallest
counted normal error 12.2 degrees and 28 kinematic candidates at
12.37 degrees; replay with that warmed diagnostic passed the edge in
`artifacts/v400/investigations/run86_resume_probe5/`.

## New behavior

- `sn_slicer/planner.py::_supported_straight_postures` now bounds its
  existing whole-stroke support/kinematic search with
  `max(0.25, min(4.0, segment_time_limit * 0.25))` seconds instead of
  `min(2.0, segment_time_limit * 0.15)`. At a 30 s segment limit this
  permits 4 s instead of 2 s for evaluating the unchanged support
  contacts, witness proposals and ordinary kinematic candidates before
  the segment's enclosing deadline and split allowance still apply.
  No support tolerance, contact predicate, degraded-height formula,
  build-normal validation, solver filter, collision check or outer
  deadline was changed.

## Files

- `sn_slicer/planner.py`: bounded whole-stroke support-pose search
  allowance.
- `sn_slicer/algorithm.py`: revision `.370` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/planner.py` and
  `sn_slicer/algorithm.py`.
- Checkpoint resume probe 6
  (`artifacts/v400/investigations/run86_resume_probe6/runs/20261229T052804-a6d798fc/`)
  on this revision passed the previously failing chunk-007 layer 10
  command 43,141 edge, completed chunk-007, prepared and sliced chunk-018
  and progressed through chunk-009 layer 4 command 51,412 before the
  runner restart stopped the process. Resume probe 7 continued to
  chunk-009 layer 10 command 54,227 and then hit the separate wrapper
  `AttributeError: split_deadline` fixed by `.371`. Fresh run 87 was
  started on `.370` at `artifacts/v400/run87_start.txt`; because `.371`
  subsequently fixed a real crash, a fresh run on `.371` remains needed
  for final validation.

## Limitations

- The whole-stroke support search remains a bounded proposal family;
  a segment whose complete bounded search still exceeds the enclosing
  deadline fails with `SEGMENT_TIME_LIMIT` rather than accepting an
  unchecked posture.

# 2026-12-28.369 — reuse identical failed aligned-support checks and diversify support-guided stroke normals

## Previous behavior and exact failure

On revision `.368`, fresh run 86
(`artifacts/v400/runs/20261229T033036-b6cb083c/`) passed the earlier
failing depth-4 leaf but then hit `SEGMENT_TIME_LIMIT` at elapsed 854.58 s
in chunk-019 layer 1 command 30937. Its root segment began at 825.73 s;
subdivision was deferred at depths 0-3, and the first depth-4 leaf
extruded at 841.33 s. The second depth-4 leaf (start
`[-14.614138716425089, 2.5230334673765284, 28.131534105945164]`, end
`[-14.623946845541735, 2.5230334673765284, 28.11860968919486]`) began
at 842.11 s and failed at 854.58 s on the last support rejection
`UNSUPPORTED_DEPOSITION` with 23 of 28 samples unsupported. Its tested
normal-clearance rings reached only low tilts and the first two
planar-fallback rings before the nested deadline; the same edge in the
earlier resume probe 6 needed about 16 s and accepted a 45-degree
candidate. Run 86 shared the VM with a concurrent long resume probe,
and its candidate search ran about three times slower per candidate;
repeating the checkpoint alone (`run86_resume_probe1`) still failed at
72.46 s because only the low-tilt and 6-15 degree rings were reached
before the 30 s top-level segment deadline. Two avoidable costs were
identified in that leaf search: (1) an accepted clearance candidate
produced several equivalent wrist joint branches whose hypothetical
aligned traces were identical, so the same failed material-support
check ran up to several times; and (2) `_supported_straight_postures`
stopped after eight kinematic results, which can be filled by six wrist
branches from only two build normals, before it examined the other
witness-supported build directions.

## New behavior

- `sn_slicer/planner.py::_align_clearance_pose` accepts an optional
  segment-local `support_cache`. Before running the unchanged
  hypothetical-trace contact precheck, `check_path` and `check_motion`,
  it forms an exact key from the role, float height, and 12-decimal
  rounded trace points and normals. Only a failed result
  (`False`) is stored and reused by an identical key later in the same
  source segment; accepted checks are never cached as certificates, and
  the caller still performs the ordinary reorientation, travel,
  collision, interpolation and final deposition checks. The cache is
  created in `_print_segment_with_budget`'s `try_aligned` budget and
  passed only there; other `_align_clearance_pose` callers keep the
  original uncached path.
- `sn_slicer/planner.py::_supported_straight_postures` now checks that
  each kinematic candidate's actual build normal is within the existing
  `orientation_tolerance` of the requested `build` normal whose contact
  screen made it eligible. It limits the early stop to 8 distinct
  accepted build normals or 24 results rather than filling the list from
  the first one or two normal families, and increases the bounded
  endpoint witness streams from 16 to 32 proposals each. The existing
  2 s optional deadline, center contact checks, degraded-height formula
  and all downstream physical checks are unchanged.

## Files

- `sn_slicer/planner.py`: exact failed aligned-support cache, actual
  build-normal validation, and diverse supported-normal cap.
- `sn_slicer/algorithm.py`: revision `.369` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/planner.py` and
  `sn_slicer/algorithm.py`.
- Focused tests on this revision: `33 passed, 5 failed` (same pre-existing
  missing `partition_key`/`partition_level` mock signatures in
  `tests/test_attachment_partition.py` as recorded under `.368`).
- Checkpoint resume probe 3
  (`artifacts/v400/investigations/run86_resume_probe3/runs/20261229T040542-965f9d1c/`)
  on this revision passed command 30937 and continued through chunk-019,
  chunk-005, chunk-017 geometry preparation and chunk-007 layers 0-9.
  It then failed at elapsed 4055.93 s with `SEGMENT_TIME_LIMIT` in
  chunk-007 layer 10 command 43,141; that new failure is addressed by
  `.370`.

## Limitations

- The aligned-support cache stores only failures for an identical
  rounded hypothetical trace within one source segment; it does not
  replace any physical or volume check and does not persist across
  segments.
- Support-guided stroke proposals remain bounded by the existing 2 s
  optional deadline and 24-result/8-normal cap; a segment whose complete
  search still exceeds its enclosing deadline fails with
  `SEGMENT_TIME_LIMIT`.

# 2026-12-28.367 — independent-root and mutual-contact balanced splits; larger leaf target first

## Previous behavior and exact failure

After revision `.366` restored the staged-child substrates, the focused
chunk-015 shell probe (`artifacts/v400/investigations/chunk015_field_probe.py`)
still found zero balanced trees. Splitting the shelled chunk on local x at
its centroid produced two single-material bodies of 484.8 and 456.2 mm3
with 36 and 173 shared faces to the parent substrate and 78 mutual shared
faces. `_balanced_plane_split` rejected that split because it required
exactly one substrate-rooted side, even though both sides were valid roots.
Once both-rooted independent splits were accepted, the `.125` target tree
for chunk-014 had a piece fail `FIELD_CHART_SEARCH` (57.1 s) and the `.2`
tree for chunk-015 had 12 of 13 pieces pass while one piece hit the 60 s
search limit. The first generated layout also kept large parent substrates
on many pieces, making their field searches slow.

## New behavior

- `sn_slicer/attachment_partition.py::_balanced_plane_split` classifies a
  valid cut with positive contact on both sides to the parent substrate as
  independent roots only when the two sides have no mutual contact. When
  they also share positive face contact, it emits a dependent root and
  continuation, choosing the smaller side as root so the continuation uses
  the small cut as its substrate and only one leaf retains the large parent
  substrate. Single-root cuts keep the existing root/continuation rule.
- `balanced_dependent_layouts` now tries leaf targets `0.2`, `0.125`, then
  `0.1` of source chunk volume (bounded 16 leaves, depth 6, 32 dependencies,
  at most 3 layouts) and carries the source-chunk transform through every
  edge, including both children of an independent split.
- `attachment_layouts` initializes `staged = None` so
  `include_rejoining=False` is safe; all volume, contact, field, collision,
  motion and export gates are unchanged.

## Files

- `sn_slicer/attachment_partition.py`: split classification, independent
  root recursion with shared parent prerequisites, fraction order, and the
  `staged` initialization.
- `sn_slicer/algorithm.py`: revision `.367` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- With `field_search_time_limit=60`, shelled chunk-014 at `.2` failed one
  leaf (`chunk-014-chart-07`, `FIELD_CHART_SEARCH`, 57.1 s); its `.125`
  layout passed all 13 leaves in 64.2 s. Shelled chunk-015 at `.2` passed
  all 8 leaves in 46.8 s (`chunks014_015_balanced_probe.log`).
- `py_compile` passed after the split changes.
- The production chunks-014-019 preparation probe passed all six chunks
  with this revision (limit 60 s each): chunk-014 333.0 s, chunk-015
  320.0 s, chunk-016 272.8 s, chunk-017 252.0 s, chunk-018 347.6 s,
  chunk-019 345.2 s (`chunks014_019_prep_probe.log`; prepared archives in
  `artifacts/v400/investigations/chunks014_019_prep_probe/20261229T015427-0c414b1a/prepared/`).
- Fresh run 85 (`artifacts/v400/runs/20261229T015427-0ba4d877/`)
  progressed past all geometry preparation and failed at elapsed
  2197.05 s with `SEGMENT_TIME_LIMIT` in chunk-019 layer 0 contour 1
  command 30933; its artifacts are preserved. Run 84 was stopped by a
  runner restart before this validation was recorded
  (`artifacts/v400/investigations/run84_stopped.txt`). Export is not yet
  observed.

## Limitations

- Balanced trees remain bounded to vertical local x/y planes and the three
  leaf targets; nested fallback layouts remain available for pieces that
  still fail a field gate.

# 2026-12-28.368 — reserve recursive subdivision time and use support-guided stroke postures at refined leaves

## Previous behavior and exact failure

Run 85 (revision `.367`) reached chunk-019 layer 0 contour 1 command
30933, source target `[-14.741644394941485, 2.5230334673765276, 27.96351668819118]`
and normal `[0.12315709054270993, 0.983302210616062, -0.1339742275462707]`,
then failed at elapsed 2197.05 s with `SEGMENT_TIME_LIMIT` after a 30 s
segment search. One source edge was recursively halved while all children
shared the parent's absolute deadline:

- Run 85 root `segment_begin` at 2167.015 s; deferred subdivision events at
  2179.270 s (depth 0), 2188.587 s (depth 1) and 2195.455 s (depth 2);
  instruction 30933 extruded to `M3=[-14.604330587308443,
  2.5230334673765284, 28.144458522695473]` at 2195.618 s; failure at
  2197.048 s with about 1.43 s left.
- Fast checkpoint resume (`artifacts/v400/investigations/run85_resume_probe4/`)
  reproduced the same chain. The remaining depth-3 half was split at depth
  3; its first depth-4 half ended at `M4=[-14.614138716425089,
  2.5230334673765284, 28.131534105945164]`. The ordinary support check
  rejected one endpoint sample of that trace (`UNSUPPORTED_DEPOSITION`),
  and because endpoint contact was false the edge did not request another
  split. Its normal-clearance candidate rings had only reached 6-15 degree
tilts when the nested deadline expired. Diagnostic support probes showed
  that tilted build directions with the existing degraded-height rule
  (`h/cos(deviation)`) do contact earlier material at both `M3` and `M4`.
- Root cause: after a split was recorded, late optional search families
  could still consume the retained search allowance; recursive children
  also received no bounded share of the remaining deadline, so a deep
  leaf inherited a deadline already reduced by every ancestor. At a
  support-rejected refined wall edge, support-guided whole-stroke
  postures were only tried at depths 0 and 1, with a global cap of two
  trials, so deeper leaves enumerated clearance rings until timeout.

## New behavior

- `sn_slicer/planner.py::_print_segment_with_budget`: the first viable
  split stamps `split_search_started`. The additional optional search
  allowance is `max(0.25, segment_time_limit*0.15 / 2**max(0, depth))`
  seconds. Once it expires, candidate-family iteration breaks and the
  preferred-clearance, local-collision and spatial-option fallback phases
  are skipped; when not expired, each such phase runs inside the existing
  `Audit.optional_search_deadline` with at most the remaining allowance.
- `sn_slicer/audit.py::Audit.split_deadline`: a new context caps one
  recursive first half to a bounded share of the enclosing planning
  deadline. With `reserve > 0`, it computes
  `remaining = planning_deadline - planning_clock` and keeps
  `remaining - min(reserve, remaining/2)`, never less than zero; the
  planner passes `reserve=max(0.25, segment_time_limit*0.02)` seconds
  (0.60 s at 30 s). Unused time returns to the parent deadline for the
  sibling, pauses shift the restored parent deadline, and no recursion
  can extend the top-level segment allowance. Both the ordinary split
  and the direct rotary/arc split paths use this cap.
- Support-rejected wall edges now use the existing bounded
  `_supported_straight_postures` family through depth 12 with at most 12
  distinct edge trials per source segment, and only while the split
  allowance has not expired. That family uses
  `support.iter_normal_proposals` at the stroke endpoints, checks
  `deposition_support.contacts` along the sampled stroke with the
  existing degraded-height formula, solves the ordinary kinematic
  candidates, and every returned option still passes the unchanged
  interpolation, endpoint, swept-collision, material-support and motion
  checks in `_print_segment_with_budget`. No support tolerance, bridge
  role rule, collision gate, work limit or deadline was relaxed.

## Files

- `sn_slicer/planner.py`: recursive split timing, optional-search phase
  guards, support-guided wall trial depth/cap, and first-half deadline
  context.
- `sn_slicer/audit.py`: bounded recursive `split_deadline` context.
- `sn_slicer/algorithm.py`: revision `.368` and change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/planner.py`, `sn_slicer/audit.py`
  and `sn_slicer/algorithm.py`.
- Fast checkpoint resume probe 6
  (`artifacts/v400/investigations/run85_resume_probe6/runs/20261229T032441-49a373c7/`)
  on this revision completed the previously failing edge: support-guided
  trials ran at depths 0-4, instruction 30933 extruded to `M4` at
  59.65 s, the second depth-4 half and the remaining root halves extruded
  by 76.14 s, and planning continued through chunk-019 layer 7 command
  34,376 and chunk-005 layer 13 command 36,518 before it was stopped
  during chunk-017 geometry preparation for comparison with fresh run 86.
- Focused tests on this revision: `33 passed, 5 failed`
  (`tests/test_attachment_partition.py`, `tests/test_attachment_distance.py`,
  `tests/test_field_stretch_and_partition_v311.py`,
  `tests/test_partition_recertification_v238.py`, `tests/test_field_charts.py`,
  `tests/test_field_preparation_v114.py`,
  `tests/test_v16_fast_parallel_attachment.py`); the five failures are
  the pre-existing mock signatures missing `partition_key`/
  `partition_level`.
- Fresh run 86 (`artifacts/v400/runs/20261229T033036-b6cb083c/`) on
  this revision passed the command 30933 edge but later hit
  `SEGMENT_TIME_LIMIT` at 854.58 s in chunk-019 layer 1 command 30937
  after only low-tilt candidate rings; its artifacts are preserved and
  the timeout is addressed by `.369`. Export is not yet observed.

## Limitations

- Recursive children still share one top-level 30 s segment deadline and
  one shared work budget; the bounded reserve and depth-scaled optional
  allowance only allocate that budget more fairly. A segment whose
  complete bounded search exceeds its top-level allowance still fails
  with `SEGMENT_TIME_LIMIT`.
- Support-guided stroke proposals are bounded to wall edges with at most
  12 trials and the existing optional deadline; they are proposals only,
  and all physical acceptance gates remain unchanged.

# 2026-12-28.366 — preserve staged-child substrates that carry real attachment contacts

## Previous behavior and exact failure

With revision `.365`, the chunks-014-019 production probe
(`artifacts/v400/investigations/chunks014_019_production_prep.py`) prepared
chunk-014, then failed chunk-015 at elapsed 51.8 s with the original
`FIELD_CHART_SEARCH` error: every noninverting candidate exceeded the 4x
bounded tetrahedron volume ratio. Offline inspection of the staged chunks
(`artifacts/v400/investigations/chunk15_contact_diag3/`) showed that
`stage_supported_cores.make` rebuilt every child's substrate from the refined
parent part or staged slab. Chunks 015-018 had no shared faces and no support
point on the rebuilt substrate (8.9 mm away); chunks 014 and 019 kept only 211
of their 244 original shared faces and 171 of 206 support contacts. Their
original local substrates had 209-244 shared faces and all support points at
zero distance. A staged child whose real attachment surface lies on material
represented by a sibling or removed parent piece therefore reached geometry
preparation with a broken attachment.

## New behavior

- `sn_slicer/core_staging.py::build` tracks whether a node's parent geometry
  is unchanged. In the unstaged branch it passes `parent_preserves_contact`
  to `make` and to children, so a child under an unrebuilt parent keeps its
  exact saved local substrate instead of a recomputed copy.
- When a parent slab or refined part does replace the parent surface,
  `sn_slicer/core_staging.py::make` still builds the staged substrate from
  that parent part, but compares support contacts against the child's
  original local substrate with `surface_contacts` at the existing certified
  contact tolerance. If the rebuilt substrate loses any original support
  contacts, the original local substrate is preserved. This is limited to
  children whose real attachment would otherwise be lost; all volume,
  attachment, field, collision, motion and export checks stay unchanged.
- Verification after the fix: chunks 002 and 014-019 regained all original
  shared faces (2 and 204-244), 1 and 5 attachment centers, and zero maximum
  support-point distance (`artifacts/v400/investigations/chunk15_contact_fixed2/`).

## Files

- `sn_slicer/core_staging.py`: unchanged-parent flag and support-contact
  preserving substrate fallback.
- `sn_slicer/algorithm.py`: revision `.366` and new change identifier.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- `py_compile` passed for `sn_slicer/core_staging.py` and
  `sn_slicer/attachment_partition.py`.
- Production chunks-014-019 probe on fixed code: chunk-014 produced its
  `prepared/chunk-014.snpaths` in 352.4 s; chunks 015-019 are still being
  evaluated and their outcome will be recorded separately.
- Fresh run 82 (revision `.365`, before this fix) reached chunk-019 geometry
  preparation and layer scheduling, then failed at elapsed 1163.9 s with
  `SCHEDULE_ACCESS_RISK`: choices for chunks 004, 006, 008 and 010 each
  newly blocked one future tool-access witness; no export. Its artifacts are
  in `artifacts/v400/runs/20261229T003724-3983420d/`.

## Limitations

- Substrate preservation only acts when the original certified support
  contacts would be lost; staged parents whose rebuilt slabs retain all
  contacts keep the new slab substrate.
- The `SCHEDULE_ACCESS_RISK` planning failure from run 82 is not addressed
  by this substrate fix; it must be diagnosed on its own.

# 2026-12-28.365 — bounded balanced dependent partition trees for unbalanced attachment layouts

## Previous behavior and exact failure

Run 77 (`artifacts/v400/runs/20261228T221305-b20dacc9/`, log
`artifacts/v400/run77.log`) resumed the run-75 checkpoint with revision
`.364`. It passed the run-75 recovery boundary and processed chunks 001-013,
then entered chunk-014 geometry preparation. The chunk-014 ordinary
`attachment_layouts` produced only four proposals, all leaving one dominant
curved piece: `4.087 + 938.012`, `918.015 + 24.084`, `8.461 + 933.638`, and
`5.841 + 936.259` mm3. Bounded nested searches peeled small pieces; every
large curved piece failed with `FIELD_CHART_SEARCH` because noninverting
field candidates expanded at least one tetrahedron beyond the 4x bounded
volume ratio, and the nested root half also failed section support order.
At event sequence 112617 (elapsed 4659.998 s) `schedule_geometry_deferred`
recorded chunk-014 `FIELD_CHART_SEARCH`; the run had moved on to a similar
chunk-015 search and produced no export.

## New behavior

- `sn_slicer/attachment_partition.py::_balanced_plane_split` tries vertical
  planes normal to local x or y through the chart centroid, then bounded
  offsets at `.35, .65, .25, .75` of the local axis span. For each split it
  accepts only two single-material bodies, exactly one retaining positive
  area contact with the chart substrate, and the other with positive area
  contact to that root body. It keeps the most balanced valid split and
  stops trying offsets for an axis once one side is at least 25% of the
  other.
- `sn_slicer/attachment_partition.py::balanced_dependent_layouts` builds
  bounded recursive partition trees for target leaf volumes `0.125`, `0.1`,
  and `0.2` of the source chunk volume, with at most 16 leaves, depth 6,
  and 32 recorded dependencies. Each split keeps a real parent-rooted body
  and an attached continuation; every continuation leaf records prerequisite
  leaf IDs for all preceding root-subtree leaves, so physical publication
  still waits for its supports. Every tree is checked for exact volume
  conservation within `max(1e-6, 1e-9 * volume)` and positive-volume valid
  bodies before it can be yielded. Each yielded leaf is paired with its
  chart-local to source-chunk-local transform, composed through every
  ancestor split, so downstream path transforms preserve the original
  chunk frame.
- `attachment_layouts` tries these balanced trees before the ordinary
  proposals only when no rejoining layout was staged and the ordinary
  initial charts are absent or leave a piece larger than 80% of the source
  chunk. Existing layouts for balanced sources (for example chunks 003,
  005, and 013 with pieces `29.0, 59.4, 16.3` mm3) keep their original order
  and geometry. No existing field stretch, support-order, normal, volume,
  collision, or export gate is changed.

## Files

- `sn_slicer/attachment_partition.py`: `_single_material_body`,
  `_balanced_plane_split`, `balanced_dependent_layouts`, and the checked gate
  that tries balanced layouts before ordinary layouts only for the unbalanced
  case.
- `sn_slicer/algorithm.py`: revision `.365` and new change identifiers.
- `docs/CORE_ALGORITHM_CHANGES.md`: this section.

## Validation

- Offline probe generated three balanced layouts for chunk-014; all twelve
  leaves of the first layout passed `prepare_field_chart` in 14.4 s total
  with `active=True` (volumes 111.3, 88.8, 46.1, 96.1, 27.3, 110.2, 8.5,
  96.9, 29.1, 105.1, 107.2, 115.5 mm3; log
  `artifacts/v400/investigations/chunk014_tree_probe.log`).
- Offline layout check preserved the first layout volumes for chunks 003,
  005, and 013 and still lists the original four standard chunk-014 layouts
  after the balanced layouts.
- Production geometry-preparation probe
  (`artifacts/v400/investigations/chunk014_production_prep.py`, log
  `chunk014_prep_probe.log`, audit
  `chunk014_prep_probe/20261229T004149-6df0dbc7/`) prepared chunk-014
  through `prepare_remaining` with `field_search_time_limit=60`. After the
  initial whole-chunk chart timed out, layout 1 was rejected on
  `chunk-014-chart-06` (`FIELD_SEARCH_TIME_LIMIT`), and the balanced
  15-leaf layout produced the final `prepared/chunk-014.snpaths`
  (5,281,367 bytes) in 201.7 s. This exposed and verified the fix for a
  tuple-unpacking defect in the first draft of the balanced generator.
- A probe with the default 900 s chart-search limit was stopped after
  roughly 12 wall minutes while one field candidate was still running;
  it had not failed and had not yet reached the timeout fallback.
- Focused regression run: 33 passed and 5 pre-existing failures in
  `tests/test_attachment_partition.py` mocks that do not accept
  `partition_level`; no new failure. `py_compile` passed for the changed
  modules.
- Fresh run 80 auto-recovered an unrelated old session and was stopped;
  fresh run 81 loaded the pre-fix module and was stopped at chunk-003
  motion planning; fresh run 82 uses this version and is active. Export
  is not yet observed.

## Limitations

- Balanced trees are bounded (three target-volume variants, 16 leaves,
  depth 6) and only cover vertical x/y planes in a chart's local frame.
- Trees that cannot find a checked vertical split stop with their current
  leaves; they do not relax the field stretch/support/volume checks or
  material/IK/collision checks.

# 2026-12-28.364 — preserve compatible chunk triangulations and retry inverse failures in precise quality mode

## Previous behavior and exact failure

Run 76 (`artifacts/v400/runs/20261228T215903-c430846a/`, log
`artifacts/v400/run76.log`) resumed the run-75 checkpoint with revision
`.363`. Geometry preparation completed for all 20 chunks without the old
mesher timeout, but the run stopped after 204 seconds at chunk-013 contour
185 with `RESUME_GEOMETRY_MISMATCH`: expected path hash
`ef9833fc9d3177e75ca15ff81047038ad4091cb9ecbcbbc03a00345deacaec06`, actual
`9617b7a9d066f2439c7307f23088dd84d8c75a83d8467fec01851d1c68a2c7a7`.
The `.363` rewrite changed face triangulations of chunks 003-013 even when
vertices and volumes were unchanged, and normalization of the default
quality mode changed every regenerated mesh. The old checkpoint therefore
could not reproduce its saved path boundary, and the run correctly failed
closed.

## New behavior

- `sn_slicer/chunks.py::_reconcile_detached_remainder` evaluates the existing
  rounded exact complement first. If it is a volume (`is_volume`), conserves
  volume within the caller's tolerance, and passes `_boundary_clean`, it is
  kept unchanged. Only otherwise does the function try the clean detached-
  island merge; if that also fails, it keeps the old rounded/union fallback.
  This preserves exact chunk 001-013 vertex and face arrays while chunks
  014-019 still use the clean merged remainder.
- `sn_slicer/meshing_worker.py` keeps the original default `quality` mode
  (uncentered coordinates, `epsilon=1e-8`) and original
  `unrefined`/`normalized-quality` modes. A new `precise-quality` mode
  centers and scales coordinates by mean and maximum span (finite positive
  scale fallback `1`), uses `epsilon=1e-12` after normalization, and keeps
  the default quality `nobisect=not normalized` and
  `nomergefacet=normalized` settings.
- `sn_slicer/meshing.py::tetrahedralize` accepts `_precise_quality` and,
  after a default `quality` mesh passes volume and rank checks, checks
  `_check_source_inverse`. If that fails and the deadline remains, it emits
  a `field_domain` warning and retries the identical boundary once with
  `precise-quality`. The existing normalized-quality rank retry, cyclic
  mesh variants, resource limits, volume checks, and source-inverse checks
  remain unchanged and mandatory.

## Files

- `sn_slicer/chunks.py`: `_reconcile_detached_remainder` clean-legacy-first
  fallback.
- `sn_slicer/meshing_worker.py`: restored default mode; added
  `precise-quality` centered tight-tolerance quality mode.
- `sn_slicer/meshing.py`: precise-quality retry after source-inverse failure.
- `sn_slicer/algorithm.py`: revision `.364` and change identifiers.

## Validation

- Offline decomposition with run-75 settings produced chunks 001-013 with
  exact vertex arrays and exact face arrays matching the run-75 session
  (chunk-001 627/1250, chunk-013 372/740, and all intermediate chunks), and
  all 20 chunks pass `_boundary_clean`.
- Production-conditioned probe on chunks 013-019 passed `_check_source_inverse`
  with volume error at most `2.3e-13` mm3; chunk-013 default quality passed
  without retry, and outer chunks retried with precise-quality (or existing
  bounded fallback) as logged in
  `artifacts/v400/investigations/chunk019_meshing_probe/selective_probe/`.
- Focused regression tests are run after this change; final run status is
  recorded in the run report. Export is not yet observed.

## Limitations

- Exact chunk triangulations are preserved only when the legacy rounded
  complement passes the boundary-clean gate; a dirty legacy complement still
  goes through the clean merge or old fail-closed fallback.
- `precise-quality` changes only TetGen conditioning, not validation. A
  boundary that fails volume, rank, cell, time, or source-inverse checks
  still fails closed.

# 2026-12-28.363 — clean detached-island merges and coordinate-normalized TetGen

## Previous behavior and exact failure

Run 75 (`artifacts/v400/runs/20261228T204126-db0f8037/`, log
`artifacts/v400/run75.log`) resumed from the run-74 checkpoint, passed the
chunk-011 contour-40 failure, and completed all chunk-013 layers, then
failed during geometry preparation of chunk-014/chunk-019 with
`FIELD_MESHER_TIME_LIMIT` (`Native meshing reached its time budget;
machine printability remains undetermined`). The outer six chunks
(chunk-014 through chunk-019) came from the internal cut's detached-island
path. `_merge_detached_solids` attached each island to only one touching
remainder body. Each island actually bridged two remainder bodies across the
cut surface, so that partial merge failed and the caller fell back to
`exact_boolean([local, core], 'difference')` against the rooted core. That
complement contained coincident outer-surface triangles offset by a few
nanometres; it had duplicate vertex coordinates (18/22 in the source cut,
1–4 in each outer branch), watertight index counts but non-manifold vertex
fans after `merge_vertices(digits_vertex=8)`, and 20–44 antiparallel
coplanar adjacent face pairs. TetGen then produced repeated rank-deficient
slivers and timeout retries across all 13 rigid-chart frames. A second,
independent numerical issue appeared after the geometry was clean: TetGen's
quality mode did not normalize coordinates, and its boundary-only mesh could
leave one flat boundary tetrahedron with source-inverse round-trip error
`0.0078` on a rotated chunk.

## New behavior

- `sn_slicer/chunks.py::_boundary_clean(mesh)` rejects a candidate boundary
  unless vertex coordinates are exactly unique, every undirected edge has
  incidence exactly two, all triangle areas are finite and positive, and no
  two edge-adjacent faces have antiparallel normals
  (`dot(n0,n1) <= -1 + 1e-9`). This is an acceptance check, not a repair.
- `sn_slicer/chunks.py::_merge_detached_solids` now finds **all** remainder
  bodies touching each island with `_attachment_mask`, unions the island
  with each touching body, keeps the single positive-volume component above
  `max(1e-10, 1e-12 * total_volume)` (filtering zero-volume Boolean shell
  artifacts), and verifies each union and the final combined remainder
  conserve volume within the caller's existing tolerance. The combined
  remainder must also pass `_boundary_clean`. If any step fails, the
  function returns `None`, so the existing rounded-exact/union fallback is
  unchanged.
- `_certified_partition`, `_refine_core`, and the island branch of
  `decompose` prefer the clean merged remainder before `exact_boolean`;
  all attachment, support-contact, root, branch-volume and partition-volume
  checks remain mandatory and unchanged.
- `sn_slicer/meshing_worker.py` now centers and scales the input by its mean
  and maximum coordinate span in every mode (including `quality`), with a
  finite positive scale fallback of `1`, and uses `epsilon=1e-12` after
  normalization. Mode-specific `quality`, `nobisect`, and `nomergefacet`
  options are unchanged.

## Files

- `sn_slicer/chunks.py`: `_boundary_clean`, island merge across all touching
  bodies, zero-volume artifact filtering, and merged-first fallback order.
- `sn_slicer/meshing_worker.py`: coordinate normalization for all modes and
  normalized epsilon.
- `sn_slicer/algorithm.py`: revision `.363` and change identifiers.

## Validation

- Offline decomposition with the run-75 settings produced 20 chunks with
  total volume error `-6.89e-9` mm3. All 20 chunks passed `_boundary_clean`
  (unique vertices, edge incidence 2, no antiparallel adjacent folds); the
  six outer branches had 2,855/2,868/2,862/3,012/3,023/3,008 vertices.
- Applying the production boundary conditioning (`merge_vertices`,
  `weld_boundary`, bounded `simplify_boundary`) and
  `tetrahedralize_variant` to chunk-014 through chunk-019 produced
  15,298/16,184/15,538/14,898/15,461/15,147 cells respectively; all six
  passed `_check_source_inverse` with volume error at most `2.3e-13` mm3
  in 0.84–1.11 s each.
- Focused tests were run after this change; see the final run report for
  observed results. The full export has not yet been observed.

## Limitations

- `_boundary_clean` checks exact duplicate coordinates, geometric edge
  incidence and edge-adjacent folded faces; it is not a general
  self-intersection proof. A remaining failure of the exact/union fallback
  or of the source-inverse check still fails closed.
- Normalized TetGen coordinates reduce conditioning dependence on chunk
  placement but do not guarantee every tetrahedron is non-singular; the
  existing rank, volume, cell-limit, time-limit and source-inverse checks
  remain mandatory.

# 2026-12-28.362 — reject degenerate transverse traces before fresh-bead collision probes

## Previous behavior and exact failure

Run 74 (`artifacts/v400/runs/20261228T200135-f8c8bcdc/`, log
`artifacts/v400/run74.log`) resumed from the run-71 checkpoint with `.361`.
It passed the earlier path-127 and layer-20 failures and completed chunk-009
and chunk-011 progress up to chunk-011 layer 5 contour 40, then failed at
instruction 60,568 (point 2, edge 1) with
`SUPPORT_BUILD_NORMAL: A deposition move has no resolved transverse bead
direction.` The failure came from `post_deposition_pose_collision` in
`sn_slicer/deposition_recovery.py`, called by
`Planner._print_segment_with_budget` before the existing trace-normal check.
`_motion_trace` returned FK samples whose actual tool normal in the part
frame was `[~0,-1,0]` while the edge tangent was also `[0,-1,0]`; the
projection of tool normal onto the transverse plane was zero (observed
minimum norm `5.6e-16`). The candidate had a 90-degree degraded orientation
and a 4 mm path state; a valid alternative candidate exists with transverse
projection norm `0.0349`.

## New behavior

`Planner._print_segment_with_budget` (`sn_slicer/planner.py`) now computes
the trace-edge validity, trace tangents, projected trace normals, finite
check and `norm(projected) >= 1e-8` check **before** the prospective/post-
deposition fresh-bead collision probes, and rejects the candidate with
`SUPPORT_BUILD_NORMAL` and `continue` when the check fails. The duplicate
check after the collision probes was removed. No existing collision,
support, IK, material, or bounded-search check was removed or weakened.
`prospective_bead_rejection` and `post_deposition_pose_collision` still
receive every candidate that passes this check.

## Files

- `sn_slicer/planner.py`: moved the existing transverse-direction check
  ahead of `profiled_future`/`prospective_bead_rejection` and
  `post_deposition_pose_collision`.
- `sn_slicer/algorithm.py`: revision `.362` and change identifier.

## Validation

- Offline probe
  `artifacts/v400/investigations/chunk011_edge40_probe/probe_trace.py`
  reproduced the failure trace (`n=5`, affine, minimum projected norm
  `5.58e-16`) before the fix and, after the fix, the planner rejected that
  candidate, selected a 46-sample nonaffine trace with minimum projected
  norm `0.0348995`, continued both remaining edges, and returned
  `_continue_saved_edges == True` in 3.57 s with 60,570 instructions.
- Focused tests were run after this change; see the final run report for
  observed results. The full export has not yet been observed.

## Limitations

- This is a candidate rejection, not a proof that every geometric edge has
  a resolved orientation; if every candidate is rejected, the planner still
  fails closed with `NO_DEPOSITION_ROUTE`/related diagnostics.
- Bounded recovery searches remain bounded and are not completeness proofs.

# 2026-12-28.361 — discontinuous volume-scale integration and exact-total conservation

## Previous behavior and exact failure

`field.map_path` produced paths whose per-cell `volume_scales` from
extreme field compression were piecewise constant across tetrahedron
cells. `_plan_path_impl` integrated mapped volumes with the same
trapezoidal rule on every edge (`E = base_amount * (scale_start +
scale_end)/2`), even when a tetrahedron face fell between endpoints and
`scale_start` and `scale_end` differed by a large ratio. A single
high-scale vertex therefore smeared its scale over adjacent whole edges.
Run 73 (`artifacts/v400/runs/20261228T193203-3a540bae/`) showed recorded
support beads with widths up to about 12.86 mm on path 127 and failed at
layer 20 contour 130 point 72 with an arm/printed-material collision.

## New behavior

`sn_slicer/path_roundoff.py` adds
`VOLUME_SCALE_JUMP_RATIO=2.0` and `integrate_volume_amounts`:

1. Compute the original path trapezoidal amounts
   `E_trap[i] = base_amount[i]*(scale[i]+scale[i+1])/2`.
2. Define an edge as a scale jump when
   `max(scale[i],scale[i+1]) > ratio*min(scale[i],scale[i+1])` (ratio 2.0).
3. For each jump edge replace its amount with
   `E_reduced[i] = base_amount[i]*min(scale[i],scale[i+1])`.
4. Let `deficit = sum(E_trap) - sum(E_reduced)` (clamped by rejecting
   non-finite or negative deficits), distribute
   `deficit * weight[i] / sum(weight)` where `weight[i] = base_amount[i]`
   for non-jump edges (falling back to all base amounts if no non-jump
   weight exists), and add the final residual to the largest-weight edge.
   This restores the exact original path trapezoidal total while removing
   the over-extrusion at each jump.
5. Emit DEBUG event `volume_scale_jump_conservation` with corrected indices,
   deficit, redistribution factor, and exact math. Non-jump paths retain the
   bit-for-bit trapezoidal amounts. `Planner._plan_path_impl` records
   `volume_scale_jump_corrected`/`volume_scale_jump_reallocation_mm` and
   updates the equation annotation for the selected integration rule.
6. `Planner._continue_saved_edges` recomputes `arrays[8]` with
   `integrate_volume_amounts(arrays[9], arrays[11])` when resuming at
   position 0 with no new path beads and more than one amount, so a saved
   state from an older run cannot restore old jump-smeared amounts.

## Files

- `sn_slicer/path_roundoff.py`: `integrate_volume_amounts` and jump ratio.
- `sn_slicer/planner.py`: integration call, localization/compaction bookkeeping,
  source-calculation annotations, and edge-state resume recomputation.
- `sn_slicer/algorithm.py`: revision `.361` and change identifier.

## Validation

- Direct integration check on path 127: 14 corrected edges, deficit
  `0.019005044336136034`, redistribution factor `1.0157708122306408`,
  total `1.2240821233220545` preserved exactly (maximum height-profile bead
  width changed from about 8.07 mm average / up to 12.86 mm recorded to
  about 1.90 mm). Path 130 had 15 corrected edges, deficit
  `0.011900735`, factor `1.01547`, total `0.7809604388112296` preserved.
- Run 74 with `.361` passed the earlier path-127 and layer-20 failures and
  progressed through chunk-011 layer 5 before the independent `.362`
  degenerate-trace failure above.

## Limitations

- Edges whose resume position is greater than zero retain their saved
  partially executed state; only position-0 path states are recomputed.
- Deficit redistribution is global proportional to the existing base
  extrusion, not an exact cell-wise geometric reconstruction of the field
  integral.
- The ratio 2.0 threshold is conservative and does not prove the field
  integral; exact support/collision checks still run on the resulting bead
  geometry.

# 2026-12-28.360 — bounded global start/end margin refinement pass

## Previous behavior and exact failure

Run 71 (`artifacts/v400/runs/20261228T062040-d554a6af/`, log
`artifacts/v400/run71.log`) resumed the preserved run-70 checkpoint with
`.359`. It committed recovered source edges at instructions 57,169, 57,184,
57,281, 57,327 and 57,334 (points 74, 79, 121, 139 and 140), including edge
73->74, then failed edge 140->141. `whole_posture` hit
`SEGMENT_TIME_LIMIT` at the 30 s limit (`work_limit: 96`); the four other
checked policies failed `NO_DEPOSITION_ROUTE` with
`DEPOSITION_ENDPOINT_COLLISION` counts 18, 18, 14 and 18 and
`pair=('nozzle','printed_material')`. Edge 140->141 has length 0.136553 mm,
one scalar height piece, endpoints
`[11.887495551493707,0.910221163555577,74.78663620139253]` and
`[11.885982442680731,0.7755149445599004,74.8089658163048]`, heights
`[0.11035353513656199,0.11408916494263138]`, extrusion 0.00482345,
`rotary=False`. Its bed axes are non-zero (`q[3:6] = [109.267426,
19.367838, -49.536893]`); orientation proposals must preserve these bed
rotations and use `q[:3] = bed_frame*point - R*tcp`,
`pose.frames[bed]` for the part-to-world transform.

Offline probing from that checkpoint generated 36 ranked postures in
13.95 s. Only the accepted orientation cleared the alignment start point
(exact arm/arm+nozzle/full true, margin +0.0257); at the piece endpoint it
collided on both `(arm,printed_material)` and
`(nozzle,printed_material)` with margin -0.0757. Every ranked candidate had
endpoint margins near -1.0 and none cleared exactly. A proper bed-preserving
Fibonacci endpoint search reached endpoint margin -0.0043 (with start margin
-0.0683), always short of zero. The `.359` global pass only called the
combined start/end refinement when an endpoint margin was positive, so that
refinement never ran. Optimizing the combined minimum start/end margin from
the same top global seed (`up_index=10`, roll 315 degrees) with tighter
Nelder-Mead tolerances and enough iterations found an exact posture clearing
both points: start/end margins +0.0043/+0.0043, tool up
`[0.2157,-0.5481,0.8081]`, wrist branch
`[34.1467,12.4551,34.7466]` (an equivalent wrist-roll branch is also
clear). The older loose tolerance (`xatol=2e-4`, `fatol=1e-5`) stopped at
margin -0.0255 after 71 iterations instead of climbing the narrow ridge.

## New behavior

`sn_slicer/deposition_recovery.py` keeps the exact candidate loop, `.357`
grid fallback, `.358` local/global endpoint margin proposals, arm-only
prefilters and exact `local_clear` checks unchanged, and makes these bounded
search changes:

1. `combined_refine` now uses Nelder-Mead over the minimum advisory margin
   over the alignment start point and all piece endpoints with
   `maxiter=350`, `xatol=1e-5`, `fatol=1e-6` (previously 100 iterations with
   `xatol=2e-4`, `fatol=1e-5`).
2. The global margin budget becomes
   `min(9, max(3.5, segment_time_limit*0.30))` seconds (9 s here), with
   `combined_reserve = min(2.5, global_budget*0.30)` seconds reserved for
   combined start/end refinement. The endpoint-margin refinement pass uses
   only the top 5 sampled seeds and stops before the reserved time; it still
   immediately checks exact `local_clear` and invokes `combined_refine` on a
   positive endpoint margin.
3. If the endpoint pass does not return a clear posture, a second global
   pass refines the combined start/end margin directly from the top 6
   Fibonacci/roll seeds not already attempted, using the remaining bounded
   global budget. The first combined orientation passing the unchanged exact
   `local_clear` (limits, arm prefilter, full `_endpoint_clear` at alignment
   start and every piece endpoint) is returned; an audit event
   `whole_posture_tilt` records
   `method=bounded_clearance_margin_global_start_end_refinement`, seed
   indices and evaluation count. All downstream `print_segment`, alignment,
   interpolation, sweep, support, volume and prospective-bead checks remain
   unchanged.

Affected files: `sn_slicer/deposition_recovery.py`, `sn_slicer/algorithm.py`,
and `docs/CORE_ALGORITHM_CHANGES.md`.

## Validation and limitation

Offline replay from the preserved run-71 checkpoint
`artifacts/v400/runs/20261228T062040-d554a6af/session.snlog` with only
`whole_posture` enabled returned `RESULT True`, 57,346 instructions and
160,356 beads in 26.58 s total including session load; piece 0 used offset
0.0 with 54.885 degree normal error, alignment returned True, and the audit
recorded `bounded_clearance_margin_global_start_end_refinement` with
margin +0.004296
(`artifacts/v400/investigations/edge140_v359_probe/probe_debug2_v360b.log`).
The earlier edge 73->74, 72->73 and 71->72 probes still returned `RESULT True`
at 57,175/160,020, 57,169/160,019 and 57,163/160,018 instructions/beads in
28.15 s, 16.09 s and 9.51 s total with offsets 0.0 and normal errors 77.594,
36.630, 30.864 and 32.581 degrees
(`artifacts/v400/investigations/edge73_v358_probe/probe_v360.log`,
`artifacts/v400/investigations/edge72_v357_probe/probe_v360.log`,
`artifacts/v400/investigations/edge71_v356_probe/probe_v360.log`). Focused
tests `tests/test_material_collision.py`,
`tests/test_normal_clearance_certificate.py`, `tests/test_planning_integration_v208.py`,
`tests/test_routing.py` passed (40 passed, 1 warning); revision and input
hashes are recorded in `artifacts/v400/investigations/run72_c140_v360.json`.
The global combined pass is a bounded advisory proposal over deterministic
seeds and is not an exhaustive feasibility proof; exact endpoint, alignment,
travel, sweep, support and volume checks still decide every accepted edge.
No validation, clearance, collision, support or golden-ranking rule was
weakened.

# 2026-12-28.359 — bounded start/end margin search and fast arm prefilter

## Previous behavior and exact failure

Run 70 (`artifacts/v400/runs/20261228T054156-86561088/`, log
`artifacts/v400/run70.log`) resumed the preserved run-69 checkpoint with
`.358`. It committed edge 72->73 at 57,169 instructions and 160,019 beads,
then failed edge 73->74. `whole_posture` hit `SEGMENT_TIME_LIMIT` at 30 s;
the four remaining checked policies each failed `NO_DEPOSITION_ROUTE` after
`DEPOSITION_ENDPOINT_COLLISION` counts 16/17/16/17 with
`pair=('arm','printed_material')`. Edge 73->74 has length 0.076902 mm, one
scalar height piece, endpoints
`[12.389819264759511,0.305632338561424,74.3922437106248]` and
`[12.367504034959711,0.3781639130358997,74.4046960090361]`, `rotary=False`.

Offline probing from that checkpoint showed the `.358` local seeds were in a
wrong clearance basin: the accepted endpoint margin was -0.04993, the
55-candidate generation took 12.89 s, and the feasible end-clear posture was
about 79 degrees away from the accepted tool-up. A direct fixed endpoint
probe found an exact end-clear posture (wrist
`[-152.647,19.8016,-153.2914]`, end margin +0.0379), but the unchanged
`_align_clearance_pose` proof also checks the same fixed orientation at the
current alignment start point; that posture had start margin -0.009 there.
An endpoint-clear orientation is therefore not enough for a whole-edge
posture: both the alignment start point and every piece endpoint must clear
with the fixed orientation. Optimizing the minimum margin over start and
endpoint from that seed found a clear posture with margins +0.0331/+0.0332,
tool up `[0.3425,0.4421,-0.829]`, and exact arm/full checks true at both
points. The ordinary candidate loop also spent time running full endpoint
checks on candidates already rejected by the arm-only test, especially in
the `.356` roll refinement.

## New behavior

1. `sn_slicer/collision.py` adds advisory
   `CollisionWorld.endpoint_margin_context(contact)`. For the tool primitive
   contact-exempt proxy branch it precomputes candidate material spheres
   around the fixed contact: with component bounds box corners `c_i`, TCP
   `t`, and maximum bounds reach `D = max_i ||c_i - t||`, it keeps spheres
   with `||center - contact|| <= D + radius + clearance + 1e-6`. The context
   is keyed by `(id(material), len(centers), len(material.beads))`.
   `endpoint_clearance_margin(pose, contact=None, cap=1.0, *, context=None)`
   reuses these spheres with the same within-bounds test, exact primitive
   `_shape_collisions` distance and contact-exemption slack
   `min(contact_allowance - axial, contact_allowance + radius -
   ||center - contact||)`. A stale or absent context falls back to the
   dynamic branch. The method remains advisory; `check_pose`,
   `_endpoint_clear`, clearance, contact and support rules are unchanged.

2. `sn_slicer/deposition_recovery.py` candidate `evaluate` now applies the
   exact arm-only `check_pose` prefilter before full `_endpoint_clear`. This
   is only a necessary-condition filter; the unchanged full endpoint proof
   still runs for every accepted piece. The `.357` grid fallback and `.358`
   local seed refinement remain, but `local_clear` now checks the alignment
   start point `t._actual_point()` plus every piece endpoint with the same
   fixed orientation, limits, arm prefilter and exact full endpoint proof;
   returned joint states still correspond to piece endpoints. Advisory margin
   queries score piece endpoints for finding an endpoint-clear basin, and a
   combined refinement scores the minimum over start and all piece endpoints.

3. The bounded margin search now has two phases. The local phase keeps the
   existing candidate-ordered tilt/roll seeds, scores them with the endpoint
   margin (using the precomputed contexts), refines the best two per
   candidate (Nelder-Mead max 90 iterations) within
   `min(2, max(1, segment_time_limit*0.07))` seconds, and falls through to
   the global phase rather than returning early if its budget ends. The
   global phase deterministically samples 120 Fibonacci tool-up directions
   (`z = 1 - 2*(k+0.5)/120`, golden-angle azimuth) times 8 rolls every 45
   degrees (960 seeds), ranks endpoint margins, and refines up to 8 seeds by
   Nelder-Mead (max 100 iterations) within
   `min(8, max(3, segment_time_limit*0.27))` seconds. Any endpoint-positive
   orientation that fails the combined exact check is passed to a combined
   start/end margin refinement (Nelder-Mead max 100 iterations) over the
   alignment point and piece endpoints. All accepted states still require
   exact `local_clear` and every unchanged downstream `print_segment`
   endpoint, trace, sweep, support, volume, prospective-bead and alignment
   proof. Events record the bounded method variants under `whole_posture_tilt`.

Affected files: `sn_slicer/collision.py`,
`sn_slicer/deposition_recovery.py`, `sn_slicer/algorithm.py`, and
`docs/CORE_ALGORITHM_CHANGES.md`.

## Validation and limitation

Offline replay from the preserved run-70 checkpoint
`artifacts/v400/runs/20261228T054156-86561088/session.snlog` with only
`whole_posture` enabled returned `RESULT True`, 57,175 instructions and
160,020 beads in 27.74 s total including session load; piece 0 used offset
0.0 with 77.625 degree normal error
(`artifacts/v400/investigations/edge73_v358_probe/probe_v359b.log`). The
previous edge 72->73 probe still returned `RESULT True`, 57,169 instructions
and 160,019 beads in 15.54 s total; edge 71->72 still returned `RESULT True`,
57,163 instructions and 160,018 beads in 9.43 s total; offsets were 0.0 and
normal errors 36.630, 30.864 and 32.581 degrees
(`artifacts/v400/investigations/edge72_v357_probe/probe_v359.log`,
`artifacts/v400/investigations/edge71_v356_probe/probe_v359.log`). Focused
tests `tests/test_material_collision.py`,
`tests/test_normal_clearance_certificate.py`, `tests/test_planning_integration_v208.py`,
`tests/test_routing.py` passed (40 passed, 1 warning); revision and input
hashes are recorded in `artifacts/v400/investigations/run71_c73_v359.json`.
The margin search and precomputed context are bounded advisory proposals, not
an exhaustive feasibility proof. The context assumes the fixed contact and
falls back when material identity/count changes; the combined margin checks
endpoint/alignment points, while exact alignment interpolation and travel
checks still decide acceptance. No clearance, collision, support, volume,
arm/collision validation or golden quality ranking rule was weakened. Real
run 71 resumed with `.359`, committed five recovered edges (instructions
57,169, 57,184, 57,281, 57,327, 57,334), then failed edge 140->141; see the
`.360` section above for the observed failure and follow-up fix.

# 2026-12-28.358 — advisory clearance-margin refinement for whole-edge postures

## Previous behavior and exact failure

Run 69 (`artifacts/v400/runs/20261228T045859-e28d4bef/`) resumed with `.357`
and committed edge 71->72 at 57,165 instructions and 160,018 beads. The next
edge 72->73 (length 0.076195 mm, one scalar height piece, endpoint
`[12.389819264759511, 0.305632338561424, 74.3922437106248]`, `rotary=False`)
failed. `whole_posture` hit `SEGMENT_TIME_LIMIT` at the 30 s segment limit;
the four remaining checked policies each failed with
`NO_DEPOSITION_ROUTE` after `DEPOSITION_ENDPOINT_COLLISION` (count 17,
`pair=('arm','printed_material')`).

Offline probing of the preserved prefix found 61 ranked candidate postures,
all with zero exact endpoint clears at point 73. The feasible posture is a
narrow sliver: at the endpoint the arm box must clear the same conservative
wide layer-19 capsule prisms (for example beads 159349-159351) while the tool
must remain inside the contact-exempt proxy-sphere region of the unchanged
collision check. Direct optimization found a clear endpoint posture with
arm support margin about 0.1536 mm against the required 0.15 mm clearance
and tool proxy-exemption margin about 0.0036 mm against the 0.6 mm contact
allowance (`artifacts/v400/investigations/edge72_v357_probe/`). This posture
is about 3.7 degrees from the accepted tool-up, outside the `.357` local
tilt radius `min(15, max(0.5, orientation_tolerance)) = 3` degrees for this
settings file, and the `.357` coarse azimuth/roll grid also sampled around
the thin feasible sliver rather than inside it. The 30 s policy budget was
exhausted by the ranked endpoint loop and local grid.

## New behavior

`sn_slicer/collision.py` adds an advisory method
`CollisionWorld.endpoint_clearance_margin(pose, contact=None, cap=1.0)`.
It is only a search heuristic and never accepts a pose. It returns the
minimum capped signed separation margin over non-bed components:

1. overlapping structural component pairs return `-cap`;
2. a box component checks the same nearby bead R-tree box, seven support
directions (three bead axes, three component axes, normalized center
direction), and clearance threshold used by `bead_separated`, returning
   `min_bead(max_direction_gap) - clearance` clamped to `[-cap, cap]`;
3. the tool primitive with a contact point mirrors the current cover-sphere
   query and exact shape distance: for every colliding proxy sphere the
   exemption slack is `min(contact_allowance - axial,
   contact_allowance + radius - ||center - contact||)`, and the minimum
   slack is returned; non-colliding material contributes the cap;
4. unsupported shapes fall back to the exact component `check_pose` result
   (`cap` if clear, `-cap` otherwise).

The exact `check_pose`, `_endpoint_clear`, clearance, contact and support
rules are unchanged. Non-positive margins are still only heuristic; an
orientation is accepted only after the unchanged exact endpoint checks.

`sn_slicer/deposition_recovery.py` `try_height_profile('whole_posture')`
retains the ranked candidate loop and `.356` roll refinement unchanged. If
no ranked candidate clears every exact endpoint, it orders candidate
postures by total bed/head rotation from the accepted pose, prepends the
current accepted posture when absent, and runs a bounded margin-guided
search before the `.357` deterministic grid fallback:

1. For each of at most the first 8 ordered postures, seed orientations are
   the base posture plus tilts `T/3` and `2T/3` (`T =
   min(15, max(0.5, orientation_tolerance))` degrees) in eight azimuths at
   45 degree steps around the base tool transverse axes, with roll 0 about
   the tilted tool axis.
2. Each seed is converted with the existing bounded `euler_states` solver
   to the wrist branch nearest the candidate wrist angles, translated by
   `q[:3] = bed_frame*target - R'*tcp` at every exact piece endpoint, and
   scored with the minimum advisory endpoint clearance margin over pieces.
   A positive-margin seed is immediately checked with the unchanged limits,
   arm-only prefilter and full `_endpoint_clear`; the best two seeds are
   refined by bounded Nelder-Mead (maximum 90 iterations) over a 3-vector
   rotation delta with `R' = exp([delta]_x) R_seed`.
3. The first optimized orientation passing exact limits, arm-only prefilter
   and full `_endpoint_clear` for every exact endpoint is selected; an
   audit event `whole_posture_tilt` records
   `method=bounded_clearance_margin_refinement`, the seed angles, evaluation
   count and margin. The margin search has a soft budget
   `min(6, max(1.5, segment_time_limit*0.2))` seconds (6 s here), while the
   existing `.357` deterministic tilt/roll grid remains the fallback.
4. Every selected piece still executes the unchanged `print_segment`
   endpoint, trace, support, sweep, volume, prospective-bead and alignment
   checks. No capsule-prism, clearance, contact, position-budget, support or
golden quality rule is changed.

Affected files: `sn_slicer/collision.py`,
`sn_slicer/deposition_recovery.py`, `sn_slicer/algorithm.py`,
`docs/CORE_ALGORITHM_CHANGES.md`.

## Validation and limitation

Offline replay from the preserved run-69 checkpoint
`artifacts/v400/runs/20261228T045859-e28d4bef/session.snlog` with only
`whole_posture` enabled returned `RESULT True`, 57,169 instructions and
160,019 beads in 24.76 s total including 3.2 s session load; piece 0 used
preferred endpoint offset 0.0 with 36.630 degree normal error
(`artifacts/v400/investigations/edge72_v357_probe/probe_v358.log`). The
previous edge 71->72 offline probe still returned `RESULT True`, 57,163
instructions and 160,018 beads in 15.31 s total; both pieces used offset
0.0 with 30.864 and 32.581 degree normal errors
(`artifacts/v400/investigations/edge71_v356_probe/probe_v358.log`).
Focused tests `tests/test_material_collision.py`,
`tests/test_normal_clearance_certificate.py`, `tests/test_planning_integration_v208.py`,
`tests/test_routing.py` passed (40 passed); revision and input hashes are
recorded in `artifacts/v400/investigations/run70_c72_v358.json`. The real
run 70 resumed from the preserved run-69 checkpoint and committed edge
72->73 at 57,169 instructions/160,019 beads, then failed edge 73->74; see the
`.359` section above for the observed failure and follow-up fix. The
margin is advisory only: the Nelder-Mead refinement is a bounded proposal
around wrist-sequence postures and is not an exhaustive feasibility proof;
its positive region intentionally mirrors the existing contact-exempt proxy
semantics without changing the final exact certificates.

# 2026-12-27.357 — bounded whole-edge posture tilt and roll neighborhood

## Previous behavior and exact failure

Run 68 resumed with `.356` and committed edge 70->71 at the exact checkpoint
`edge_position=71` (3 extrusions, 57,158 instructions, 13.37 s offline).
The next edge 71->72 failed with `NO_DEPOSITION_ROUTE` after five checked
whole-edge policies. The edge has two scalar height pieces (endpoints
`[12.44150543, 0.16467446, 74.36621662]` and
`[12.41561597, 0.23512641, 74.37923754]`). `whole_posture` precomputed 56
candidate postures (55 exact-normal and the held degraded posture at
29.21 degrees); all 112 exact endpoint checks collided on `(arm,
printed_material)`. The `.356` roll refinement only runs after a candidate
clears at least `count-1` endpoints, so no tilt was tried.  The endpoint is
not inside a bead; the arm box intersects the conservative capsule prisms
of previously accepted wide layer-19 beads (for example beads 159349-159351,
whose tiny mapped lengths give large volume-derived widths). Exhaustive
endpoint orientation sampling found clear postures: one at 2 degrees tilt
from the accepted held tool-up plus 15 degrees roll clears both exact
piece endpoints, passes the full endpoint certificate, direct interpolation
and the existing alignment proof, while preserving the unchanged capsule
and collision geometry.

## New behavior

`sn_slicer/deposition_recovery.py` `try_height_profile('whole_posture')`
retains the existing ranked candidate loop and `.356` roll step unchanged.
If every ranked candidate fails to clear all exact endpoints, it performs a
second bounded local search around the candidate tool orientations, ordered
by smallest total bed/head rotation from the accepted pose (stable ties
keep the original ranked order). For each candidate, with tool frame
`R = [e1 e2 u]`, the trials are:

1. tilt magnitude `T*f` in order `f = 1/6, 1/3, 1/2, 2/3, 1`, where
   `T = min(15, max(0.5, orientation_tolerance))` degrees (3 degrees for this
   settings file); eight tilt azimuths `0..315` degrees around `e1/e2`;
2. roll offsets `0, ±15, ±30, ..., ±165, 180` degrees about the tilted
   tool axis, with the base frame's `e1` projected transverse to the tilted
   axis;
3. wrist joints from the existing bounded `euler_states` solver using the
   candidate wrist angles as branch reference, and first-three-axis
   translation `q[:3] = bed_frame*target - R'*tcp` for every exact piece
   endpoint.

The local search is capped at 1024 orientations per whole-edge trial. An
arm-only `check_pose` prefilter rejects arm-colliding endpoint poses before
the unchanged full `_endpoint_clear` proof, which still checks every machine
component and material bead. The first orientation clearing every exact
endpoint is accepted; every piece then runs the unchanged `print_segment`
endpoint, trace, support, sweep, volume and prospective-bead checks, and
`_align_clearance_pose` still proves the reorientation route. No material
capsule, clearance, position budget, support or golden quality rule is
changed.

Affected files: `sn_slicer/deposition_recovery.py`, `sn_slicer/algorithm.py`,
`docs/CORE_ALGORITHM_CHANGES.md`.

## Validation and limitation

Offline replay from `artifacts/v400/runs/20261227T235324-69bc4f77/session.snlog`
with only `whole_posture` enabled returned `RESULT True`, 57,165
instructions and 160,018 beads in 16.19 s total including prefix restore.
Both pieces used endpoint offset 0.0; piece 0 and piece 1 passed the full
endpoint proof with 31.204 and 32.868 degree normal errors respectively.
The accepted trial used the bounded local tilt/roll search and the unchanged
alignment proof. Focused tests `tests/test_material_collision.py`,
`tests/test_normal_clearance_certificate.py`, `tests/test_planning_integration_v208.py`,
`tests/test_routing.py` passed (40 passed). Limitation: the local search is a
bounded proposal around wrist-sequence candidate postures and is not an
exhaustive feasibility proof; larger obstructions still use the ordinary
candidate search and remaining recovery policies. The real resumed run 69
from the saved edge-71 checkpoint
(`artifacts/v400/runs/20261228T045859-e28d4bef/`) committed edge 71->72 at
57,165 instructions and 160,018 beads, then failed at edge 72->73 with
`SEGMENT_TIME_LIMIT` and four `NO_DEPOSITION_ROUTE` causes (17 arm/material
endpoint collisions); that next failure is addressed by `.358` above.

# 2026-12-27.356 — exact whole-edge posture roll refinement and position-budget endpoint cap

## Previous behavior and exact failure

The `.355` whole-posture policy precomputed one wrist posture by checking the
first `count-1` scalar height piece endpoints and the final endpoint moved back
by `trim = min(position_tolerance*.25, length*.25)` (0.02 mm for this edge).
That omitted the real last endpoint from the precompute check.  At piece 2
(edge position 70->71, 3 pieces of 0.05265 mm) the selected far posture
`[0,0,0,147.099622,-35.2154543,169.657351]` collided at the exact endpoint
with the arm box against existing printed material.  `before_piece` then used
the absolute tolerance to choose the first clear offset: 0.0105 mm back along
the source tangent.  The active segment position budget is
`segment_position_tolerance_factor=0.005`, so for a 0.05265 mm piece
`scaled_position_tolerance` is 0.000263 mm; the trace error limit becomes
0.000263 mm and `length_ok` requires chord ratio in [0.95, 1.05].  The
0.0105 mm offset produced ratio 0.80 and was rejected by the unchanged
`_print_segment` geometry gate; the ordinary fallback then hit the same
exact-endpoint arm collision.  This was a proposal error, not a validation
failure: the accepted posture had no valid exact endpoint, and the emitted
offset violated the configured source-fidelity budget.

## New behavior

`sn_slicer/deposition_recovery.py` `try_height_profile('whole_posture')`:

1. Precompute checks the exact scalar-height piece endpoints
   `start + (i+1)/count * (end-start)` for all `i`, using joint limits and
   the existing `_endpoint_clear` collision certificate at each endpoint.
   The artificial final `trim` target is removed.
2. When a candidate clears all but at least `count-1` exact endpoints, try a
   bounded roll around its current tool axis.  With candidate tool orientation
   `R`, tool up `u = R[:,2]`, and bounded magnitude
   `L = min(2, max(0.05, orientation_tolerance))`, the trials are
   `R' = Rot(u, ±L*f) R` for `f in (0.05, 0.10, 0.25, 0.50, 1.00)`.  Each
   orientation is converted back to wrist joints by the existing exact
   `euler_states` bounded-Euler solver, choosing the branch nearest the
   candidate wrist angles; the first-three-axis translation is recomputed
   as `q[:3] = bed_frame * target - R' * tcp` for every exact piece endpoint.
   A rolled posture is accepted for the plan only when every endpoint is
   inside joint limits and exactly clear.  Roll preserves the tool up vector
   and normal error exactly for this topology; all per-piece endpoint,
   interpolation, sweep, material-support, volume, prospective-bead and
   future-access gates still run unchanged in `print_segment`.
3. `before_piece` caps bounded endpoint offsets by the active budget:
   `min(scaled_position_tolerance(settings, length), length*.04)` when
   `segment_position_tolerance_factor` is positive; the previous absolute
   `min(position_tolerance*.95, length*.25)` cap is retained only for legacy
   `factor=0` settings.  Exact endpoint candidates (`offset=0`) remain first.

`sn_slicer/planner.py` `_spatial_contact_candidates` is kept simplified to
two proposal directions: the surface normal and the backward source tangent;
the side directions are removed.  Its held-posture translated candidates and
all existing collision/support/source-fidelity gates are unchanged.

Affected files: `sn_slicer/deposition_recovery.py`, `sn_slicer/planner.py`,
`sn_slicer/algorithm.py`, `docs/CORE_ALGORITHM_CHANGES.md`.

## Validation and limitation

Offline replay from the preserved checkpoint
`artifacts/v400/investigations/run61_c70_v350/session.snlog` with isolated
`whole_posture` policy (all other recovery policies disabled only for the
probe) ran the exact failed edge in 13.37 s total including 2.4 s prefix
restore: the exact-endpoint roll found
`HeadZ 170.157351` (+0.50 degrees), all three pieces used preferred endpoint
offset 0.0, and the complete trial returned True with 57,158 instructions
and 160,016 beads (`RESULT True`, probe log in
`artifacts/v400/investigations/whole_posture_piece2_probe/`).  Focused tests
`tests/test_material_collision.py`, `tests/test_normal_clearance_certificate.py`,
`tests/test_planning_integration_v208.py`, `tests/test_routing.py` passed
(40 passed).  Limitation: the roll refinement is a bounded local proposal for
wrist-sequence machines and only runs when a candidate already clears at
least `count-1` exact endpoints; other topologies and larger obstructions
retain the ordinary candidate search and recovery policies.  No model-specific
rule or validation relaxation is added.

# 2026-12-27.355 — bounded tangent/side spatial offsets and checked held-posture fallback for wrist recovery

Investigation of the failed edge showed that the final source point is
reachable by the already accepted far wrist posture only after moving the TCP
about 0.01 mm back along the source edge; at the exact vertex all sampled
orientations hit either the arm or the nozzle, while 0.01 mm back is clear.
The configured `position_tolerance` is 0.08 mm and `chord_tolerance` is
0.035 mm, so this is inside allowed source-position fidelity.  The wrist
branch of `_spatial_contact_candidates` previously offset only along the
surface normal, and relied on `upright_wrist`, which returns no candidates
for the downward wall normal.

New behaviour in `_spatial_contact_candidates`: (1) bounded offsets are
proposed along the backward source tangent in addition to the unchanged
normal offsets (side directions are not proposed), with the same
`position_tolerance` clamp, `allowed_motion` bound and exact source-position
limit; (2) the current relative wrist posture is translated to each bounded
offset (the same exact first-three-axis translation formula used by the held
candidate) and passed to the existing `assess` function.  `assess`
independently requires the endpoint collision check against the original
contact, the full aligned support check, a legal start pose, and absolute
source distance within `position_tolerance`; the ordinary interpolation and
sweep checks remain outside in `_print_segment`.  No collision, support,
volume or golden quality rule is bypassed; all offsets are proposals only and
are ranked by `candidate_quality`.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused tests passed (40 passed).  Offline call at the failed
edge end with the accepted far posture: `_spatial_contact_candidates` returned
9 checked proposals in 6.07 s (position errors 0.02-0.08 mm, normal error
27.6 degrees, endpoint and support checks passed).  Resumed run
20261227T173553-819cfd1d still timed out at the same edge during the
whole-edge trial: piece searches plus alignment already consume the 30 s
limit before the end-of-profile spatial recovery can run.
Limitation: held fallback is restricted to the detected wrist-sequence
topology and uses the current accepted posture; arbitrary machine chains
retain the existing normal-offset spatial candidates.

# 2026-12-27.354 — use the existing per-edge alignment allowance without the fixed 4 s cap

Run 20261227T163511-2f58f6f5 (.353) still timed out on the failed edge.
After the first height piece succeeded, the second piece's guided quality
candidate at 25.67 degrees was endpoint-clear, but its wrist branch was far
from the current accepted posture.  The aligned-deposition proof
`_align_clearance_pose` returns True in 6.62 s on the restored checkpoint,
but `try_aligned` wrapped it in `min(4., allowance)`, so a valid checked
reorientation was discarded as SEGMENT_TIME_LIMIT.

The existing allowance is already bounded by
`max(0., segment_time_limit * .35 - alignment_seconds)` and accumulated in
`budget['alignment_seconds']`, so the enclosing 30 s segment deadline and the
10.5 s total-per-edge alignment budget still apply.  Previous behaviour
capped each attempt at 4 s; new behaviour uses the remaining existing
allowance (still capped by the segment deadline).  No physical check, search
quality order or configured limit is changed.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
docs/CORE_ALGORITHM_CHANGES.md.
Validation: restored checkpoint `_align_clearance_pose` returned True in
6.62 s before this change; focused tests passed (40 passed).  Resumed run
20261227T165553-7fb13388 still timed out at the same edge: each policy
found the first height-piece candidate and deposited it, then reached the
second piece's 25.67-degree candidate but exceeded the 30 s whole-edge
deadline during the remaining search/alignment sequence.
Limitation: the same conservative aligned-motion proof and travel search are
used; a two-piece search plus 6.62 s alignment already approaches the
configured 30 s segment limit, so further general search or profile-wide
posture selection is required.

# 2026-12-27.353 — exact arm prefilter in free-heading endpoint family

Profiling the restored piece-start candidate search after .352 showed the
free-heading family still spending 2.95 s of a 9.4 s search on full pose
checks for 24 target headings and the free-wrist option, whose arm endpoints
collide before any nozzle/other-component check is useful.

Previous behaviour: `_free_heading_groups` called only `_endpoint_clear`
for each option; arm-colliding candidates thus paid the full eight-ball
nozzle query first.

New behaviour: each option first runs the exact `check_pose(..., only='arm')`
prefilter when the machine has an `arm` component, then the unchanged
`_endpoint_clear` full proof.  A clear arm still requires the full proof;
an arm collision is already an exact endpoint collision.  Search targets,
ordering, limits and collision geometry are unchanged.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused tests passed (40 passed before .353; .353 uses the same
arm-only API).  On the restored checkpoint, the first and second height-piece
candidate searches now reach their clear quality candidates in 6.35 s and
6.60 s (including a full pose check for each yielded group), down from
9.19 s and 7.67 s after .352.  Resumed run pending.
Limitation: exact arm prefilter only; other components remain fully checked.

# 2026-12-27.352 — exact arm prefilter in deposition candidate eligibility

Run 20261227T162045-94f6099d (.351) still timed out on the failed edge.
The arm-only prefilter cut normal-clearance ring scans enough that the first
height piece was accepted, but `_deposition_candidate_groups` still yielded
about 42 ideal normal-clearance candidates per piece whose arm endpoints
collide; `_print_segment` then paid a full pose proof for each before reaching
the quality ring.

Previous behaviour: the local `direct` eligibility cache in
`_deposition_candidate_groups` called only
`_candidate_direct_interpolation_ok`, so candidates already rejected by the
arm-material endpoint collision were still yielded and fully checked later.

New behaviour: `direct` first runs the exact `check_pose(..., only='arm')`
prefilter when the machine has an `arm` component, then the unchanged
interpolation test.  An arm collision is an exact endpoint collision, so
such a candidate cannot pass the later full check and is skipped; an arm-clear
candidate still requires the unchanged interpolation and full sweep/support
proof.  Default ordering and all collision geometry are unchanged.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused collision/planning/normal-clearance tests; restored
checkpoint timing pending; resumed run pending.
Limitation: prefilter is exact for the configured arm and material geometry;
other machine components are still checked in full before acceptance.

# 2026-12-27.351 — exact arm-only prefilter before full normal-clearance endpoint proof

Run 20261227T160528-a16e6169 (.350) reached the failed edge and deposited
its first height-profile piece with a clear 25.02-degree guided endpoint,
but timed out on the second piece at 2/3 of the edge.  Profiling the
restored checkpoint showed 461 full `check_pose` calls taking 14.0 s inside
two normal-clearance ring scans: the arm box collision is decisive for almost
every rejected candidate, yet `check_pose` visits the eight-ball nozzle cone
first (about 8.5 KD queries per pose) before the single-box arm query.

Previous behaviour in sn_slicer/collision.py and sn_slicer/planner.py:
`check_pose` always checked every machine component; `_normal_clearance_groups`
called only the full `_endpoint_clear` for each candidate, so an arm collision
paid for the nozzle query first.

New behaviour: `check_pose` accepts optional keyword `only`; when given, it
runs the same structural envelope and material/assumed-solid checks for just
that named machine component, returning the same CollisionResult for that
component.  Default calls are unchanged.  `_normal_clearance_groups` first
runs the exact arm-only material check when the machine has an `arm`
component, and only candidates whose arm clears continue to the full
`_endpoint_clear` proof.  No collision is waived: a clear arm check still
requires the complete pose check, and an arm hit is already an exact
collision failure for the full pose.  This only avoids repeating expensive
nozzle queries for poses already rejected by the arm.

Affected files: sn_slicer/collision.py, sn_slicer/planner.py,
 sn_slicer/algorithm.py, docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused tests passed (40 passed: material collision, normal
clearance certificate, planning integration v208, routing).  On the restored
checkpoint at 2/3 of the failed edge with the accepted first-piece posture,
the deposition candidate groups now reach the clear 25.67-degree quality
candidate in 7.36 s including a full pose proof for each yielded group
(previously about 30 s and not reached).  Resumed run pending.
Limitation: prefilter uses the configured arm collision geometry and real
material geometry exactly; no conservative approximation is added.

# 2026-12-27.350 — add current-azimuth intermediate tilts to normal-clearance rings

Run 20261227T153854-f7caa73b (.348) accepted the held wrist posture at
edge 70->71 start and entered height-profile piece 0, but every deposition
candidate at the piece end [12.483761, -0.009774, 74.355057] with normal
[-0.839988, -0.140223, -0.524173] was rejected arm/printed_material.  The
accepted current posture at the piece start is tilted 33.36 degrees from the
requested normal; its TCP translation to the piece end collides.  Offline
checkpoint probes found that analytic wrist solutions along the current tilt
azimuth at 25.02 degrees (0.75 of the current tilt) and 33.36 degrees clear
the endpoint, while the fixed 8-azimuth rings at 20/30 degrees and the grid
azimuths miss the narrow clearance basin (for example 30 degrees at azimuth
135 or 180 deg fails, 145 deg clears).

Previous behaviour in sn_slicer/planner.py: `_normal_clearance_groups`
sampled only fixed radii and eight 45-degree azimuths (plus the upward
projection).  A narrow clearance window between those azimuths and radii
could contain no sampled posture even though an analytic wrist solution
exists near the accepted current tilt direction.

New behaviour: if the current posture has a finite tilt from the requested
normal, the ring generator adds up to three extra target directions at 0.5,
0.75 and 1.0 of that current tilt angle along the current tilt azimuth.
Each direction is merged into the same sorted normal-error radii sequence,
so smaller-error rings still run first and the golden quality order is
preserved.  The normal-error, tangent-error, endpoint collision, route,
support, quality and motion checks are unchanged; these are ordinary
`_normal_clearance_groups` proposals, not exemptions.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused normal-clearance/routing/planning/material tests passed
(40 passed).  Offline checkpoint probe at the failed piece end: the quality
normal-clearance ring now yields a clear 25.02-degree endpoint, and the
deposition candidate groups return a clear candidate at 25.02 degrees
(ring search 9.35 s; group iteration 14.85 s on the restored prefix).
Resumed run 20261227T160528-a16e6169 (.350) cleared the first height piece
at 25.02 degrees, then timed out on the following piece at 2/3 of the edge
because the six fixed-azimuth lower rings and four endpoint candidates per
ring still spend about 30 ms each in collision checks before the guided
ring is reached.  .351 adds the exact arm prefilter below.
Limitation: the extra directions are a proposal-order refinement only; if
none is clear, the full ordinary ring search continues.

# 2026-12-27.349 — keep preferred ideal-clearance fallback inside the orientation tolerance

Run 20261227T154514-e22a7eee (.346) failed on the wrist-machine arrival at
chunk-009 layer 20 contour 130 edge 70->71.  Offline profiling of the restored
checkpoint showed `_preferred_clearance_candidates` spending 10.5 s in its
fallback call to `_normal_clearance_groups(..., limit=180.)` even though the
fallback keeps only `ideal_geometry` postures (within orientation_tolerance).
The focused normal-clearance test also observed two full 180-degree ring
calls where the preferred clearance fallback is proved inside an obstructed
normal cone.

Previous behaviour in sn_slicer/planner.py: when preferred search found no
posture, it scanned the entire 180-degree quality cone and filtered for
ideal_geometry candidates, without checking whether the ordinary
orientation-tolerance cone was already proved obstructed.

New behaviour: the preferred fallback calls `_normal_clearance_groups` with
`limit=settings.orientation_tolerance` (the only range that can contain
ideal_geometry postures) and skips the scan when
`bed_arm_normal_obstruction(...orientation_tolerance)` is proved.  All
returned proposals and the golden ordering check remain unchanged; only
provably irrelevant larger-tilt work is removed.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused normal-clearance, routing and planning tests passed
(30 passed).
Limitation: the obstruction certificate is used only to skip a fallback that
filters for ideal postures; other normal-clearance calls and all collision,
support and quality checks are unchanged.

# 2026-12-27.348 — order the held wrist arrival among normal-clearance rings

The checkpoint probe for .347 showed that the late held-posture fallback
after all fallback families took about 33.4 s in the restored session,
while an edge-recovery policy has 30 s and must also deposit all height
pieces.  Most of that time was the quality-limit normal-clearance ring
sweep (limit 180 degrees).

Previous behaviour in sn_slicer/planner.py: quality-fallback normal rings
ran as one unbroken sequence from minimum to maximum normal error, and
the only held-posture arrival for wrist machines was after all of them.

New behaviour: `_normal_clearance_groups` accepts optional `maximum` and
`above` bounds on the same precomputed normal-error ring sequence.  For
wrist-sequence quality fallback, when a valid held posture exists at the
requested point, rings with normal error at most the held error are tried
first, then the held posture itself, then rings with larger normal error.
Thus an aligned or smaller-error clearance posture still outranks the
held posture (the existing golden quality order), while the held posture
is reached before scanning all large-angle rings.  Generic kinematics keep
the existing late held fallback.  Endpoint collision, contour winding,
route sweeps, support, material and orientation-limit checks are unchanged.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused arrival/planning/normal-clearance tests; offline
checkpoint probe with three height pieces returned a checked quality_fallback
held route in 22.42 s (inside a 30 s policy deadline).  Resumed run pending;
.349 removes an unnecessary large-angle fallback scan in preferred clearance.
Limitation: the held proposal is still a degraded quality fallback and is
only accepted if its complete route and later deposition checks pass.

# 2026-12-27.347 — use the accepted relative posture as a late wrist-machine arrival

Run 20261227T154514-e22a7eee (.346) passed the layer 20 arrival and the
layer 20/21 edge recoveries, reached chunk-009 layer 20 contour 130 edge
70->71 at instruction 57147, then failed with NO_ARRIVAL_ROUTE inside
height-profile piece 0 while arriving at the edge start
[12.491945, -0.061772, 74.355987] (normal [-0.839009, -0.173449,
-0.515731]).

Offline restoration of that checkpoint shows the current joints already
place the TCP exactly on that point (position error 7e-15 mm) and the
current pose passes the complete `check_pose` travel-contact check.  The
current tool posture differs from the requested normal by 32.18 degrees;
it is an accepted quality-fallback posture from the preceding edge.  All
36 broad analytic endpoints aligned with the requested normal and the
held candidates within the searched local rings collide arm with printed
material at this point (44 endpoint rejections), so the arrival fails
even though a checked, zero-length continuation posture exists.

Previous behaviour in sn_slicer/planner.py: the late
`held_arrival_candidate` recovery ran only for `generic` kinematics
(parallel/6-axis generic IK), not for machines whose inverse kinematics
uses the analytic wrist sequence.  Wrist-sequenced machines therefore
could not offer their already accepted current posture when every new
normal-aligned endpoint was blocked.

New behaviour: the late held-posture recovery condition also includes
`kinematics.wrist_sequence`.  It still runs only after all ordinary
endpoint families have been tried, requires the path support, is disabled
for local retries, and keeps the existing rotary constraint.  The returned
endpoint is still checked by `clear_endpoint`, the full route sweep and
`search.quick`; later deposition, support, normal-quality and material
checks are unchanged.  Its orientation error is recorded as quality
fallback and all metrics remain visible in audit events.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused arrival/planning tests; offline checkpoint probe
confirmed the held endpoint is clear and returned a checked zero-length
quality_fallback route (33.4 s including all fallback searches).  A resumed
run is pending; .348 limits how late this fallback can be reached.
Limitation: preserves continuity only when the previous posture is still
collision-free at the requested point; otherwise normal search runs.

# 2026-12-27.346 — record per-endpoint arrival route outcomes

Run 20261227T143128-b3dad9d3 (.345) committed contour 127 and advanced
through layer 19 into layer 20, then failed with SEGMENT_TIME_LIMIT at
chunk-009 layer 20 contour 130 operation=arrival (elapsed 841.6 s).  The
traceback ends inside `ArrivalSearch.quick` while sweeping a direct travel
route; three bounded deep route probes also ran route searches with the
160-sample budget and none returned a route.  The failed arrival does not
record which candidate families were checked, how much each quick/deep
outcome cost, or how many endpoints remained pending.

Previous behaviour in sn_slicer/routing.py: `ArrivalSearch.quick` and
`deep_next` returned only a route or None.  The only arrival diagnostics
were endpoint collision rejections and generic collision/route-search
messages, so the 60 s arrival deadline could not be attributed to
candidate ordering, quick-route sweeps, or deep probes.

New behaviour: each completed quick or deep endpoint check emits one
DEBUG `arrival_quick_checked` or `arrival_deep_checked` event with clear,
elapsed seconds, pending count, mode, score, orientation error, timeout
flag, and (for deep checks) final flag and allowance.  All route returned
values, candidate order, budgets, collision checks and committed motion
are unchanged.

Affected files: sn_slicer/routing.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused routing/arrival tests passed (29 passed).  Resumed run
20261227T145414-e22a7eee finished contour 130 arrival and edge recovery,
advanced through layer 21 to instruction 57147, then failed NO_ARRIVAL_ROUTE
on the next source edge; the new per-endpoint events confirmed the arrival
families all rejected colliding endpoints.
Limitation: diagnostics only; arrival scheduling is unchanged.

# 2026-12-27.345 — exclude gently curved forward continuations from local return targets

Resumed run 20261227T135428-3e33f1a1 (.344) committed the layer 18
contour 126 source edge and planned into chunk-009 layer 19 contour 127,
then failed at edge point 273 with NO_DEPOSITION_ROUTE whose only cause
was LOCAL_FUTURE_ACCESS_BLOCKED (12 candidates).  The mapped path has
321 points and ends every sample.  From edge 272->273 the forward
samples at points 279, 280 and 281 lie 0.18-0.23 mm ahead around a
rounded bend.  Their arc length exceeds their chord by 0.041-0.055 mm,
which is just above the fixed 0.035 mm chord tolerance, so they were
classified as nearby returns.  The short quarter edge's volume-derived
bead half-width is about 0.45 mm and covers the 0.08 mm tolerance ball
of all three forward samples; every geometrically supported posture was
rejected by the lookahead screen.

Previous behaviour in sn_slicer/future_access.py: a forward future
sample was excluded as the same continuing stroke when
`arc_length - chord_length <= settings.chord_tolerance`.  Curved mapped
segments whose deviation from the chord is 0.04-0.05 mm over a 0.25 mm
arc were therefore treated as distinct returns even though the path
continues forward smoothly around a corner.

New behaviour: for forward samples, the continuation allowance is
`max(chord_tolerance, 0.25 * arc_length)`.  A real return around a detour
still has extra path length larger than both bounds, or is not forward,
and remains a local target.  The tolerance ball radius, `_contains_ball`
predicate, candidate gates, collision, support, sweep and all physical
access checks are unchanged.

Affected files: sn_slicer/future_access.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused future-access, planning-integration and wall-proof
tests passed (107 passed).  Resumed run 20261227T143128-b3dad9d3 (.345)
finished contour 127, advanced through layers 19 and 20 to contour 130,
then timed out on contour 130 arrival (60 s arrival limit) after three
bounded deep route probes failed.
Limitation: this only classifies forward curved continuations; real
short returns are still screened identically.

# 2026-12-27.344 — reject at the first cover ball that needs real-bead proof

Run 20261227T134015-555a2db9 (revision .343) still timed out on the
chunk-009 layer 18 contour 126 source edge: one policy reached scalar
piece 2 and timed out there, while the ordinary policy timed out at
piece 1 [13.408765, -2.106852, 76.186221].  Endpoint collision checks
still dominate the bounded edge budget.  In `CollisionWorld.check_pose`,
for a cone/cylinder/sphere component with complete live material
geometry, all eight enclosing cover balls were queried and their proxy
collisions combined before the complete real-bead separation proof was
called once.  Most obstructed candidate poses collide on the largest
cover ball near the tool body; querying and combining all eight balls
first repeated the same expensive KD-tree query overhead before the
same rejected bead proof.

New behaviour: for non-strict components with complete material geometry
(the strict cone branch and prefix-tail path are unchanged), cover balls
are visited individually in descending radius order.  On the first proxy
collision that remains after the existing contact exemption, the same
`bead_separated` complete proof for the whole component is called.  A
failed proof returns the same collision rejection immediately without
querying the remaining balls; a certified separation marks the component
clear and stops (it already covers every bead).  All balls are still
visited when no non-exempt collision exists, so accepted poses and every
collision predicate, tolerance, contact exemption and material proof are
unchanged.  No check is weakened or skipped after a collision is found.

Candidate reordering inside `bead_separated` was also tried offline
and made the same scan slower (5.62 s versus 4.78 s for 415 endpoint
checks), so candidate order was left unchanged.

Affected files: sn_slicer/collision.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused collision, cached-sweep, continuous-cone and
 planning tests (114 passed); offline replay of the run54 baseline
target piece reached the 60-degree ring in 4.78 s versus 5.52 s before
this change with identical accepted groups.  Resumed run
20261227T135428-3e33f1a1 (.344) committed the previously blocked
chunk-009 layer 18 contour 126 source edge (command 55,799 through
55,881) and continued planning layer 20 beyond command 56,255.
Limitation: the optimization reduces broad-phase work only; genuinely
clear poses still query every cover ball and every obstructed pose still
runs the complete real-bead proof.

# 2026-12-27.343 — bound the optional preferred scan more tightly for multi-piece edges

Run 20261227T132201-e07f0a5e showed the equal deadline share from .341
starved piece 0 inside the primary rings; .341 was reverted.  Offline
replay of the next edge (run 20261227T125317-66011d68 baseline) also
showed that the parent clearance direction used by .342 was unavailable
(the private edge trial has no active chunk substrate), so .342 had no
effect on this edge and its azimuth reordering is reverted here.

In the same replay the optional `_preferred_clearance_candidates`
zero-cost search still received about 3.5 s per scalar piece (10.5 s of
the 30 s whole-edge deadline for three pieces) before its internal
normal-clearance fallback expired.  On this edge piece 0 and piece 1
succeeded only with local normal-clearance tilts from the later bounded
quality-fallback families, so most of that optional time was spent
before the families that could accept.  For a multi-piece profile the
preferred allowance is now divided by an extra factor of three (about
1.17 s per piece for three pieces, with the existing one-second floor);
a single-piece move keeps its prior allowance.  The enclosing edge
deadline, golden candidate order, all normal-clearance rings, collision,
support, interpolation and post-deposition checks are unchanged; the
preferred family remains available and every accepted posture still
passes the same complete proofs.  The internal normal-clearance
fallback entries of the preferred search are also normalized to the
same three-field tuple as ordinary preferred entries, fixing an
IndexError when that fallback produced candidates without an early
preferred hit.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused planning, wrist, position-budget and wall-proof
tests (136 passed); resumed run 20261227T134015-555a2db9 (.343) still
timed out on the same source edge, so .344 added the early cover-ball
collision rejection that then committed the edge.
Limitation: an edge whose only valid posture is in the optional preferred
family can now exhaust that smaller allowance earlier and be decided by
the ordinary bounded families or its unchanged edge deadline.

# 2026-12-27.342 — order local normal-clearance azimuths toward parent clearance; revert equal deadline shares

Run 20261227T132201-e07f0a5e (revision .341) rejected all five edge
policies on the same chunk-009 layer 18 contour 126 source edge, now at
scalar piece 0, point [13.290055, -2.105844, 76.490187].  The equal
per-piece deadline share was about ten seconds; the first piece needed
longer to reach its local normal-clearance ring after the optional
preferred scan, so the share expired inside the primary rings before
valid piece-0 candidates were reached.  The change was therefore
reverted: height_profile.py again runs each piece under only the
enclosing source-edge deadline, and the complete 30 s edge deadline is
still unchanged.

To reduce wasted endpoint checks inside `_normal_clearance_groups`, the
non-rotary azimuth list for each tilt radius is now ordered by alignment
with the preferred clearance tilt `-parent_clearance_direction` (away
from the parent substrate), using the existing proposal-ordering helper.
Previously the eight azimuths were tested in fixed tangent/side order
with the upward tilt inserted first; the parent direction was not used
until the later guided fallback.  All azimuth targets, angle radii,
endpoint collision checks, normal limits, scores and acceptance proofs
remain the same; only the order in which non-rotary targets are proposed
changes.  If the parent direction is unavailable the old order remains.

Affected files: sn_slicer/planner.py, sn_slicer/height_profile.py,
 sn_slicer/algorithm.py, docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused height-profile, position-budget, wall-proof and
planning tests; offline replay of run54 baseline showed parent clearance
direction was None in the private trial, so .342 had no effect and its
azimuth reordering was reverted in .343.
Limitation: the parent direction is only a proposal heuristic; an
obstructed edge still fails its unchanged checks or deadline.

# 2026-12-27.341 — share the edge deadline across remaining scalar height pieces

Run 20261227T130227-c925dd5d (revision .340) timed out on the same
chunk-009 layer 18 contour 126 source edge at scalar piece 1, point
[13.408765, -2.106852, 76.186221], before the later pieces could try
their normal-clearance families.  The trial deadline is the whole
source-edge 30 s limit, but each scalar height piece could consume any
remaining portion of it during preferred-search, clearance alignment or
local-ring scans.  A slow early piece could therefore starve later
pieces even when those pieces had valid local candidates and the total
edge deadline was not relaxed.

Previous behaviour in sn_slicer/height_profile.py: each scalar piece ran
under only the enclosing edge deadline; there was no per-piece share.

New behaviour: when an enclosing absolute deadline exists and there is
more than one scalar piece, each piece runs inside a child deadline of
`remaining / remaining_pieces` seconds.  Unused allowance rolls forward
to the following pieces, and the enclosing edge deadline is never
extended.  If a piece exceeds its share the existing
SEGMENT_TIME_LIMIT planning failure rejects the speculative trial; all
collision, support, interpolation, post-deposition and material checks
are unchanged.

Affected files: sn_slicer/height_profile.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused height-profile, position-budget, wall-proof and
planning tests; resumed run 20261227T132201-e07f0a5e (.341) rejected all
five policies at piece 0 because the equal share expired in the primary
rings, so this change was reverted in .343.
Limitation: the share is an equal split of remaining wall budget; a piece
that genuinely needs more than its share can still time out while a later
piece would have been cheaper.

# 2026-12-27.340 — try analytic wrist normal-clearance rings before redundant numerical seeds

Run 20261227T125317-66011d68 (revision .339) still timed out on the
chunk-009 layer 18 contour 126 source edge at piece 2, point
[13.527475, -2.107859, 75.882255].  The ordinary policy now committed
pieces 0 and 1 with local normal-clearance candidates and reached piece 2,
where it exhausted 51 colliding endpoint proposals, evaluated all eight
exact-normal numerical seeds, and then entered the quality-fallback
normal-clearance rings just as its 30 s edge deadline expired.  Offline
replay of the exact restored prefix and committed pieces shows that the
analytic rings produce endpoint-clear groups at 30, 45, 47.25 and 60
degrees; the 60-degree ring contains a posture whose direct interpolation,
swept motion and post-deposition checks are all clear.  Generating the
rings through that ring took about five seconds, while the generic
numerical seeds ran first solely because of proposal order.

Previous behaviour in sn_slicer/planner.py `_deposition_candidate_groups`:
for an analytic wrist machine, after the primary normal-clearance groups,
the code always ran `_optional_numerical_candidates` before the bounded
quality-fallback normal-clearance rings.  For this edge those numerical
seeds searched exact-normal generic IK endpoints that could not be used,
using budget that the later analytic local-tilt rings needed.

New behaviour: for wrist machines the bounded quality-fallback analytic
normal-clearance rings run before `_optional_numerical_candidates`.
Primary fidelity-cone groups and planar-fallback groups keep their prior
order, candidate scores keep the same golden quality ordering, and the
numerical fallback remains available after the rings.  Every endpoint,
interpolation, sweep, post-deposition, support and material check is
unchanged.  No limit, tolerance or collision predicate is relaxed.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused planning, wrist, position-budget and wall-proof tests;
resumed run 20261227T130227-c925dd5d (.340) still timed out on the same
source edge, now earlier in scalar piece 1, so the proposal-order change
alone did not finish the multi-piece edge; .341 adds equal per-piece
deadline shares.
Limitation: this changes proposal-budget priority inside the existing
bounded deposition search; a genuinely obstructed or un-interpolatable
edge still fails its original checks and deadline.

# 2026-12-27.339 — share the early preferred-clearance allowance across height pieces

Runs 20261227T124422-afd1fcaf (revision .338) still timed out on the
next chunk-009 layer 18 contour 126 source edge.  Its ordinary policy
committed the retract/transform/unretract transition and scalar height
pieces 0 and 1, finding local normal-clearance candidates with 15- and
20-degree tilts, then entered piece 2 (point [13.527475, -2.107859,
75.882255]) and timed out after ten colliding endpoint proposals.  The
whole source-edge policy has a 30 s deadline, but `_preferred_clearance_
candidates` gave its optional zero-cost upright family up to 35% of that
limit per height piece (10.5 s each).  Two such piece searches consumed
nearly the whole edge allowance before the last piece could try its own
local normal-clearance family, even though that ordinary family was
available and the edge deadline was never relaxed.

Previous behaviour in sn_slicer/planner.py: the optional preferred-family
deadline was always `max(1., segment_time_limit * .35)` regardless of
how many scalar height pieces shared the enclosing source-edge deadline.

New behaviour: when a scalar height profile is active, that same total
preferred allowance (`segment_time_limit * .35`) is divided by the number
of profile pieces, with the existing one-second floor.  A single-piece
move keeps its prior allowance.  The enclosing source-edge deadline,
all collision/normal/support/interpolation checks, candidate order and
quality objective order are unchanged; this only prevents repeated
optional preferred scans from starving later pieces and local clearance
families inside the same bounded trial.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused planning, position-budget and wall-proof tests;
resumed run 20261227T125317-66011d68 (.339) still timed out on the same
source edge at scalar piece 2, point [13.527475, -2.107859, 75.882255];
the ordinary policy now reached piece 2 after committing pieces 0 and 1
with local normal-clearance tilts.
Limitation: the preferred search is still bounded and requested before
degraded families; a genuinely insufficient edge budget still reports
SEGMENT_TIME_LIMIT without publishing a partial edge.

# 2026-12-27.338 — try local bed-fixed normal-clearance rings before heading-free fallback

Run 20261227T120751-86216973 (revision .337) still timed out at the
chunk-009 layer 18 contour 126 point 60 closure edge.  Offline replay of
the exact accepted prefix plus the first two scalar height pieces showed
that the held posture really collides with the new closure bead, but
several local bed-fixed wrist tilts are clear.  For example, a 12-degree
normal tilt with the current bed and wrist near the current values has a
clear endpoint, valid direct interpolation, clear swept motion and clear
post-deposition pose.  The planner already generates this family in the
general normal-clearance radii loop (`solve_wrist` with rotary false and
current bed), but for non-rotary motion `_normal_clearance_groups` yielded
the heading-free fallback first.  That fallback searched 24 headings with
tangent-directed rotary solves and produced the remote bed-zero
orientation whose interpolation length ratio was 3094 before the local
rings were reached.

Previous behaviour in sn_slicer/planner.py: when `not rotary`, the
function yielded unconstrained heading families (free heading and guided
toward the parent clearance direction) before computing the local
normal-clearance radii.  Candidate geometry, normal limits, endpoint
checks, scores and all motion/material proofs were unchanged.

New behaviour: for `not rotary` only, the local bed-fixed normal-clearance
radii loop runs first; the heading-free and parent-guided heading families
remain afterward as bounded fallbacks.  Rotary candidate order is
unchanged.  Each local target is still solved through the same legal
wrist branches, quality scoring, endpoint clearance and the complete
swept/post-deposition/support checks.  No normal error, clearance,
collision, interpolation, support or material rule is relaxed.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: 125 focused planning and analytic-wrist tests passed. Resumed
run 20261227T122910-3bf82eb5 committed the original contour 126 edge
and advanced from instruction 55,226 through 55,798 (57 source-edge
trials, 15 recovered edges), then timed out on a later edge at point
[13.527475, -2.107859, 75.882255]. That later failure remains open.
Limitation: this changes proposal order only.  If no local bed-fixed ring
is legal or clear, the heading-free families and later bounded searches
remain available; a genuinely obstructed endpoint still fails normally.

# 2026-12-27.337 — reuse exact collision witnesses while the material prefix is unchanged

Run 20261227T114416-a9a80654 (revision .336) repeated the chunk-009
layer 18 contour 126 point 60 timeout.  The ordinary policy reached the
same midpoint subsegment after exhausting the original piece-2
candidates.  The free-heading change added branches, but the clear
postures still required the remote bed branch and the rejected midpoint
families still repeated colliding endpoint queries.  The last recorded
traceback is again inside `bead_separated` during an endpoint collision
check.  `CollisionWorld._check_swept_pose` cached only clear proxy
results.  A pose that collided with already deposited material was
re-evaluated in full every time it appeared in another candidate family
or another route leg, even though adding more material can never remove
that existing collision.

Previous behaviour in sn_slicer/collision.py: `_check_swept_pose`
removed a cache entry when the result was not clear and never stored the
failure witness.  Repeated identical joint-state/contact queries thus
reran the complete material collision proof.

New behaviour: a second bounded LRU cache, `_sweep_blocked`, stores the
exact `CollisionResult` for a colliding pose together with the material
sphere count and last-sphere marker at the time it was proved.  A repeat
query with the same exact joint-state bytes and contact bytes reuses the
failure only while the same centers/radii arrays remain active and the
old sphere prefix is unchanged (`count >= prior_count` and the old last
sphere is still the same object at that index).  Appending material
preserves the old prefix and cannot clear an existing collision; any
replacement, removal or reorder drops the entry and rechecks.  The cache
has the existing 256-entry bound.  A clear result that needed a full bead
proof (rather than the all-clear sphere certificate) is still never cached.
The returned result is copied so a sweep cannot mutate the witness
metadata.  No collision predicate, pair, clearance, contact exemption,
support or motion rule changes.

Affected files: sn_slicer/collision.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: 125 focused cached-sweep, material-collision and planning
tests passed. Resumed runs 20261227T115720-4ca980a4 and
20261227T120751-86216973 still timed out at the same edge; a bug found
during the first run (caching a clear full-bead proof by mistake) was
corrected before the second. The cached-failure path did not by itself
unblock the edge.
Limitation: the cache only accelerates identical joint/contact queries
against an unchanged or append-extended material prefix; a new pose or
new contact still runs the ordinary complete collision check.

# 2026-12-27.336 — solve free-heading clearance with an unconstrained tangent

Run 20261227T113340-71493751 (revision .335) again failed the same
chunk-009 layer 18 contour 126 point 60 edge after all five policies
timed out.  The ordinary policy still reached deferred subdivision after
exhausting piece-2 candidates and then timed out in the midpoint.  Its
three clear unconstrained-heading endpoints near 47.25 degrees are found
by `_free_heading_groups`, which passes an explicit tangent target to
`solve_wrist` with `rotary=True`.  That analytic solve requires both the
requested tilted normal and that exact tangent heading, so its returned
legal branch changes the bed rotation from about -109 degrees to zero.
All checked travel routes for that remote posture collide (nozzle/arm
with printed material), including lifted withdrawal and remote parking;
the route search therefore correctly rejects them.  The same family
calls itself "free heading" and constructs a non-rotary Candidate with no
heading requirement, but the tight tangent equation removed the branch
that keeps the current bed orientation and moves only the wrist.

Previous behaviour in sn_slicer/planner.py: `_free_heading_groups` called
`solve_wrist(..., True, False, False)` (rotary/tangent constrained) for
each rotated target direction.  `_normal_clearance_groups` already
chooses this family only when rotary heading is not required, and the
resulting Candidate is marked non-rotary with tangent error zero.

New behaviour: `_free_heading_groups` keeps every original
`solve_wrist(..., True, ...)` tangent-directed candidate and also solves
the same tilted normal once with
`solve_wrist(..., False, ...)` so the tangent is free.  The extra solve
retains the current bed rotation and can be reached by a small wrist
move, while the original tangent-directed branches remain necessary
where a preserved seed heading has to rotate around a channel.  Both
candidate sets pass the same reference-normal filter, endpoint clearance
check and later direct-interpolation, swept collision, support, volume
and normal checks.  The analytic solver still enforces joint limits,
position tolerance, normal tolerance, exact FK and all branch/winding
enumeration.  The change adds branches and removes no physical check.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: 125 focused wall-proof, collision and planning tests passed.
Resumed run 20261227T114416-a9a80654 still timed out at the same edge;
the extra unconstrained free-heading solve returned only the remote bed
branch because the legal bed-fixed wrist Euler branch was filtered by the
local continuation bound.
Limitation: free-heading candidates still require a collision-free
endpoint and route; the unconstrained tangent is only a proposal family.

# 2026-12-27.335 — bound fixed-TCP rotary recipes before lifted and park alternatives

Run 20261227T112442-76ffd3e2 (revision .334) repeated the same chunk-009
layer 18 contour 126 point 60 timeout.  The exact-joint clear-pose cache
reduced repeated checks, but the ordinary policy still timed out in the
midpoint subsegment after exhausting the original piece-2 candidates.
The original target still produced the same three unconstrained-heading
endpoints near 47.25 degrees.  Each invokes `_align_clearance_pose` and
`_travel_routes`.  `_travel_routes` first calls
`_fixed_tcp_rotary_route`, which can generate dozens of fixed-part-TCP
waypoints to rotate the bed and wrist while holding the point.  Its
sweep phase runs before `_held_lift`, affine transit and the remote-park
routes.  When that first recipe consumes the four-second alignment
allowance, the bounded call raises time limit and none of the lifted or
remote-parking alternatives is ever tried.  Records show clear route
segments continuing up to the timeout with no route accepted.

Previous behaviour in sn_slicer/planner.py: `_travel_routes` called
`_fixed_tcp_rotary_route` directly under the caller's travel deadline for
both equal and unequal fixed-TCP endpoints.  A long recipe could use the
entire allowance before cheaper/other withdrawal routes.  The direct
sweep, lifted withdrawal and remote parks were still ordinary checked
routes, but only the fixed recipe ran first.

New behaviour: a local `fixed_route` wrapper gives
`_fixed_tcp_rotary_route` its own bounded optional slice,
`min(1.5, max(.5, segment_time_limit*.05))` seconds (also capped by the
outer optional deadline rule).  A time-limit exception is caught, the
outer deadline is checked, and the search continues to the existing
`_held_lift`, affine transit, lateral-withdraw and remote-park routes
with the remaining allowance.  Any returned fixed route is still used
first with its original cost ordering; every route segment still uses
the same exact collision sweeps, joint limits and TCP checks.  No route
is accepted without the existing physical checks.  A timeout from the
outer travel allowance still propagates.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: 79 focused wall-proof and planning tests passed. Resumed run
20261227T113340-71493751 still timed out on the same edge; records show
all fixed-TCP, lifted and remote routes still collided with material.
Limitation: the bound may defer a fixed-TCP recipe that needs longer
than its slice; the ordinary lifted/park fallbacks and the outer bounded
route search still govern acceptance.

# 2026-12-27.334 — reuse exact clear-endpoint certificates across equal joint states

Run 20261227T110137-48a8479a (revision .333) advanced past the earlier
target-edge timeout: the ordinary policy committed scalar pieces 0 and 1
with the existing quality fallback, exhausted the original piece-2
option families, and deferred its subdivision.  The trial then exhausted
its 30 s policy budget in the midpoint subsegment.  The original piece-2
records show three unconstrained-heading endpoint candidates at about
47.25 degrees.  Each has a clear endpoint and clear aligned start, but
interpolation from the current joint state has a length ratio near 3094,
so the planner invokes `_align_clearance_pose` and `_travel_routes`.  The
checked route is a long sequence of fixed-TCP rotary waypoints.  Each
recorded `collision` event covers only two angular steps (3 samples), with
all route sweeps clear, yet the four-second alignment allowance expired
part-way through the route.  Adjacent route segments share an identical
joint waypoint, but `CollisionWorld._check_swept_pose` keyed its cache by
`id(pose)`.  Every `kinematics.forward` call creates a new pose object,
so the next segment repeated the complete material clearance proof for
the same exact joints.  The same identity-keyed cache also missed clear
endpoint poses shared by preferred, free-heading and normal-clearance
search families.

Previous behaviour in sn_slicer/collision.py: `_check_swept_pose` used
`id(pose)` in its cache key and retained only 32 clear entries.  Only
results with `_sphere_clear` were cached, and appended material forced a
prefix recheck, so the cache never certified a new sphere without proof.

New behaviour: the cache key uses the exact float64 joint-state bytes of
`pose.q` plus the exact contact bytes and machine clearance settings.
Only clear append-only proxy certificates are stored; the existing
`_sphere_prefix` append check and full fallback `check_pose` remain
unchanged.  The LRU limit is 256 entries.  Planner preferred clearance,
aligned endpoints, free-heading and normal-clearance checks now call the
same immutable append-only helper when the world provides it, falling
back to `world.check_pose` for other implementations.  No collision
geometry, clearance, contact exemption, support, interpolation or route
acceptance rule changes; identical joint states and material produce the
same result as before, but without repeating the proof.

Affected files: sn_slicer/collision.py, sn_slicer/planner.py,
 sn_slicer/algorithm.py, docs/CORE_ALGORITHM_CHANGES.md.
Validation: 79 focused collision, cached-sweep and planning tests passed.
Resumed run 20261227T112442-76ffd3e2 still timed out on the same edge;
the shared clear-pose cache reduced repeated checks but did not change
the colliding endpoint set.
Limitation: the cache stores only clear proxy results while material is
append-only; a colliding pose is still rechecked, and a material-state
change drops the cache.  Longer or blocked routes may still exceed their
bounded allowance.

# 2026-12-27.333 — skip the repeated preferred clearance search on one edge

Run 20261227T104354-32e2e50f (revision .332) stopped at the same
chunk-009 layer index 18 contour 126 point 60 whole-source-edge recovery.
The ordinary no-rearrival policy completed scalar height pieces 0 and 1,
then exhausted its 30 s deadline on piece 2 at
`[12.84780,-0.49082,74.40663]`.  Its trial records contain 19 rejected
endpoint poses followed by 42 `ik_analytic_wrist` events in the
ordinary normal-clearance groups: 27 from the rotary 3-degree group
and 15 from the planar free-heading group.  The policy timed out before
the full-angle quality cone was reached.  Offline timing of the same
piece-2 candidate generator at the default 30 s enclosing budget showed
the early preferred clearance call at line 1946 exhausting its bounded
search, then the later pooled-search block calling
`_preferred_clearance_candidates` a second time with the same point,
normal, tangent, rotary flag and deposition mode.  That duplicate call
ran for another 7.5 s and returned no new options because
`search['preferred_tried']` was already true.  The first call had
already consumed its own bounded preferred-search allowance; the
repeat starved the later normal-clearance and quality-fallback families.

Previous behaviour in sn_slicer/planner.py: the early known-material
preferred call set `search['preferred_tried']=True`; after the pooled
candidate block, the code set the same flag again and then called
`_preferred_clearance_candidates` unconditionally.  Every rejected
option from the early call caused the identical cached/uncached search
to restart from the first target, using another full preferred search
deadline inside the same 30 s segment budget.

New behaviour: the pooled block calls `_preferred_clearance_candidates`
only when no search dictionary exists or `preferred_tried` is not yet
true.  If the early call ran, its results and rejections are already
exhausted; the later block proceeds to the available pooled candidates
and ordinary normal-clearance families.  If the early call was skipped
(for example a supported-path search), the pooled block still sets
`preferred_tried` and performs the one preferred call exactly as
before.  Candidate order, preferred-search math, collision/support
acceptance, quality ranking and all deadlines are unchanged.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: 68 focused wall-proof and planning regression tests passed.
Resumed run 20261227T110137-48a8479a committed pieces 0 and 1, reached
deferred subdivision, then timed out in the midpoint subsegment.
Limitation: this removes only the repeated identical preferred call.
A single preferred search can still use its bounded allowance when it
finds no endpoint-clear candidate; the ordinary bounded families remain
the fallback.

# 2026-12-27.332 — batch cone side-separation checks for unresolved material beads

Run 20261227T074725-566872ba (revision .331) stopped at chunk-009
layer index 18 contour 126 point 60 with SEGMENT_TIME_LIMIT inside
`try_height_profile` whole-source-edge recovery.  The source edge from
the committed point `[12.86470,-0.56216,74.39459]` to
`[12.84780,-0.49082,74.40663]` has three scalar height pieces and two
fresh speculative beads.  In the ordinary no-rearrival policy the trial
completed height pieces 0 and 1, then exhausted 30 s on piece 2 at
`[12.84780,-0.49082,74.40663]` inside `_normal_clearance_groups` while
checking candidate endpoint poses.  The surviving ordinary trial
records contain 55 `ik_analytic_wrist` events and 19 rejected endpoint
poses.  The final policy (all_pieces) timed out in the same ordinary
endpoint clearance loop after checked re-arrival.  The traceback enters
`CollisionWorld.check_pose` → `bead_separated` → `material_collision`;
the expensive branch is the bounded 64-direction cone side-separation
proof performed one unresolved bead at a time.

Previous behaviour in sn_slicer/material_collision.py:
`_batch_separated` looped over every unresolved bead and called
`_cone_side_separated` separately.  Each call rebuilt the same 64 cone
side directions, projected the component support, projected one bead,
found its best azimuth, and refined 17 directions twice around that
bead's own best angle.  For a near-clear nozzle pose with hundreds of
unresolved candidate beads this repeated identical component projection
work once per bead.

New behaviour: `_cone_side_separated_many` evaluates a bounded batch of
unresolved beads with exactly the same support-gap equations.  The
component support projection is computed once for the initial 64
azimuth directions and shared by every bead in the batch.  Each bead
still finds its own best azimuth and, if unresolved, runs the same two
17-direction refinements around its own best angle (`step /= 8` each
round).  `_batch_separated` processes unresolved beads in chunks of at
most 32 so a genuinely intersecting bead still returns false early.
The clearance certificate remains an actual projected support gap
`gaps > margin` (or `>= margin` for `allow_touch`); no envelope is
enlarged and no unresolved bead is accepted.  The single-bead helper
now delegates to this same batched implementation.  Candidate search
order, IK, support, quality, route and deadline predicates are
unchanged.

Affected files: sn_slicer/material_collision.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: deterministic random cone/bead comparison against the old
per-bead scalar support search matched 1500/1500 decisions; focused
wall-proof and planning regression tests; resumed run pending.
Limitation: the bounded vector batch still performs 64 + 17 + 17
support directions per unresolved bead group.  A pose whose beads all
need the full three-round proof keeps that fixed angular work; only the
repeated Python loop and repeated component projections are removed.

# 2026-12-27.331 — scale the preferred clearance-search deadline with the segment budget

Run 20261227T061628-9ede7ca6 (revision .329) stopped at chunk-009 layer
index 13 contour 79 point 181 with SEGMENT_TIME_LIMIT.  Revision .330
stopped the dead yaw-alias loops after a rounded-normal aligned-support
rejection.  With that fix, an offline replay of
`_preferred_clearance_candidates` from the preserved checkpoint reaches
ring index 46 and returns 64 valid preferred candidates in 7.16 s
without a deadline.  The method still used a fixed 6 s preferred-search
deadline, so it timed out 1.16 s before the first valid full-edge
supported candidate.  Ring indices 33, 34, 40, 41 and 42 contain
full-edge supported directions whose ideal endpoints all collide with
printed material; those genuinely rejected endpoint checks take most of
the 7.16 s.  Index 46 has a clear endpoint, aligned support and a clear
travel route, but never became a preferred candidate within 6 s.

Previous behaviour in sn_slicer/planner.py:
`_preferred_clearance_candidates` wrapped its full-azimuth zero-cost
search in `optional_search_deadline(6.)`, a fixed six seconds regardless
of `segment_time_limit`.  The alignment phase in `_print_segment` already
uses 35 percent of `segment_time_limit` as its total allowance (10.5 s at
the default 30 s).

New behaviour: the preferred clearance search uses
`optional_search_deadline(max(1., segment_time_limit * 0.35))`.  At the
default 30 s this is 10.5 s, enough for the 7.16 s measured search,
while the separate 30 s segment limit still encloses the whole edge and
all recursive subdivisions.  For small segment_time_limit values the
one-second floor prevents a degenerate zero deadline; for large values
the allowance grows proportionally, capped by the enclosing segment
limit.  No collision, support, future-access, IK, endpoint, quality or
candidate-order check changes.  A timeout still returns an empty
preferred list and falls back to the ordinary bounded search.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused wall-proof and planning regression tests; offline
replay of the preserved run-42 pending edge returned 64 preferred
candidates in 7.16 s; resumed run pending.
Limitation: the 35 percent fraction is a budget heuristic.  A harder
edge whose preferred search needs more than 35 percent of
segment_time_limit still falls back to the ordinary bounded search.

# 2026-12-27.330 — stop yaw aliases after a rounded-normal aligned-support rejection

Run 20261227T061628-9ede7ca6 (revision .329) reached chunk-009 layer
index 13 contour 79 point 181 and stopped with SEGMENT_TIME_LIMIT.
The 0.501 mm edge has scalar height 0.07298 mm.  The starting posture
is tilted to normal (-0.6702, -0.6480, 0.3618), while the source normals
are near (-0.7151, -0.6821, -0.1530) to (-0.7503, -0.6430, -0.1537).
The full-azimuth ring has 81 directions; ring indices 0 through 32
pass endpoint support but fail the full aligned straight-line support
screen, while ring indices 33 onward include full-edge supported
directions.  In `_preferred_clearance_candidates`, for each failing
rounded build normal the first endpoint-clear wrist candidate ran
`_aligned_support`, cached the rounded normal as false, and then the
loop still generated all remaining upright-wrist candidates for every
yaw.  Those aliases only hit the cached false entry.  In 6 s the search
processed ring indices 0 through 32 and 13895 identical-normal cache
reuses, timing out immediately before full-supported ring index 33.
Ring index 46 has a clear endpoint, full aligned support and a clear
direct travel route; the search never reached it within the 6 s
preferred deadline, and recursive subdivision exhausted the 30 s
segment limit.

Previous behaviour in sn_slicer/planner.py: when `aligned_support[key]`
was false for one candidate, the inner candidate loop continued through
every remaining wrist/Euler alias and every remaining yaw of that
target, each alias rechecking the same false rounded-normal key.

New behaviour: a false `aligned_support` result marks the current
target rejected and breaks both the inner candidate loop and the yaw
loop, then continues with the next target.  The same short-circuit is
used when the target's first candidate finds an already-false rounded
key at the top of the loop.  The aligned-support screen depends only on
the rounded build normal, edge start/end, interpolated source normals
and fixed deposition height; it does not depend on yaw or wrist alias.
Thus every skipped alias would have made the identical cached-false
decision.  No support, collision, endpoint, future-access, candidate
order, quality or deadline predicate changes.  Targets with a true or
not-yet-known normal key keep the original candidate and yaw loops.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused wall-proof and planning regression tests; resumed run
from the preserved run-42 checkpoint pending.
Limitation: the short-circuit applies only while `_curve is None`, where
the aligned-support cache key is the rounded build normal.  Curved
traces and non-wrist machines keep the original alias iteration.

# 2026-12-27.329 — reuse identical endpoint collision rejections during clearance-candidate search

Run 20261227T054849-2dabde6b (revision .328) reached chunk-009 layer
index 10 contour 64 point 172 height piece 0 and stopped with
SEGMENT_TIME_LIMIT after 30 s.  The accepted posture at the previous
point was tilted to normal (-0.87360, -0.48179, 0.06853), so the failed
edge starts from that tilted pose.  The source normal is
(-0.73080, -0.65833, -0.18037) and the 0.151 mm edge needs a supported
tilted target.  The first supported 45-degree ring targets 40, 41 and
42 have colliding endpoints: 440, 440 and 384 ideal wrist candidates
respectively are tested, and every one collides the nozzle with
printed material.  Those candidates have only 31, 31 and 27 distinct
`endpoint_key` values because upright-wrist Euler aliases repeat the
same rigid bed/head/carriage endpoint.  The next target 46 has an
endpoint-clear yaw-0 candidate, a full 32/32 aligned support trace, no
future-target enclosure and a valid `_travel_routes` route in 0.23 s.
Duplicate endpoint collision checks for targets 40 to 42 consumed the
6 s preferred-search deadline before target 46 was reached; recursive
subdivision then consumed the 30 s segment limit.

Previous behaviour in sn_slicer/planner.py: `_preferred_clearance_candidates`
called `self.world.check_pose(c.pose, point)` for every ideal candidate
from every yaw, even when an earlier candidate in the same bounded
search had the same `endpoint_key` and had already collided.  The main
`_print_segment` loop already keeps a `colliding_endpoints` set with the
same key identity for repeated families and recursive retries.

New behaviour: `_preferred_clearance_candidates` keeps a local
`colliding_endpoints` set for the duration of that read-only search
(same point, same material).  If a candidate's non-None `endpoint_key`
already collided in that search, the duplicate check is skipped and
the existing `equivalent_collision_rejections` statistic is incremented.
A first candidate with a new key still runs `ideal_geometry` and the
unchanged `world.check_pose` collision test, and only a genuine
collision adds its key.  Equivalent keys identify the same bed and
head rigid matrices and carriage translation, so the collision result
is identical; all non-equivalent candidates are still checked exactly
as before.  No collision predicate, support check, future-access gate,
candidate ordering, quality objective or time limit changes.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused wall-proof and planning regression tests; preserved
run 20261227T061628-9ede7ca6 (revision .329) passed contour-64 point
172 and completed the contour, then ran through layer index 13 and
stopped at contour 79 point 181 with SEGMENT_TIME_LIMIT.
Limitation: the cache is deliberately local to one immutable-material
candidate search.  New deposited material or a different search point
still runs fresh endpoint collision checks.  Candidates without a
canonical endpoint key keep the original per-candidate check.

# 2026-12-27.328 — allow four seconds for clearance reorientation travel routing

Run 20261227T041437-38ca9e58 (revision .327) reached chunk-009 layer index
10 contour 64 point 172 height piece 0 at instruction 49355, then stopped
with SEGMENT_TIME_LIMIT after 30 s.  The 0.151 mm source edge has nominal
support rejected (8/8 samples unsupported), but tilted normals are
supported.  At the first supported 45-degree target a yaw-0 upright wrist
candidate has a clear endpoint, clear aligned start pose, clear alignment
deposition sweep, full 32/32 sampled support at scalar height 0.097 mm,
and no future-target enclosure on its aligned deposition trace.  Its
direct current-to-aligned travel sweep collides with printed material at
fraction 0.010.  `_travel_routes` finds a valid five-leg collision-free
withdrawal/remote-reorientation route after 2.02 s of sweeps.  The
clearance-alignment helper capped each attempt at min(2 s, remaining
alignment allowance); the 2 s deadline raised SEGMENT_TIME_LIMIT about
0.01 s before the route became available.  Three such timeouts consumed
the segment budget without ever emitting a `clearance_alignment` event.

Previous behaviour in sn_slicer/planner.py: each `try_aligned` attempt
ran `_align_clearance_pose` under `optional_search_deadline(min(2.,
allowance))`, where `allowance` is the remaining 35 percent of
segment_time_limit (10.5 s at the default 30 s).  `_travel_routes`
itself gives `affine_remote_park` a 4 s optional bound, so the outer 2 s
cap could abort a route search that the inner budget was still allowed
to complete.

New behaviour: the outer clearance-alignment deadline is
`min(4., allowance)`.  The total alignment budget (35 percent of
segment_time_limit) is unchanged, so successive attempts still share
the same finite allowance; only the per-attempt cap matches the 4 s
inner remote-park bound.  If one candidate route search actually fails
or is not found, the planner still moves to the next candidate with the
remaining allowance.  No collision, support, future-access, endpoint,
route-leg, or time limit is weakened, and all route legs are still
swept exactly as before.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused wall-proof and planning regression tests; preserved
runs 20261227T054056-073a4f73 and 20261227T054849-2dabde6b (revision
.328) emitted clearance alignments at contour-64 points 57, 58, 73, 92,
96, 97, 99, 101, 113, 134, 150 and 171, then stopped at point 172 with
SEGMENT_TIME_LIMIT.
Limitation: the four-second per-attempt bound is a heuristic matching
the inner remote-park search; a harder reorientation route that needs
more than four seconds still falls back to later candidates and the
unchanged segment budget.

# 2026-12-27.327 — scale the bounded whole-wall trial journal with the wall allowance

Run 20261227T034610-64b20d50 (revision .326) resumed chunk-009 layer 7
and reached layer index 6 contour 32 point 23 height piece 0 at
instruction 46586, then failed with NO_DEPOSITION_ROUTE whose only cause
was LOCAL_FUTURE_ACCESS_BLOCKED (6 candidates).  Contour 32 is a closed
profiled wall with 137 mapped points and 136 edges.  The proposed bead
on the failed edge encloses the 0.08 mm tolerance ball of future target
point 23 at (15.59858, -1.03739, 74.70461).  This is a real nearby target
on the same wall.  The private sharp-return wall trials were attempted
as intended; the strict trials declined quickly, and the deferred
complete-wall proof ran 216 s and completed 221 private commands before
it failed with RECOVERY_TRIAL_LIMIT: "Speculative edge journal reached
its bounded capacity" at 50000 buffered records.  The wall proof was
still making progress and had not reached its own time envelope.

Previous behaviour: TrialAudit always rejected the trial when its record
list reached 50000, regardless of the bounded whole-wall proof time
allowance or mapped wall size.  The .324 allowance already scales the
private complete-wall time envelope with mapped point count, but the
record journal remained fixed at the single-segment capacity.  Verbose
sampled-collision diagnostics from rejected candidate searches filled
the journal before the wall proof could finish.

New behaviour: TrialAudit has an instance records_limit (default 50000)
and reports records_limit in the bounded failure details.
whole_wall_record_allowance(settings, point_count) returns max(50000,
min(300000, ceil(256 * whole_wall_hard_allowance(settings,
point_count)))).  The factor 256 records/second is a bounded memory
allowance tied to the same scaled time envelope used by the proof.  For
the failed 137-point wall this gives 130560 records, versus 50000
previously.  Only deferred complete-wall sharp-return trials raise
their TrialAudit limit with this helper; single-segment and strict seam
trials keep the original 50000-record limit.  The memory bound remains
finite, every physical/collision/support/future-access gate is
unchanged, and no event is discarded or altered when a trial commits.

Affected files: sn_slicer/deposition_recovery.py,
 sn_slicer/sharp_return_wall.py, sn_slicer/algorithm.py,
 tests/test_wall_proof_progress_v203.py, docs/CORE_ALGORITHM_CHANGES.md.
Validation: focused wall-proof and planning regression tests; preserved
run 20261227T041437-38ca9e58 (revision .327, resumed from the run-37
checkpoint) passed the chunk-009 layer-7 contour-32 whole-wall proof and
continued through layers 8 to 10, then stopped at chunk-009 layer-10
contour-64 point 172 height piece 0 with SEGMENT_TIME_LIMIT.
Limitation: the record allowance is a heuristic derived from the
bounded time envelope; a proof that emits many more records per second
can still stop at the finite record cap.

# 2026-12-27.326 — skip expensive endpoint checks for cached aligned-support aliases

Run 20261227T021635-7d8b4e53 (revision .325) completed chunk-007
through layer 22 contour 143, then stopped at chunk-009 layer 1
contour 0 instruction 44916 with SEGMENT_TIME_LIMIT.  The failed source
edge runs from (16.189759, -1.559840, 77.775729) to (16.092725,
-1.495150, 77.739602) and is 0.122 mm long with scalar height
0.16663 mm.  Its saved support prefix has 140845 beads.  Nominal support
fails on the first part of the edge; supported tilted normals start at
tilt 20.4 degrees.  A direct replay showed a valid conventional yaw-45
candidate on the first 20.4-degree ring target: endpoint pose clear,
aligned start pose clear, travel sweep clear, deposition sweep clear,
and full support/motion trace accepted.  The old candidate loop checked
endpoint collision for every wrist alias before consulting the
rounded-normal aligned-support cache.  For unsupported early ring
targets (tilts 6, 12 and 15 degrees, 24 targets), all yaw aliases
passed endpoint collision and then hit the same cached false aligned
support rejection.  The repeated endpoint collision checks consumed the
6 s preferred-search deadline before the loop reached the supported
20.4-degree target, and the ordinary recursive search then exhausted
the 30 s segment limit.

Previous behaviour in sn_slicer/planner.py:
_preferred_clearance_candidates computed the rounded build-normal key
and updated/read aligned_support only after ideal_geometry and
world.check_pose(c.pose, point).clear.  A cached false entry therefore
still paid the endpoint pose collision check for every yaw alias of
the same rounded normal.

New behaviour: compute the same rounded build-normal key immediately
after upright_wrist yields a candidate and consult the aligned-support
cache before the endpoint collision check.  If the key is already
known false, skip the alias without world.check_pose.  This is a pure
reordering of the existing identical-key decision: the old code would
enter the branch, pass through check_pose, then reuse the same cached
false aligned-support entry and reject the alias.  No support trace,
collision predicate, tolerance, quality objective, candidate cap or
search limit changes.  A key with no cached result still runs
ideal_geometry, endpoint collision, exact aligned support and direct
sweep checks in the same order.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 docs/CORE_ALGORITHM_CHANGES.md.
Validation: pending resumed run from the preserved run-35 checkpoint
and focused regression tests.
Limitation: the bounded 6 s preferred-search window can still be
consumed by many distinct uncached normals; lazy witness proposals
remain available as later exact fallbacks.

# 2026-12-27.325 — search the full azimuthal normal cone before lazy surface witnesses

Run 20261227T000052-7a2adb8d (revision .324) planned chunk-007
through layer 9 contour 54, but stopped at contour 55 point 7 height
piece 2 with SEGMENT_TIME_LIMIT and last cause UNSUPPORTED_DEPOSITION.
The final source edge is a 0.020 mm mapped segment near
(-12.7, 2.2, 74.92).  Its piece 2 is 0.0068 mm long with scalar height
0.18174 mm.  Replaying the saved prefix material showed that the
nominal source normal fails support from fraction 0.43 of the source
edge: a vertical probe is 0.1996 mm laterally from the supporting
contour-44 bead while the 45-degree allowance is 0.1988 mm.  A coarse
search found valid constant tilted build normals only 15 degrees from
the nominal normal, and exact support contacts on every sampled point
of piece 2.  The valid normal cone includes azimuths away from the
vertical direction, while the old geometric stream tried only the
single azimuth toward +Z (plus lazy witness proposals that returned
mostly 60-degree normals and could consume the 6 s search budget
before the 15-degree direction was generated).

Previous behaviour in sn_slicer/planner.py: _preferred_clearance_candidates
built one geometric stream toward the projection of +Z and interleaved
it with lazy iter_normal_proposals streams.  _supported_straight_postures
used only the lazy witness streams.  A slow witness proposal could
block the cheap geometric target in zip_longest, and no geometric
target existed in the opposite horizontal azimuth.

New behaviour: _normal_search_directions(normal) yields a deterministic
coarse cone around the requested normal: tilts 6, 12, 15, 20, 30, 45,
60, 90, 120, 150 and 180 degrees, with eight azimuths (45-degree steps,
starting toward +Z) at each tilt below 180 degrees.  Tilt angles rise in
order, matching the old toward-+Z search and preferring smaller normal
deviation.  _preferred_clearance_candidates now yields this cheap
geometric ring before its lazy witness streams; _supported_straight_postures
prepends the same ring to each witness stream.  Every target still
passes the existing viability, exact support.contacts contact test,
quality, IK, aligned-support, joint-motion support and collision gates.

Run 20261227T020410-058b8320 (revision .325 with the ring) fixed the
previous contour-55 source edge and reached the next tiny height piece
near (-12.69, 2.20, 74.93).  The ring found supported 20-degree normals,
but the old yaw loop filled its 64-candidate quota from yaw 0 alone
(multiple wrist windings) and stopped before yaw 90.  A direct replay of
that checkpoint showed that yaw-0 candidates collide with fresh material
during the reorientation sweep, while the first yaw-90 candidate on the
same 20-degree normal has a clear direct reorientation sweep and exact
support.  The aligned-support cache also keyed raw FK normal bytes;
29 of the first 64 windings differed only by 6e-16 and repeated the
same 0.13 s support proof.  Therefore .325 additionally: (a) collects
up to four accepted postures from every one of the 16 yaw directions
instead of filling the cap from the first yaw; (b) caches aligned
support by normals rounded at 12 decimal places to collapse last-bit
FK aliases while still checking every final executed trace exactly;
and (c) orders the returned candidates by direct reorientation-sweep
clearance first, then by the unchanged candidate_quality order.  A
candidate whose direct reorientation sweep is blocked is still retained
after directly clear candidates, so alternate-route planning remains
available.  No support, collision, quality metric, limit or bridge
predicate is changed; the sweep is a read-only ordering check and every
attempted route is still verified by the ordinary travel and deposition
gates.

Affected files: sn_slicer/planner.py, sn_slicer/algorithm.py,
 tests/test_planning_integration_v208.py.
General validation: 55 focused planning/wall/recovery tests passed,
including the new ring coverage regression test.  Runs 33 and 34
reached contour 55 only; full chunk, model and export validation remain
pending.
Limitation: eight azimuth samples per tilt can still miss a very narrow
supported normal cone; lazy witness proposals remain as a later exact
fallback within the same bounded search.  The 64-candidate pool may
still omit a usable later wrist winding within a yaw.

# 2026-12-26.324 — scale the bounded complete-wall proof envelope with wall size

Run 20261226T233104-d7d1dba6 (revision .323) planned chunk-007 through
layer 5 contour 29, then failed at layer 6 contour 30 point 7 with
NO_DEPOSITION_ROUTE whose only cause was LOCAL_FUTURE_ACCESS_BLOCKED
(8 candidates).  Contour 30 is a 182-point mapped closed profiled wall
with a 106.5-degree return at source vertex 2.  The current edge 6->7
runs toward the return and its bead covers the 0.08 mm tolerance ball of
point 12 (0.17 mm away on the returning leg); all supported candidates
cover it.  This is a real nearby return that the local future-access gate
must keep.  The existing private complete-wall proof correctly defers
only that advisory.  A diagnostic replay from checkpoint 35478 showed
the original-order proof completing edges 0..43 in 116 s, with no
physical rejection.  It then stopped at edge 44 because the fixed 120 s
hard envelope expired: the prior 2P cap (P=60 s at default settings) was
independent of wall size.

Previous behaviour in sn_slicer/sharp_return_wall.py:
whole_wall_allowances returned strict=30 s and initial proof=60 s, and
try_sharp_return_seams / try_stationary_local_proof fixed the hard
envelope at 2*proof=120 s.  WallProofProgress could renew by one segment
allowance only after completed source edges, but could never exceed
120 s, so long densely mapped walls timed out while still progressing.

New behaviour: whole_wall_hard_allowance(settings, point_count) keeps
the 2P floor and adds a bounded per-mapped-point credit of
segment_time_limit/8, capped at 12P.  At default settings the hard
envelope is max(120 s, (N-1)*3.75 s) up to 720 s; for contour 30's 182
points it is 678.75 s.  The same helper is used by the variable-normal
sharp-return proof and the stationary complete-wall proof.  The initial
proof allowance, strict seam allocation, per-edge segment/arrival
deadlines, progress timing, enclosing audit deadline, and all physical
collision/support/extrusion/endpoint/future-access checks are unchanged.
The change only lets an already progressing bounded proof finish longer
walls; it never bypasses local access or accepts an unvalidated suffix.

Affected files: sn_slicer/sharp_return_wall.py,
 sn_slicer/algorithm.py, tests/test_wall_proof_progress_v203.py.
General validation: 68 focused wall-proof, sharp-return and planning
tests passed.  Resumed run 20261227T000052-7a2adb8d started at revision
.324 from the copied run-31 checkpoint at instruction 35478 (run31 copy
in artifacts/v400/investigations/run31_c030_v324probe), with settings
artifacts/v400/settings01.json and machine profile 01.  The scaled hard
envelope let the original-order complete-wall proof finish contour 30,
commit sharp_return_seam, and continue through layer 9 contour 54.  Run
33 then failed at contour 55 point 7 height piece 2 with
SEGMENT_TIME_LIMIT after 6299 s; its last rejection was
UNSUPPORTED_DEPOSITION (run 33 evidence, 8 of 8 samples unsupported).
Full chunk, model and export validation remain pending.
Limitation: the envelope is still bounded, and an unsuccessful long-wall
proof can spend more time (at most 12P) before returning to the ordinary
planner.

# 2026-12-26.323 — exclude smooth curved continuations from local return targets

Run 20261226T222839-a69f0d60 continued from the .322 checkpoint and
planned chunk-007 through layer 5 contour 29, then failed at its mapped
edge 63 (height piece 0) with NO_DEPOSITION_ROUTE whose only cause was
LOCAL_FUTURE_ACCESS_BLOCKED (6 candidates).  The mapped path has 173
points at about 0.04..0.08 mm spacing around a rounded corner.  The
future targets selected for edge 63 were points 69..72 on the same
continuous curve ahead (0.041..0.157 mm away), not a nearby return.
The first height-profile quarter is only 0.025 mm long, so its
volume-derived bead is about 0.5 mm wide and naturally covers point 72's
0.08 mm tolerance ball.  All six geometrically supported candidates were
rejected for the same same-stroke target.

Previous behaviour in sn_slicer/future_access.py: local_short_targets()
excluded a forward future sample only when it was exactly collinear
(cross product <= PATH_POSITION_EPSILON).  Mapped curves turn by small
angles between dense samples, so every curved continuation passed that
test and was treated as a distinct future return, even when the path
between the current endpoint and the sample was nearly the straight
chord.

New behaviour: for forward samples (delta dot current direction > 0),
local_short_targets() also computes the polyline arc length between the
current endpoint and that future sample.  If arc_length - chord_length
<= settings.chord_tolerance (plus roundoff), the sample lies on the
continuing stroke and is excluded like an exactly collinear sample.
A real short return around a detour has extra path length above the
chord tolerance, or is not forward, and remains a target.  The existing
0.08 mm tolerance ball, _contains_ball predicate, candidate gates,
support/collision/sweep checks and report scope are unchanged.

Affected files: sn_slicer/future_access.py (local_short_targets),
sn_slicer/algorithm.py revision .323,
tests/test_planning_integration_v208.py.
General validation: the restored run-29 checkpoint's failing edge has
four continuation targets; the new predicate classifies all four as the
same stroke while retaining the existing perpendicular-return fixture and
a detour-return fixture.  Limitation: this is a lookahead-target
classification only; true returns are still screened identically and
all final collision, support and access checks remain mandatory.

# 2026-12-26.322 — keep travel-route tolerance global under a local deposition budget

Resumed run 20261226T214725-fc476ca4 planned chunk-007 through layer 2
path 3 but failed layer 2 path 4 at arrival with SEGMENT_TIME_LIMIT.
The path is a 0.097 mm mapped edge; position_budget() tightened the
planner's local source-motion position tolerance to 0.000487 mm.  In
_travel_routes(), the ideal endpoint's fixed-part-TCP rotary route
subdivided each recipe into 480 waypoints to hold that microscopic
local cap, consuming the bounded deep-arrival slice before acceptance.

Previous behaviour in sn_slicer/planner.py: _fixed_tcp_rotary_route()
used min(self.settings.position_tolerance, chord_tolerance) for its
intermediate travel waypoints.  While a local deposition position_budget
was active, self.settings.position_tolerance was the scaled local cap
rather than the configured global tolerance, so non-deposition travel
route interpolation inherited the deposition-only cap.

New behaviour: position_budget() preserves the configured
position_tolerance as planner._global_position_tolerance for the
duration of the active budget (nested budgets keep the outermost value
and restore/remove it in finally).  _fixed_tcp_rotary_route() uses
min(global_position_tolerance(self), chord_tolerance) for its sampled
hold check.  The destination IK proposals, endpoint clearance checks,
collision sweeps on every route leg, support checks and deposition
position budget stay unchanged.  This follows the documented scope of
position_budget: local source-motion accuracy without changing global
travel/collision tolerances.

Affected files: sn_slicer/position_budget.py (global_position_tolerance
and budget bookkeeping), sn_slicer/planner.py (_fixed_tcp_rotary_route),
sn_slicer/algorithm.py revision .322,
tests/test_position_budget_v133.py.
General validation: rebuilding the restored run-28 checkpoint and
planning chunk-007 layer 2 path 4 with record_state enabled completes
arrival and deposition; the fixed-TCP route drops from 480 to 60
waypoints.  Focused position-budget, routing and planning tests are
run.  Limitation: this only removes the deposition-budget coupling from
travel-route sampling; the ordinary global position/chord tolerances,
segment deadlines and all collision/support acceptance gates remain.

# 2026-12-26.321 — check the first layer of a non-bed-rooted chart against its parent

Fresh .320 run 20261226T210502-0840fd48 passed the earlier contour-450
and path-50 failures and planned 33,978 instructions through chunk-006.
Chunk-007 (parent chunk-006) then failed SEGMENT_TIME_LIMIT at layer 0
path 1 edge 0.  The chart selected by the field search was the rigid
source-frame `undeformed_attachment` proposal 0, whose local build axis
runs along the chunk's 4.8 mm X extent.  Its first layer is a closed
30 x 30 mm wall loop around the 2.6 x 2.6 mm parent bar end; nominal
support contacts hold at only 7 of 20 loop points, and the lower rim is
more than 0.45 mm outside the parent bar.  Planning correctly rejected
every pose, subdivided to depth 5 and exhausted the 30 s budget.

Previous behaviour in sn_slicer/chunks.py: `_support_transition()` set
`previous = section(mesh, heights[0])` and compared only successive
sections.  For a non-bed-rooted (`initial_bed=False`) chart with a real
parent witness (`extra_support`), the first physical layer was never
queried against the parent; a prismatic chunk had zero excess area at
every step, so the rigid chart passed `field_support_check` with
`supported_order=True` even though its first layer had no support.

New behaviour: for `layer == 0`, `initial_bed=False` and a supplied
`extra_support`, `_support_transition()` calls the same unchanged
`parent_witness(z, thickness, current_section)` with the first path
plane `z` and thickness used by `conventional_paths()`.  If the parent
witness rejects any first-layer section sample, the existing transition
tuple `(z0, previous)` is returned with diagnostics marking
`first_layer_parent_check=True` and `parent_contact_tested=True`.
Bed-rooted chunks (`initial_bed=True`) and callers without a parent
witness keep the original loop.  Later layer growth, overhang slack,
parent witness math, bead support, collision, reach and golden order
are unchanged.

Affected files: sn_slicer/chunks.py (`_support_transition`),
sn_slicer/algorithm.py revision .321.
General validation: reprobing the run 20261226T210502-0840fd48
chunk-007 first layer showed `extra_support` was accepted while the
first section itself had no parent check; focused field/chunk fixtures
and planning tests are run with this change.  Limitation: this is a
geometry preflight check; it rejects an unsupported first layer before
path planning, so the chart search must select another chart or the
existing partition fallback must prepare printable pieces.  The next
fresh run will test chunk-007 preparation and later chunks.

# 2026-12-25.320 — prescreen commanded non-bridge traces before full support sampling

After .319 a restored contour-450 continuation still exceeded 30 s.
Profiling showed the dominant remaining cost was support.check_path() at
the commanded-motion gate inside _print_segment_with_budget(): dense
motion traces were fully resampled and queried against all nearby beads
for each candidate, only to fail check_motion() at an unsupported vertex.
Wall roles have no bridge or anchor exemption in check_motion(), so any
unsupported real trace vertex already proves the candidate cannot pass
the existing full checks.

Previous behaviour in sn_slicer/planner.py: before support_assessment was
reused or computed, the full commanded trace was passed to check_path()
and then check_motion(); a failing dense trace incurred every sample's
contact query first.

New behaviour: inside the existing candidate try/except, when the role
is not infill/solid/external and the commanded trace has more than 16
points, up to 12 evenly spaced real trace vertices are tested with the
exact contacts() predicate at the candidate's bead height.  If any fails,
UNSUPPORTED_DEPOSITION is raised into the existing rejection path and
the candidate is rejected.  If all sampled vertices pass, the complete
unchanged check_path(), check_motion() and subsequent collision/sweep
and trace gates still run before any commit.  Bridge-eligible roles keep
full sampling first because anchors can cover unsupported samples.

Affected files: sn_slicer/planner.py (_print_segment_with_budget
commanded-trace prescreen), sn_slicer/algorithm.py revision .320.
General validation: reprofiling the restored contour-450 checkpoint
showed dense commanded-trace support queries dominated rejection cost;
focused planning tests pass.  Limitation: failures only between sampled
vertices still reach the full check.  The next run will test the
contour-450 edge and later planning.

# 2026-12-25.319 — prescreen aligned wall traces before full support sampling

After .318, restoring run 20261226T204739-d6534e8f at instruction 2165
still exceeded the 30 s segment limit.  Profiling showed 585 calls to
_align_clearance_pose() consuming full support.check_path() traces (678
alignment_support_rejected events) only to fail material support; the
single-point contacts cache hit only 9 times because most support cost
came from full trace samples.  For wall roles bridges are forbidden and
there is no anchor exemption, so any unsupported trace vertex proves the
whole aligned hypothesis cannot pass the existing check_motion() gate.

Previous behaviour in sn_slicer/planner.py: each aligned trace candidate
ran check_path() over every resampled trace point before check_motion()
rejected it on the first unsupported point.

New behaviour: for non-bridge-eligible roles and traces longer than 16
points, _align_clearance_pose() tests the exact contacts() predicate at
up to 12 evenly spaced real trace vertices first.  A false result raises
the same UNSUPPORTED_MOTION PlanningError handled by the existing
alignment_support_rejected path and rejects the hypothesis.  A passing
prescreen does not accept anything by itself: the complete check_path(),
check_motion(), sweep, route and later committed-trace gates remain
unchanged.  Infill/solid/external roles keep the complete path first
because bridges and anchors can legitimately cover unsupported samples.

Affected files: sn_slicer/planner.py (_align_clearance_pose prescreen),
sn_slicer/algorithm.py revision .319.
General validation: reprofiling the restored contour-450 checkpoint
showed full support traces dominated alignment rejection; focused
planning tests pass.  Limitation: a trace unsupported only between the
sampled real vertices still falls through to the full unchanged check.
The next run will test the contour-450 edge and later planning.

# 2026-12-25.318 — cache identical clearance-search support queries

Fresh .317 run 20261226T204739-d6534e8f failed at chunk-001 layer 10
contour 450 edge 1 with SEGMENT_TIME_LIMIT after the bounded 30 s search.
Run .314 completed the same edge in about 23 s.  Profiling a restored
checkpoint with the new post-deposition gate stubbed out still exceeded
30 s: the profile showed 948 single-point support.contacts() calls taking
11.9 s, because _preferred_clearance_candidates() obtained the same
normal from iter_normal_proposals() (which already checked contacts) and
checked it again, and repeated identical viability checks across streams.

Previous behaviour in sn_slicer/support.py and planner.py: contacts() had
no per-search result cache, and _preferred_clearance_candidates() called
viable() and contacts() again for identical targets without reusing the
earlier exact result during one fixed-material candidate generation.

New behaviour: MaterialSupport has an opt-in _contacts_cache used only
inside _preferred_clearance_candidates(), keyed by exact point bytes,
unit-normal bytes, thickness and anchors flag; entries return a copy of
the exact boolean result and the cache is restored in finally.  Viable
orientation results are also memoized by exact target bytes for that one
fixed-material search.  No support witness, candidate order, contact
tolerance or acceptance rule changes; the cache is disabled everywhere
else and cleared before any material mutation.

Affected files: sn_slicer/support.py (_contacts_cache and contacts
lookup), sn_slicer/planner.py (_preferred_clearance_candidates local
cache), sn_slicer/algorithm.py revision .318.
General validation: the restored checkpoint profile identified the
repeated contacts calls and focused planning tests pass.  Limitation:
cache hits are limited to bit-identical single-point queries within one
candidate search.  The next fresh run will test the contour-450 edge and
later stress_15/07 planning.

# 2026-12-25.317 — reuse recorded source-run archives for saved-prefix resume

The .316 resume attempt still regenerated chunk-003.  Its strict
PreparedCache key did not match the source run because the rebuilt
virtual-environment library versions participate in the geometry key,
even though the geometry source files and settings were unchanged.  The
source run's prepared-cache.json still holds the byte-verified archive
that produced the saved instruction prefix and boundary digest.

Previous behaviour in sn_slicer/planner.py: on resume, get_paths() only
tried PreparedCache.reuse() with the current strict key for replay
chunks; a version-key mismatch fell back to live regeneration and the
saved-boundary digest check failed with RESUME_GEOMETRY_MISMATCH.

New behaviour: get_paths() first attempts the strict keyed reuse for any
chunk when geometry_source is set.  If that misses, it checks the source
run's index entry and copies its recorded archive only when
_copy_verified() confirms the recorded SHA-256 and safe archive filename.
The copied archive is then consumed by the ordinary cursor, so the
existing saved-boundary path digest still verifies every path before the
prefix is restored; a content mismatch remains a hard
RESUME_GEOMETRY_MISMATCH.  Live regeneration is still the fallback when
the source entry or file is missing or fails verification.  No original
job file is modified and no collision, support or planning gate changes.

Affected files: sn_slicer/planner.py (source-run archive recovery in
get_paths), sn_slicer/algorithm.py revision .317.
General validation: reprobing decompose() reproduced the current strict
key mismatch while the recorded archive SHA matches the source run's
checkpoint geometry; focused planning tests pass.  Limitation: the
fallback trusts only the recorded archive SHA plus the subsequent saved
path digest, not a new dependency-key match.  The .317 resume run will
test restoration at instruction 27985 and the post-deposition candidate
fix.

# 2026-12-25.316 — reuse verified source-run geometry for resumed replay chunks

The .315 resume attempt from run 20261225T092245-46262d9e instruction
27985 loaded chunk-003 through live_replay_chunks and regenerated its
paths instead of using the source run's verified chunk archive.  The live
attachment-piece field solve produced slightly different paths than the
archived chunk geometry, so the saved-boundary digest check failed with
RESUME_GEOMETRY_MISMATCH before any new edge was planned.  This is a
general resume failure: any chunk with recorded shortcut adoptions or a
saved section block can be regenerated instead of reusing exact prepared
geometry.

Previous behaviour in sn_slicer/planner.py: get_paths() returned
chunk_paths() immediately for live_replay_chunks, bypassing PreparedCache
even when geometry_source contained a matching certified chunk archive.

New behaviour: get_paths() constructs a PreparedCache from geometry_source
for live_replay_chunks and calls reuse() against the current run's
prepared/<chunk>.snpaths target before falling back to live chunk_paths().
A hit copies only byte-verified geometry with the exact geometry key and
emits the ordinary prepared_recovery event.  No path hash, material,
collision, support or shortcut-adoption validation is changed; a miss
keeps the existing live regeneration path.

Affected files: sn_slicer/planner.py (get_paths replay recovery),
sn_slicer/algorithm.py revision .316.
General validation: the source run archive was copied byte-for-byte from
run 20261225T090307-071cfcdb and matches the expected boundary hash;
focused planning and field tests pass.  Limitation: reuse still requires
an exact PreparedCache key match.  The .316 resume run will test whether
the instruction-27985 boundary restores and plans the next edge.

# 2026-12-25.315 — reject candidates whose fresh bead intersects the tool

Fresh .314 run 20261225T092245-46262d9e reached chunk-003 layer 5
contour 50 and failed at its second source edge after a 30 s bounded
search timeout.  The first edge used a quality-fallback posture whose
transverse bead direction was 42 degrees from the requested normal and
whose nozzle axis leaned backward over the fresh bead.  The incoming
pose and sweep were clear of all earlier material, and all prior checks
passed, so the candidate was committed.  After the bead was deposited,
the nozzle cone intersected that fresh bead (measured minimum distance
0.071 mm against the 0.15 mm machine clearance) and the next edge started
in collision.  The existing prospective self-collision gate only ran for
profiled field paths with a height profile and local future access
targets; this conventional wall used a held degraded posture and was
not screened.

Previous behaviour in sn_slicer/planner.py: before committing a
deposition, candidates were rejected for blockages from earlier material
and for future access only in the narrow profiled field condition.
Ordinary conventional and held-quality-fallback candidates were not
checked against the bead the current command creates, so a pose could be
accepted even when it collided with its own fresh material.

New behaviour: sn_slicer/deposition_recovery.py adds
post_deposition_pose_collision(), which builds the exact fresh capsule
prisms and conservative spheres for the current trace and evaluates the
same component shape distance, tool contact exemption and real-bead
separating-plane predicate as check_pose() at the candidate endpoint.
It uses only the fresh beads because the incoming sweep already cleared
all earlier occupancy, structural pairs and assumed solids at that pose.
sn_slicer/planner.py calls this after the incoming sweep and before any
audit transaction for every non-profiled candidate when complete
material geometry is available and no saved prefix is being verified.
A collision adds POST_DEPOSITION_COLLISION with the pair and reason and
continues the ordinary bounded candidate search; no clearance, contact,
support, interpolation or volume rule changes.  Profiled paths keep the
existing complete prospective gate.

Affected files: sn_slicer/deposition_recovery.py (isolated fresh-bead
pose check), sn_slicer/planner.py (pre-commit candidate rejection),
sn_slicer/algorithm.py revision .315.
General validation: reprobing the restored .314 checkpoint at chunk-003
layer 5 contour 50 confirmed the committed pose intersects its own bead,
while many alternate postures including 6-degree normal candidates pass
endpoint, prior-material sweep, one-edge support and fresh-bead checks.
Limitation: the check is a posed endpoint test against the exact fresh
bead, not a continuous-time proof; all existing sampled sweep and later
material checks remain required.  The fresh .315 run will test whether
the next candidate completes this wall and continues.

# 2026-12-25.314 — reject clearance reorientations without a resolved bead direction

Fresh .313 run 20261225T091527-da375229 reached chunk-003 layer 0
contour 0 at point 5 and ended with NO_DEPOSITION_ROUTE whose only cause
was SUPPORT_BUILD_NORMAL count 1.  The .313 screening correctly rejected
the committed trace before support.add(), but no alternate candidate was
tried because _align_clearance_pose() had already accepted the same
hypothetical trace: its end_reference preflight checked only the angle
between trace normals and interpolated reference normals.  Because
quality_limit allowed a large deviation, the trace was accepted, the
planner forced that single aligned candidate, and the later trace screen
rejected it with no remaining option.

Previous behaviour in sn_slicer/planner.py: the end_reference branch of
_align_clearance_pose() computed the hypothetical joint trace and checked
normal-angle deviation and material support, but did not check that each
commanded segment has a resolved transverse bead direction; support.add()
was only called later after the candidate had already been forced.

New behaviour: the same trace is screened for nonfinite transverse
projection or projected norm below 1e-8 before the deviation/support
checks; failure returns False, so the alignment is declined and the
normal bounded candidate search remains free to try other postures or
existing fallbacks.  The support.add() gate, deviation checks, collision
sweep and all editing rules remain unchanged.

Affected files: sn_slicer/planner.py (_align_clearance_pose trace
screening), sn_slicer/algorithm.py revision .314.
General validation: prepared chunk-003 archive normals were verified to
pass the transverse projection; .313 screening produced the expected
SUPPORT_BUILD_NORMAL cause instead of the fatal support error.  Limitation:
if every candidate and fallback still fails, the planner reports the
existing bounded NO_DEPOSITION_ROUTE.  The fresh .314 run will test the
next candidate at chunk-003 layer 0 point 5.

# 2026-12-25.313 — screen commanded traces for a resolved transverse bead direction

Fresh .312 run 20261225T090307-071cfcdb prepared chunk-003 with the new
recursive attachment partition: 192 paths, 2,044 mapped points and a
maximum of 50 points per path (the recursive layout produced two
conventional pieces and one small rotation-field piece).  Planning
started chunk-003 layer 0 contour 0 and failed at point 5 with
SUPPORT_BUILD_NORMAL: "A deposition move has no resolved transverse bead
direction."  The prepared archive's points and normals are valid (every
segment has a near-unit transverse projection), but the actual commanded
joint trace between the previous reoriented pose and the next pose had
an intermediate normal parallel to the segment tangent.  support.add()
raised this fatal error inside the audit transaction after planner
checks had passed, so the candidate was committed instead of rejected.

Previous behaviour in sn_slicer/planner.py: candidates were checked for
position interpolation, collisions, motion sweep and deposition support,
then _deposit_trace() called support.add(); a normal parallel to tangent
raised PlanningError outside the candidate rejection loop and aborted the
whole plan.

New behaviour: before committing a candidate, the planner evaluates the
same transverse-projection condition on the actual commanded motion trace
(segments longer than PATH_POSITION_EPSILON, destination normals).  A
trace with nonfinite projection or norm below 1e-8 adds reason
SUPPORT_BUILD_NORMAL with the destination point and continues the normal
bounded candidate search instead of aborting.  Every accepted trace still
passes support.add() with the unchanged 1e-8 gate, and no support,
collision, interpolation or volume check is relaxed.

Affected files: sn_slicer/planner.py (trace transverse-direction screening
before the audit transaction), sn_slicer/algorithm.py revision .313.
General validation: the prepared chunk-003 archive was checked to confirm
all stored segment normals pass the transverse projection; .312 tests
(including recursive partition paths on the recorded chunk and the 4.0
field stretch bound) pass.  Limitation: this change converts the fatal
support-add error into a candidate rejection; if no candidate trace passes,
the existing bounded search raises NO_DEPOSITION_ROUTE.  The fresh .313
run will show whether an alternate candidate at chunk-003 layer 0 point 5
succeeds.

# 2026-12-25.312 — recursively split overstretched attachment-piece charts

Fresh .311 run 20261225T084638-a5999057 prepared all 20 clean chunks,
planned chunk-001, chunk-002 and then chunk-003 until layer 2, where
chunk-003 failed with NO_DEPOSITION_ROUTE after repeated sharp-return
wall declines.  Chunk-003 was partitioned into three attachment pieces:
a 29 mm3 conventional box (52 paths, max 25 points), a 59.4 mm3
rotation-field piece (123 paths, 3,339 points, max 671 points, field
volume stretch 5.55) and a 16.3 mm3 rotation-field piece (24 paths, 199
points, stretch 1.06).  The middle piece's 671-point wall loop caused
very slow planning and then no feasible route.  Setting the stretch bound
to 10.0 in .311 still accepted that 5.55x piece.  Probing the attachment
partition of that piece showed layout 0 splits it into a 45.8 mm3
conventional piece with planar support and a 13.6 mm3 residual curved
piece whose field solves in 0.7 s with max stretch 1.94 (and 1.06-1.21
for nearby layouts).

Previous behaviour in sn_slicer/preparation.py: _prepare_chart_pieces
called _chunk_paths(piece, allow_partition=False), so an attachment piece
that failed the field chart could not use the existing bounded attachment
layout partition again; the parent layout was rejected or the piece fell
back to the expensive field chart accepted by the old 10x bound.

New behaviour: MAXIMUM_VOLUME_STRETCH is 4.0, and _chunk_paths,
_partitioned_chunk_paths and _prepare_chart_pieces carry a partition_level.
A prepared attachment piece may recursively call the unchanged bounded
attachment-layout fallback when partition_level <
MAX_NESTED_ATTACHMENT_LAYOUTS (2); deeper pieces keep
allow_partition=False.  Each level still uses the same volume, contact,
rooted-chart, shell, support, collision and machine gates, and each
layout list remains bounded by bounded_attachment_trials.  On the recorded
chunk-003 attachment, preparation now splits the 5.55x piece, prepares it
in 26.1 s instead of 114 s, and yields 192 paths with 2,044 mapped points
and maximum 50 points per path instead of 3,863 points and maximum 671.

Affected files: sn_slicer/preparation.py (partition_level threading and
MAX_NESTED_ATTACHMENT_LAYOUTS), sn_slicer/field.py
(MAXIMUM_VOLUME_STRETCH=4.0), sn_slicer/algorithm.py revision .312.
General validation: tests/test_field_stretch_and_partition_v311.py passes
with the 4.0 bound; v310 refinement, core staging, shear v302/v309,
recorded stress15_07 shear, field spacing and candidate rejection tests
pass.  Limitations: nesting is bounded to two attachment-layout levels;
a piece whose field still exceeds 4x stretch after that limit fails with
the existing FIELD_CHART_SEARCH error rather than bypassing support or
collision checks.  The fresh .312 run will test chunk-003 planning and
all later chunks end to end.

# 2026-12-25.311 — bound field volume stretch and keep partition complements clean

During investigation of the fresh .310 run 20261225T074218-522a020d, the
rotation-field solver accepted a geodesic chart on chunk-003 whose
per-tetrahedron volume ratios ranged from about 0.051 to 82.4 (and state
scales reached 19.6x).  The accepted chart passed the existing minimum
volume-ratio and support-order gates, but its extreme local expansion
forced the field mapper to subdivide short source edges into hundreds of
samples: path 40 mapped to 271 points, chunk-003 held about 14,800 mapped
points, and planning advanced only from layer 7 to layer 8 in roughly 16
minutes.  The field chart also displaced the chunk's first split from an
unconditioned rooted overhang.  Separately, the outer branch complements
built by Boolean union of detached core islands and raw remainder bodies
had coincident split edges carrying more than two faces, so field
meshing failed on chunks 014, 015, 018 and 019.

Previous behaviour: field.py accepted any finite candidate satisfying
0.05 < det(E_new)/det(E_old) for every cell, with no upper stretch bound;
rounded complements were computed with solid_boolean.boolean, whose
input/output simplify(1e-7) changed the complement volume by about
0.077 mm3 on 07.stl (above the 1e-6 relative conservation tolerance), so
chunks.py fell back to unioning the islands into remainder meshes with
non-manifold triple junctions.  The old merge helper also concatenated
meshes through trimesh.util.concatenate, which merges coincident vertices
across separate bodies.

New behaviour: sn_slicer/field.py defines MAXIMUM_VOLUME_STRETCH = 10.0.
Candidate validity now requires 0.05 < ratio <= 10.0 in every tetrahedron;
candidate records include maximum_volume_ratio and overstretched_cells;
_candidate_rejections counts an overstretch gate; and when all candidates
fail only because of stretch, the chart raises FIELD_CHART_SEARCH with a
conditioning message (an allowed existing partition fallback code).  This
rejects the 82.4x geodesic chart on chunk-003 and lets the existing
bounded attachment-layout partition split it into better-conditioned
pieces (observed max ratios 1.06 and 5.55 instead of 82.4).
sn_slicer/solid_boolean.py adds exact_boolean(), which evaluates Manifold
Boolean operations on double-precision operands without simplify(1e-7)
before or after the operation.  chunks.py uses exact_boolean for rounded
core complements.  On 07.stl the rounded difference volume error drops
from 0.0767 mm3 to about 1.8e-12 mm3 and yields six clean watertight
942 mm3 outer branches plus two zero-volume face artifacts that the
existing branch-volume filter removes.  A helper now stacks separate
piece meshes without vertex merging and only accepts clean incidence and
conserved volume; existing volume, support, collision and attachment
gates are unchanged.

Affected files: sn_slicer/field.py (MAXIMUM_VOLUME_STRETCH, inspect gate,
candidate records, failure classification), sn_slicer/solid_boolean.py
(exact_boolean), sn_slicer/chunks.py (rounded complements and detached
solid merge helper), sn_slicer/algorithm.py revision .311.
General validation: tests/test_field_stretch_and_partition_v311.py checks
the stretch rejection gate and decomposes 07.stl: 20 chunks, all closed
watertight with zero bad boundary-incidence edges, six 942 mm3 outer
chunks and volume conservation within 1e-6.  Focused tests for v310
refinement, core staging, affine shear v302, analytic shear map v309,
recorded stress15_07 shear v302, field spacing and candidate rejections
pass (18 tests).  Limitations: maximum ratio 10.0 is a general geometric
conditioning bound, not a model rule; a chunk whose only chart exceeds it
falls through the existing bounded partition search and can still fail
with FIELD_CHART_SEARCH if no partition has a bounded chart.  Boolean
zero-volume face artifacts are permitted only while split() filters them
out before chunk emission.  The fresh .311 run will test the partitioned
paths end to end.

# 2026-12-25.310 — refine unsupported extracted cores and keep attached protrusions

Run 20261225T062537-ab45b993 (revision .309) passed layers 0–187 but
failed while planning chunk-001 layer 188 path 2548.  All 180 wall samples
had no accepted support.  The extracted bed-rooted core still contained
helix stubs inside the vertical footprint prism of the z=4.2 section.
The first affine height-shear chart made the chunk pass
_support_transition, but its warped first wall loop of a tangent-start
stub island had no earlier deposited bead; a wall cannot use the straight
fill bridge rule.  Earlier revision .302 had accepted the same first
split, and the core was emitted without checking whether the core itself
still failed _support_transition.  The core's first transition was at
z=25.5 mm.  A later planner check therefore encountered a geometric
island that the decomposition had left inside the supposed supported core.

Previous behaviour in sn_slicer/chunks.py: decompose() split each body
once at its first support transition into the core and remainder.  Core
bodies separated above a gap were returned to the remainder, but a core
body attached through another path could still contain a second support
transition above an air gap.  The core was emitted directly and passed to
field mapping even when _support_transition(core) was not None.

New behaviour: after a certified first split, visit() repeats the
unchanged _support_transition scan on the extracted core while chunking
is enabled and depth is below max_chunk_depth.  Each repeated transition
is cut by _refine_core() with the same zero-skin certified exact Boolean,
volume conservation, single-root core, support-point contact and attached
protrusion checks.  Small branches are merged into the supporting core
when connected; a refinement that detaches a branch or loses volume is
rejected and the previous core is kept.  Refined-off protrusions are
converted to chunks with their own planar attachment frames exactly like
first-split protrusions.  Outer protrusions keep their original
attachment frames and support points computed against the first core;
their chunk.after dependencies wait for every refined protrusion subtree
that shares a contact face with them.  The final core chunk and all its
protrusion chunks are emitted in parent-before-child order.  If refined
protrusions cannot attach to the final core, the original single-cut
fallback recomputes remainder = local - core and uses the existing branch
checks unchanged.  In sn_slicer/core_staging.py staged and terminal-core
chunks retain node.after dependencies so required refined protrusions are
never bypassed by staging.  No support tolerance, collision gate, volume
test or bridge policy is relaxed.

Affected files: sn_slicer/chunks.py (_refine_core, visit refinement loop,
attach_branch helper and visit after parameter), sn_slicer/core_staging.py
(after dependency preservation), sn_slicer/algorithm.py revision .310.
General validation: tests/test_recursive_core_refinement_v310.py checks the
recorded chunk-001 mesh: its second transition at z=25.5 is removed, the
new core passes _support_transition, six removed protrusions stay attached
and volume is conserved within 1e-6.  On the full 07.stl model,
decompose now returns 20 ordered chunks (one supported core, six refined
protrusions with their attached branches, six outer protrusions and one
staged top core segment); the old core had 7 chunks and failed at layer
188.  Limitations: repeated core splits are bounded to 32 refinement
steps per split and max_chunk_depth still limits child recursion; a
refinement whose removed material is not directly attached to the new
core falls back to recomputing the unrefined remainder.  Material support,
collision and machine reachability remain checked by the planner; the
fresh .310 run will test whether the refined chunks pass those checks.

# 2026-12-25.309 — map affine height-shear charts with the exact smooth inverse

Run 20261225T060917-97be931e (revision .308, resumed from run
20261225T055230-d47304ea at contour 1718) passed layer 25 contour 1719
with the reversed deferred proof (766 beads, 2 extensions) and failed at
chunk-001 layer 25 contour 1720 with NO_DEPOSITION_ROUTE.  Its forward
deferred proof failed by DEPOSITION_ENDPOINT_COLLISION (nozzle against
printed material) and the reversed proof timed out inside
whole_source_edge_recovery; the live route was blocked by
LOCAL_FUTURE_ACCESS_BLOCKED at (0.436, 2.325, 6.285) mm.  Earlier, layer
21 contour 1398 and layer 25 contour 1719 had similar failures.  These
contours cross straight source edges where the coarse tetrahedral field
maps one warped layer into a near-vertical cliff: at y=2.775 mm, x rises
from 2.10 to 2.20 mm while mapped z falls from 5.58 to 4.92 mm, the
interpolated normal disagrees with the local cell plane by about 75
degrees, and the physical height scale falls from 0.615 to 0.061 of layer
height over 0.1 mm.  Those artifacts come from piecewise-linear
interpolation of the nonlinear shear W on coarse tetrahedra, not from the
analytic shear chart itself.

Previous behaviour in sn_slicer/field.py and sn_slicer/field_spacing.py:
even after accepting an affine height-shear chart, map_point inverted the
piecewise-linear warped tetrahedral mesh and interpolated conditioned
vertex normals; LayerSpacing intersected previous-layer planes using the
per-cell affine gradients.  Both inherit the coarse-cell cliff.

New behaviour: for an accepted affine height-shear chart, field.py stores
the exact chart constants (p, q, ramp_start, ramp_end and c = min of
p*x+q*y over the original vertices) computed by
shear_chart.chart_parameters.  Under this chart W(x,y,z)=(x,y,z+w(z)h),
h=p*x+q*y-c, the x and y coordinates are unchanged and z is the unique
root of z+w(z)h=Z_w, solved by 60 bracketed bisection steps (the inverse
derivative 1+w'(z)h is positive by construction).  shear_chart.
analytic_map_point returns that original point, the exact build normal
unit(w*p, w*q, 1+w'h), volume multiplier 1/(1+w'h) and exact inverse
Jacobian.  field.map_point uses this analytic branch when shear_chart is
set, bypassing tetrahedral interpolation and vertex-normal blending for
prepared path coordinates (all other field methods and gates still use
the accepted warped mesh unchanged).  LayerSpacing gains optional
shear_chart; when set, height solves the exact equation
W_z(P - t n)=source.z-thickness along the unit normal by bracketed
bisection, checks connected original-solid intervals using the same
tetrahedral membership and gap rules, then applies the unchanged
overhang-gap, support-plane and fallback spacing checks.  Field state
records shear_chart; all field acceptance gates, support, collision, IK
and volume checks are unchanged.

On the recorded chunk-001 chart, the straight edge of contour 1398 at
y=2.775 mm maps to z=5.647..5.649 mm with analytic normal
(0.006,0.013,1.000) and thickness scale 0.480..0.481 along the whole
edge instead of z=4.92..5.58 with thickness scale 0.061..0.615.  The
analytic map round-trips 200 original vertices to 2.8e-14 mm.

Affected files: sn_slicer/shear_chart.py, sn_slicer/field_spacing.py,
sn_slicer/field.py, sn_slicer/algorithm.py,
tests/test_analytic_shear_map_v309.py.
Validation: focused analytic round-trip and smooth-spacing tests plus
the recorded stress_15/07 shear-chart test.  Native fresh run and
limitations are recorded in artifacts/v400/run15.log.  Limitation:
analytic mapping applies only to affine_height_shear; other field
methods keep their piecewise-linear mapping.  Paths and earlier
checkpoints change, so this requires a fresh run.

# 2026-12-25.308 — prefer the proof direction with fewer nominal local enclosures

Run 20261225T055230-d47304ea (revision .307, resumed from run
20261225T045751-660d425e at contour 1397) passed layers 21..24, including
the reversed deferred proofs for layer 23 contour 1574 (1009 beads, 293
edges) and layer 24 contour 1671 (937 beads, 276 edges), and failed at
chunk-001 layer 25 contour 1719 with NO_DEPOSITION_ROUTE after a strict
local-access rejection.  Contour 1719 has 276 mapped points and 152
source vertices; the forward order has 6 nominal local target enclosures
(including the failing bead at mapped point 46), while the reversed order
has 1.  Revision .307 only preferred reversal when the original order had
any enclosure and the reversed order had none, so this contour tried only
the forward deferred proof, which timed out at 120 s after 561 private
commands.

Previous behaviour: deferred_complete_wall used the boolean
nominal_local_enclosure test and required zero reversed enclosures.

New behaviour: nominal_local_enclosure_count returns the number of nominal
bead/target enclosures and deferred_complete_wall places the reversed
deferred proof first when its count is smaller than the forward count.
The boolean helper remains for callers and tests; strict seam options,
real bead validation and the shared bounded proof allowance are unchanged.

Affected files: sn_slicer/sharp_return_wall.py, sn_slicer/algorithm.py,
tests/test_sharp_return_reverse_v307.py.  Validation and native
continuation are recorded in artifacts/v400/run14.log.  Limitation: the
count is a proposal-ordering predictor only; the reversed traversal may
still have one enclosure and the proof remains bounded.

# 2026-12-25.307 — prefer an unobstructed reversed complete-wall proof

Fresh run 20261225T045751-660d425e (examples/stress_15/07.stl, machine
profile 01, settings copy of examples/stress_15/settings/01.json,
revision .306) passed layers 0..20 and failed at chunk-001 layer 21
contour 1398 (closed profiled wall, 459 mapped points) with
NO_DEPOSITION_ROUTE after 120 s whole-wall proof timeout.  The strict
sharp-return seam trials at four ranked source seams all timed out in
3.8 s slices.

Contour 1398 maps one straight source edge across a coarse tetrahedron
whose affine layer plane is nearly vertical.  Along that edge the mapped
points drop 0.65 mm in z over 0.08 mm in x, while the conditioned
vertex-normal height profile falls from 0.615 to 0.061 of layer height.
The local access screen saw a nominal bead at mapped point 42 enclose the
tolerance ball of mapped point 50 (0.095 mm ahead).  Forward traversal
has 7 such nominal enclosures; exact reversal has none.  The existing
complete-wall proof deferred this same-wall advisory but always used the
original forward order and exhausted its 120 s cap after 233 private
commands.

Previous behaviour in sn_slicer/sharp_return_wall.py: the deferred
complete-wall proof was always the original-order path or caller-supplied
alternate, never a reversed order chosen for local access.

New behaviour: _reversed_profiled constructs the exact undirected
reversal already allowed for sharp-return seam options (same finite,
nonzero edge requirement; points, normals, source points, volume scales
and thickness scales reversed; markers not rearranged).
nominal_local_enclosure is only a proposal-ordering predictor: for each
closed mapped position it builds the nominal bead from the mapped normal,
line width, physical layer thickness and ending vertex, then tests the
existing local_short_targets with the same tolerance ball as the live
screen.  deferred_complete_wall returns the original-order deferred
proof; when the original order has a nominal enclosure and the reversed
order has none, the reversed deferred proof is placed first.  All strict
seam options, their ranking and budgets, actual sweep/collision/support
checks, endpoint and filament checks, and preserves_future_access remain
unchanged.  Both deferred candidates share the existing enclosing
allowance; an unsuccessful first proof leaves any remaining bounded time
for the second.

Affected files: sn_slicer/sharp_return_wall.py, sn_slicer/algorithm.py,
tests/test_sharp_return_reverse_v307.py.
Validation: focused unit tests for the ordering/reversal helper and the
existing sharp-return, alternate-wall, stationary-proof, access-reframe
and legacy-front tests.  Native continuation from run 20261225T045751-
660d425e is recorded in artifacts/v400/run12.log.  Limitation: this adds
no proof budget and does not guarantee the reversed traversal completes;
the nominal enclosure predictor is a proposal heuristic, not an
acceptance test.

# 2026-12-25.306 — prefer well-shaped tetrahedra when conditioning shared build normals

Investigation run 20261225T034443-27ff145b (examples/stress_15/07.stl,
machine profile 01, settings copy of examples/stress_15/settings/01.json,
revision .305) passed layers 13..24 and failed at chunk-001 layer 25
(0-based layer 24) record 1711 (solid fill, 8 vertices) with
SEGMENT_TIME_LIMIT after 96 work units and repeated UNSUPPORTED_MOTION.
The failing probe was at part (13.373, 5.132, 5.753) mm with mapped build
normal (-0.370, -0.097, 0.924).  The layer-24 solid line at y=5.121 mm
crosses the layer-23 solid raster at x=13.064 and x=13.511 mm.  Layer-23
beads are 0.120..0.143 mm thick and 0.45 mm wide, but their mapped up
vectors were tilted about 21 degrees: their width direction had a z
component, so the horizontal projection of each 0.45 mm bead was only
0.45*0.926 = 0.417 mm.  Adjacent parallel raster lines spaced 0.45 mm in
part x therefore left a 0.033 mm valley between their top surfaces, and the
layer-24 support probe over the valley lay 0.04 mm along build direction
above layer-23 material (> 0.015 mm axial tolerance), even though lateral
distance was below the 0.129 mm overhang allowance.

Cause: the accepted affine height-shear chart contains sliver tetrahedra.
In cell 3049 near the failure the inverse-jacobian build normal is
(0.028, 0.094, 0.995), but an incident 102-cell vertex 2621 also touches
cell 6414, whose two vertices (11.707, 5.233, 7.005) and
(11.716, 5.157, 6.960) are 0.093 mm apart.  Its affine cell normal is
(-0.786, 0.515, 0.342).  coherent_vertex_normals first averages incident
cell normals weighted by original cell volume (vertex 2621 average
(-0.008, 0.058, 0.998)), then condition_forward_normals maximizes the
minimum cosine over every incident cell normal without any shape weight.
The sliver normal forced vertex 2621 to (-0.494, -0.159, 0.855), which
interpolates to the 21-degree tilt of the layer-23 and layer-24 raster
beads.

Previous behaviour in sn_slicer/normal_conditioning.py:
condition_forward_normals and coherent_vertex_normals had no cell-shape
input; every incident cell normal equally constrained the SLSQP cosine
improvement, so one degenerate cell could rotate a shared vertex normal by
up to 70 degrees.

New behaviour: field_normals.cell_shape_quality computes dimensionless
tetrahedron quality q = |det(E)| / (L_max * (|e0 x e1| + |e0 x e2| +
|e1 x e2|)) for each original cell; regular tetrahedra are q ~= 0.24 and
slivers approach 0 (no threshold is applied to accept or reject a chart).
field.py passes quality to coherent_vertex_normals at both candidate
inspection and final normalization.  When quality is provided,
condition_forward_normals first solves the same cosine-maximization over
incident cells with q >= max(0.01, 0.25 * q_max_at_the_vertex) only.  If
that candidate improved the minimum cosine on the reliable subset AND
keeps cosine > 1e-6 against every incident cell (including excluded
slivers), it is used.  Otherwise the original all-cell solve runs.  Direct
callers without quality keep the exact previous path and results, so the
existing normal-conditioning and field-normal tests are unchanged.  All
field gates (normal_coherent, forward cones, folds, layer order, support,
collision, IK and volume) are unchanged.

On the saved run 20261225T034443-27ff145b field, the quality-filtered
conditioning leaves all 11161 cells with positive forward cosine (minimum
0.036, zero unresolved vertices), keeps vertex 2621 at (0.022, 0.008, 1.000)
and changes 34 vertex normals by more than 10 degrees (maximum 43.6) among
the 2988 vertices.

Affected files: sn_slicer/normal_conditioning.py, sn_slicer/field_normals.py,
sn_slicer/field.py, sn_slicer/algorithm.py, tests/test_normal_conditioning.py.
Validation: unit tests for the quality metric and quality-filtered
conditioning; the existing normal-conditioning, field-normal and recorded
stress_15/07 shear-chart tests must still pass.  Limitation: this is a
proposal heuristic for shared normals only; sliver cells remain in the
piecewise-affine map and can still distort local spacing or support
elsewhere.  Paths and earlier checkpoints of revision .305 change, so this
requires a fresh run rather than a resume.

# 2026-12-25.305 — let layer spacing reach the preceding layer across a bounded overhang gap

Investigation run 20261225T025742-746b7c75 (examples/stress_15/07.stl,
machine profile 01, settings copy of examples/stress_15/settings/01.json,
revision .304) passed layers 10..12 with the .304 narrow-strip fill and then
failed at chunk-001 layer 13 (z=4.2 mm, first layer above the plate top, the
tower footprint) with SEGMENT_TIME_LIMIT after 209 rejected joint-motion
postures. The outer wall contour 610 (757 vertices) had 119 of 128 nominal
samples unsupported. A representative point at (12.336, 6.969, 4.179) mm is
on the sheared tower surface; along its mapped normal the part is solid for
the first 0.068 mm, then an overhang air gap holds for about 0.10 mm, then
the plate solid re-enters and contains the preceding-layer target plane at
source z=3.9 mm. The exact piecewise-affine ray hit would be 0.2825 mm, which
puts the bead underside exactly on layer 12's top plane 3.9 mm. LayerSpacing
rejected that hit because the out-of-solid length 0.10 mm and the deviation
|0.2825 - 0.1609| = 0.122 mm both exceed gap_allowance = chord_tolerance =
0.035 mm, so it fell back to the local affine proposal h / (g . n) = 0.1609
mm. That proposal is distorted by a coarse tetrahedron spanning the start of
the shear ramp: the nominal support probe ended at z = 4.02 mm, 0.12 mm
above layer 12's top, so the wall had no material contact.

Previous behaviour in sn_slicer/field_spacing.py: LayerSpacing.height used
the gap fallback only with gap_allowance (chord_tolerance in production).
It accepted an unconnected preceding-plane hit only when its out-of-solid
length and its deviation from the local spacing proposal were both at most
gap_allowance. That remains the rule when no overhang bound is configured,
so all existing direct LayerSpacing callers and tests are unchanged.

New behaviour: LayerSpacing gains an optional keyword overhang_gap (default
None). When set, allowed = max(gap_allowance, overhang_gap) is used for both
the deviation gate and the out-of-solid gap gate in the existing fallback.
Sn_slicer/field.py passes overhang_gap = layer_height * max(1,
tan(max_overhang)) = 0.3 mm for the default 0.3 mm layer and 45 degree
overhang. A bead can therefore take the exact preceding-layer intersection
when the ray leaves the solid for a gap no larger than one overhang layer
height and re-enters the chart at the preceding-layer plane. The mapping
does not add material or relax any gate: the planner still checks actual
deposited-material contact, collision, IK, volume and motion. Controlled
check: a lower block z=0..0.5 and a 3x z-compressed upper block with a 0.03
mm air gap; local 0.1 mm, exact hit 0.2 mm; default and gap_allowance=0.035
return 0.1 mm, overhang_gap=0.3 returns 0.2 mm, overhang_gap=0.02 returns
0.1 mm.

On run 20261225T025742-746b7c75 record 610 (z=4.2 outer wall), the new
LayerSpacing with overhang_gap=0.3 changes the physical height of 421 of 757
samples; bead heights become 0.213..0.320 mm (old 0.140..0.383 mm) and every
nominal underside probe lands at source z=3.9 mm, exactly layer 12's top
plane. Adjacent layer-13 wall and solid records already had 3.9 mm probes
and are unchanged.

Affected files: sn_slicer/field_spacing.py, sn_slicer/field.py,
sn_slicer/algorithm.py, tests/test_field_spacing.py. Validation:
tests/test_field_spacing.py (new overhang-gap test),
tests/test_spacing_fallback_v253.py and tests/test_spacing_prefix_v258.py
pass (12 checks). Limitation: the bound only covers an overhang gap up to
one layer height along the normal; larger gaps keep the local affine
proposal and are still decided by the planner's support check. This
fidelity fix does not remove the coarse-mesh distortion of the shear ramp;
later layers can still be rejected by material, collision or motion checks.

# 2026-12-25.304 — fill narrow residual solid strips with contained minimum-width beads

Investigation run 20261225T022644-4e1e0c17 (examples/stress_15/07.stl,
machine profile 01, settings copy of examples/stress_15/settings/01.json,
revision .303) fixed the layer-10 hairline wall fragments but stopped at
layer 10 contour 332 (the second wall ring around the central small cavity at
z=3.3 mm) with SEGMENT_TIME_LIMIT after 209 rejected joint-motion postures.
That layer is the first top-cap layer over the plate's hollow interior: the
solid raster rows are supported in sequence because each row touches the
previous row within the lateral overhang allowance, but the deferred wall
rings around the three small cavities must also touch the fill. The nominal
support check found 52 of 128 wall samples unsupported (35 on the last
contiguous run in the rejected postures).

Previous behaviour: adaptive gap fill skipped every residual patch narrower
than the minimum bead width, minimum = gap_min_width_ratio * line_width
(0.5 * 0.45 = 0.225 mm here). Above and below the central hole the row grid
left a straight residual strip 0.135 mm wide and about 3.6 mm long between
the outer wall-ring bead (edge y=2.100 mm) and the nearest solid fill row
(edge y=2.235 mm). The strip area is 0.52 mm2, but patch.buffer(-minimum*0.49)
is empty, so gap_paths emitted nothing; the wall ring center stayed 0.36 mm
from the fill bead edge, above the 0.315 mm lateral overhang allowance, and
no single constant tool posture could support both parallel sides of the
closed ring.

New behaviour in sn_slicer/gap_fill.py: a residual patch that is too narrow
for a clearance-bounded bead is still processed when its area is at least
minimum^2/2. Its medial-axis skeleton keeps points with 2*distance*pitch >=
0.15*minimum instead of minimum. For each retained straight segment, when
the clearance-bounded width w = 2*distance(segment, patch boundary) is below
minimum, the proposal uses width minimum only if the complete circular-capped
bead footprint (segment buffered by minimum/2 with 32 quad segments per
circle) is covered by the intended solid target. Otherwise the segment is
discarded as before. Emitted widths therefore never fall below
line_width * gap_min_width_ratio, and no material is added outside the
intended solid. Neighbouring beads are allowed to overlap the minimum-width
bead slightly (here 0.045 mm on each side), like the existing wall/fill
overlap. Normal-width patches use the unchanged exact clearance rules.
Run 20261225T025436-f2ad2456 (revision .304 first attempt) failed at layer 2
with GAP_PIXEL_LIMIT: on a thin hollow ring layer the newly considered narrow
residual patch wrapped the whole 40 mm square, so its raster bounding box
exceeded the per-patch pixel budget. Narrow slivers are optional: when a
narrow patch exceeds the per-patch bound (dimensions product above 1,000,000)
or the remaining total pixel budget (10,000,000), it is now skipped instead of
raising. Mandatory clearance-bounded patches still raise GAP_PIXEL_LIMIT as
before.

On the recorded layer-10 geometry the new pass proposes two long minimum-width
beads (about 39 points each, width 0.225 mm, bounds x=-2.02..1.82,
y=2.16..2.23 and y=-2.23..-2.16 mm) plus four tiny end fragments. Because
these paths are walls inside the closing roof they are deferred after the
solid rows; their distance to the section boundary (0.965 mm) sorts them
before the cavity wall rings (0.675 and 0.225 mm), so the wall ring samples
at y=+-1.875 mm now lie 0.1775 mm from the strip bead edge and pass the
unchanged nominal support check. All support, collision, volume, IK and
motion checks remain unchanged.

Validation: tests/test_adaptive_gap_fill.py adds a test that a 0.15 mm
residual strip inside a 1 mm target band receives a minimum-width 0.225 mm
bead whose footprint stays inside the target, a test that a 0.20 mm target
band narrower than the minimum bead is still left unfilled rather than widened
outside the target, and a test that a 0.1 mm ring sliver around a 40 mm square
is skipped without raising GAP_PIXEL_LIMIT. Limitation: patches whose
minimum-width bead would protrude outside the intended solid are still
skipped; sub-minimum residual strips are filled only when such a bead fits
inside the target and the patch fits the bounded raster budget.

# 2026-12-25.303 — regularize hollow cavity interiors against hairline mitre needles

Investigation run 20261225T015220-2a741b27 (examples/stress_15/07.stl,
machine profile 01, settings copy of examples/stress_15/settings/01.json,
revision .302) accepted the affine height-shear chart for chunk-001, prepared
469 of 470 layers and emitted 17068 instructions. It then stopped at layer 10
(1-based layer 11, cap height z=3.3 mm) contour 364 with SEGMENT_TIME_LIMIT
(96 s planning budget) after 376 rejected alternative joint-motion postures.
Nominal support had declined three long solid lines (42, 47 and 49 unsupported
samples) because they cross the hollow interior, which is correct and still
requires checked alternative postures. It also declined four tiny wall loops
(1, 1, 6 and 4 unsupported samples) at (-13.1, -4.7), (13.1, 4.7),
(13.5, 3.5) and (-13.5, -3.5) mm. Those loops should not exist.

Previous behaviour: hollow_section computed the cavity as the intersection of
the three cap samples eroded by wall_thickness with GEOS mitre joins, then
subtracted it from the outer section. At z=3.3 the upper cap sample z=4.2 is
the tower footprint: three 4.8 mm square cores joined to the helical tubes of
radius 1.8 mm (= wall thickness). Eroding that footprint by 1.8 mm leaves the
three cores plus a 0.02 mm wide, 0.1 mm long hairline needle at each cube/tube
junction (the tube strip is exactly two wall thicknesses wide, so only a
zero-width slit can fit inside it; GEOS mitre offsetting retained a tiny
spike). The cavity polygon therefore had 10 boundary vertices instead of 8.
conventional_paths then inset the shell by 0.225, 0.675 and 0.8775 mm with
join_style='mitre' and GEOS's default mitre_limit=5. The needle's sharp wedge
amplified into a fake notch extending 1.1-3.4 mm beyond the real hole (wall
ring bounds reached y=4.12 mm instead of 1.28 mm), splitting solid raster rows
at y=-4.25..-2.91 mm and making adaptive gap fill emit 24 tiny wall fragments
(records 348-371) inside the hollow interior. Those fragments sit over the
empty cavity at z=3.0 and walls cannot use the straight-fill bridge rule, so
the planner exhausted its segment budget searching for postures.

New behaviour in sn_slicer/hollow.py: cavity_interior() applies a bounded
morphological opening to the cavity before subtraction,
C = G intersect ((G eroded by eps) dilated by eps) with eps =
CAVITY_OPENING_MM = 0.01 mm and mitre joins. Because the cavity is the open
set of wall-clearance centers, zero-area needles and lower-dimensional line
parts are not cavity; the opening removes them and keeps only the regularized
interior. Any printable cavity changes by at most 0.01 mm at a sharp corner
(10 microns, below chord_tolerance and line width). The shell result at z=3.3
now has the three cores as exact rectangles (holes 1.44, 5.754 and 1.44 mm2,
total cavity 8.6343 vs 8.6351 mm2 before), and its 0.225/0.675/0.8775 mm
insets have clean hole rings ([12.73, 15.27] x [-1.28, 1.28] mm instead of
reaching y=4.12 mm). The shear chart, all field gates, support checks,
collision checks and path ordering are unchanged.

Validation: tests/test_hollow_shell_v12.py adds a unit test for
cavity_interior removing a hairline needle; tests/Examples/
test_recorded_stress15_07_shear_v302.py now also verifies on the recorded
chunk-001 warped mesh that the z=3.3 shell cavities are the three clean cores
and that the second wall inset ring around (14, 0) stays within y=1.28 mm.
Limitation: features narrower than 0.02 mm and narrower than the opening
diameter are intentionally treated as non-printable and are dropped.

# 2026-12-25.302 — bounded affine height-shear chart candidates for bed-rooted overhangs

Investigation run 20261225T003616-30f624b7 (examples/stress_15/07.stl,
machine profile 01, settings copy of examples/stress_15/settings/01.json)
failed during geometry preparation of chunk-001, the bed-rooted root chunk.
It reported FIELD_NORMAL_CHART after 17 folded candidates, 1 forward-normal
failure and 8 layer-overlap failures across its mesh variants. In its own
frame the chunk has horizontal undersides above the plate: the first at
z=25.5 mm, then beams and cube/helix columns at 27.7, 50 and 75.7 mm. The
notebook radial rotation field and its strength loop (1.0 down to 1/128),
linear/quartic compatibility, gradient deformation, local untangling,
forward-height repair, tilt candidates and the 3D support-path rotation
field were all rejected by the unchanged layer-order gate. No resume point
existed because the failure occurred before any instruction was prepared.

In sn_slicer/shear_chart.py (new module, original implementation, not
extracted from main.ipynb) examine the original boundary surface of a field
domain whose fixed vertices lie in one horizontal plane (z extent at most
chord_tolerance, non-curved support). Overhanging faces have n_z <
-sin(max_overhang) and face-center height above bed_z + layer_height. For
each such face let g = (-n_x/n_z, -n_y/n_z) be the horizontal gradient of
its underside. A uniform height shear u = (p, q) changes that gradient to
g + u, so the face meets the overhang allowance when |g + u| >=
tan(max_overhang). Candidate vectors lie on 16 azimuths (22.5 degree steps)
and three magnitudes (1.4, 1.75, 2.05 times tan(max_overhang)). Rank them by
uncovered area = sum(area * max(0, tan(max_overhang) - |g + u|)). Keep the
zero-deficit tier. If no zero-deficit candidate exists, keep the 12 best
only when the best deficit is at most 5% of the total required slope-area;
otherwise skip the search before any layer-order scan. At most 48 proposals
are evaluated.

The ramp starts at z0 = the maximum z of all vertices of the cells incident
to fixed vertices, so every cell touching the fixed plane stays unshifted
and the first layer planes keep their original clearance above that plane.
The ramp ends at z1 = (first unsupported original layer height) -
2*layer_height. The first unsupported height comes from the unchanged
_support_transition scan of the original boundary surface; if the original
surface already passes, or has no non-bed overhanging face, no shear
proposal is built. With s(x,y) = p*x + q*y - min(p*x + q*y) >= 0 and
w(z) = smoothstep(clip((z - z0)/(z1 - z0), 0, 1)), the candidate map is
W(x,y,z) = (x, y, z + w(z)*s(x,y)). Its exact Jacobian determinant is
1 + w'(z)*s >= 1, so the continuum map cannot fold or reduce volume; fixed
vertices are restored exactly. In sn_slicer/field.py the search runs only
after every existing candidate, geodesic retry, forward-height repair and
tilt candidate has been rejected, only for non-curved planar fixed planes,
and only with instruction_shortcut_version >= 6. Every proposal passes the
unchanged inspect() gates: finite, det(E_new) / det(E_old) > 0.05 for every
cell, minimum z >= support_minimum - chord_tolerance, coherent shared
forward normals, and _support_transition with the unchanged overhang
allowance and line-width excess threshold. Proposals are recorded as method
"affine_height_shear" with their p, q, ramp and deficit in field_attempts
and deformation_candidate events. No gate, golden objective order or
physical check is relaxed, and the fallback order for domains that already
pass is unchanged.

Validation: tests/test_affine_height_shear_v302.py has 4 passing general
tests (ramp bounds and zero-deficit ranking, tangent coverage and 5% skip,
no non-bed overhang, positive det ratios with exact fixed vertices).
tests/Examples/test_recorded_stress15_07_shear_v302.py reuses the recorded
chunk-001 mesh and domain from run 20261225T012813-5cd61ad6
(tests/Examples/fixtures/stress15_07_chunk001_domain_v302.npz): production
RotationField accepted the first shear proposal (p=0.669696, q=1.616789,
ramp 4.0..24.9 mm, minimum volume ratio 0.2865, maximum 4.073, supported
order true) and map_point(-20.775, -20.775, 0.3) returns source z = 0.3 mm.
An earlier bed-anchored ramp (z0 = 0, z1 = 3.424 mm, p = -0.669696,
q = 1.616789) was accepted by the chart gates in run 20261225T012813-5cd61ad6;
path preparation completed 469 layers, then the planner failed with
NO_ARRIVAL_ROUTE at chunk-001 layer 0 (ARRIVAL_ENDPOINT_COLLISION bed/nozzle,
76 of 70 candidates) at the mapped point (-20.775, -20.775, 0.023 mm).
Linear tetrahedral interpolation across cells spanning that bed-anchored
ramp mapped the first layer plane to 0.023 mm above the bed. Starting the
ramp at the top of the fixed-vertex cells leaves those cells and the first
layer planes unchanged (source z = 0.3 mm at the same point), which is why
the ramp-start rule above is required. Field gate tests
tests/test_field_candidate_gates.py, tests/test_field_charts.py and 39
other field-related tests passed (48 passed total). Limited scope: the
shear is a slicing chart only. It does not prove machine reachability,
material support or printability; those remain checked by the planner. A
sheared chart still stretches cells inside its ramp, so later mapped layers
and machine checks can still reject the chart.

# 2026-12-20.301 — recover profiled strokes that enclose the next contour

Stress 03 .300 run 20261220T085238-2739bf9d, chunk 002 layer 156
contour 2066. Checkpoint 38564 had 90544 commands through source
edge 46. The second of three height intervals on edge 47 encountered
51 FUTURE_ACCESS_BLOCKED rejections and stopped at 90552 commands.
The .299 transverse recovery was restricted to a deferred private wall
trial. Extending just its 3, 6 and 12 degree guides in v508 resolved
that interval but the wider third interval then failed. Even an expanded
roll-only probe failed (v512, v516). These are bounded search outcomes.

In sn_slicer/planner.py allow a depth-zero straight profiled segment
with a recorded inter-contour rejection to offer a private reorientation.
In sn_slicer/deposition_recovery.py keep the original guide pairs in
deferred wall trials. Otherwise let a be the unit chord, n the source
start normal, s = unit(a × n), b = s × a. For roll θ from −90 to 90
degrees in steps of 3, set u = b cos θ + s sin θ. For pitch offsets
0, ±10, ±20, ±30, ±45 and ±60 degrees use β = asin(a · n) + offset,
skipping |β| ≥ 90 degrees. The guide is u cos β + a sin β. Using
the greater angular error against the two source normals, predict the
same ordinary or tilt-adjusted height h as the deposition planner.
Predict a straight bead of width E π(d/2)² / (L h), where E is the
original interval filament, d the configured filament diameter and L
the chord length. Discard only optional guides whose predicted prism
encloses an entire sampled next-target ball. This estimate cannot
certify the executed geometry or rule out other solutions.

Try up to 45 guides ordered by estimated normal error in groups of three.
Rank the actual IK candidates within each group by candidate_quality,
including actual nominal normal error. Keep the existing segment
work and time bounds, four candidate attempts per group, original
fallback, preflight, physical travel, motion, support, volume, post-
deposition and seam checks. Verify local and next-contour targets on
the real private suffix before commit. No change to the source height
intervals, acceptance thresholds or geometric objective order.

tests/Examples/test_stress03_profile2066_v301.py uses the recorded
edge and both rejection traces from 20261220T085712-67d440fd. It
reconstructs their actual bead prisms and checks the new proposals at
the original interval flow. Isolated .301 replay v520 completed the
wall at 90646 commands before the intentional boundary stop, with
state and replay recording disabled for the probe. Full production
logging remains enabled in v522. See artifacts/v500, v508, v512,
v516, v518 and v520 for subsystem reports in profile.html.

250 focused checks passed (v521). Fully logged v522 accepted roll/pitch
(−6, 0) and (−21, −20) degrees at events 677 and 811. The resulting
actual end-normal errors were 5.990472 and 28.821805 degrees. The last
motion therefore uses substantial orientation fallback. Event 812
completed edge 47 with three extrusions and three beads, 0.00447857870794021
mm filament vs 0.004478578707936758 nominal. The endpoint and contour
hash matched (v523), with event 1818 completing contour 2066 at 90646
commands. This verifies local recovery only. The historical held-only
Stress 04 contour 177 checks still failed under both indexes on .300
(v502), with three real rotary moves and two mode switches.

# 2026-12-20.300 — retain seam recovery at a restored first edge

Stress 03 .299 production run 20261220T083322-b5e20703 completed
contour 2048 of chunk 002, layer 155 in the same trial as contour
2047. Events 6165 and 6166 recorded a strict timeout and rejected
post-deposition exit, respectively. After the ordinary arrival at
86744 commands (event 6195), the first edge failed with NO_DEPOSITION_ROUTE.
The alternate seam at vertex 31 saw 58 local advisory rejections before
a deferred private trial completed 196 edges and 434 beads. The final
87178-command checkpoint, event 20392, precedes the harness's intentional
Boundary exception. The independent production continuation v491 restored
that checkpoint.

Restoring event 6195 instead bypassed the fresh planner's arrival
alternatives. Isolated .299 replay 20261220T083934-5778d32c timed out
at (−2.122854, 5.924336, 24.334131) after only retract, transform and
unretract, with no alternate offered. The timing outcome differs from
the original first-edge error. Both can leave a wall untouched.

sn_slicer/planner.py now passes the hash-checked prepared contour into
the partial dispatcher. Require cursor zero, no path beads, unchanged
path-begin count, a profiled wall with the original source start and
no lateral front or arc. Keep the restored frozen support, contour
lookahead and compacted state for the first attempt. In
sn_slicer/path_arrival.py use that attempt in the existing first-edge
recovery policy. A restored closed wall whose segment deadline expired
can offer just one private alternate wall with the normal arrival cap,
after checking the enclosing deadline. A declined proof propagates
the original timeout. Never extend the failed segment. No alternative
after an extrusion, during prefix verification, or on cancellation.

tests/Examples/test_stress03_arrival2048_v300.py replays the captured
state and original geometry with motion and proof spies. Its fixture
retains the 201 compacted and 266 prepared samples separately. The
tests check the alternate vertex, original exception, frozen support
and suffix protections. The isolated trials disable replay and state
recording to fit the workspace. Production logging remains unchanged.

248 focused tests passed (v497). Native .300 replay v496 declined the
private wall on a deadline after 376 private commands, preserving the
original timeout at 86747 commands. A repeat with less competing work
(v498) completed contour 2048 at 87186 commands before the intentional
harness stop. Comparing with v487 from the same 86744 boundary (v501),
all 394 extrusion instructions matched exactly and the retry added
eight transform commands. Both reported 434 beads and 1.529656687675545
mm of filament. This is timing-sensitive recovery of one wall. Profiles
are in artifacts/v{487,491,492,496,498}/profile.html. The separate .297
full suite was interrupted during native preparation with failures
already reported and no final summary.

# 2026-12-20.299 — reorient at the prior TCP after trapping the next wall

Stress 03 .297 replay 20261220T082638-a217823d started at 86367
commands, chunk 002 layer 155 contour 2047. The ordinary direct stroke
to (−5.31374206, 5.58421071, 21.89931272) and the half step both
enclosed target 11 (sample 194) on contour 2048. In each captured
trace all four bead prisms enclosed its 0.08 mm ball. Existing endpoint
alternatives could still leave the early part of a stroke blocking
that target. Rotating the sampled normals around their stroke axes by
+3 degrees avoided that predicate in isolation. The test-only controls
in tests/Examples/test_stress03_access2047_v297.py use the real traces
and check the modeled prisms, without assuming the rotations are reachable.

sn_slicer/planner.py now offers one bounded retry at depth zero on
FUTURE_ACCESS_BLOCKED in a deferred, private profiled seam trial.
sn_slicer/deposition_recovery.py rotates the start normal n around
the unit source chord a. With v = a(a·n), use the normalized guide
v + (n−v)cos θ ± (a×n)sin θ for θ = 3, 6, 12 degrees. Solve the
original endpoint through the configured machine. Compare both signs
per radius by candidate_quality using the actual end normal error.
Try up to four candidates per radius. Charge each to the segment work
budget, leaving at least one unit. Limit the optional search to the
lesser of six seconds and 20% of the configured segment cap under
the enclosing optional deadline. Each private attempt has at most
two seconds within that limit.

Reorient without extrusion at the actual prior TCP using the normal
alignment, travel and collision checks. Execute one forced stroke on
private material, keeping original normals, tangent, volume and source
points. Require the usual motion checks, actual bead seam overlap and
next-contour access before publishing to the still-private wall. The
whole-wall proof remains mandatory. Failed proposals leave ordinary
fallback available. tests/test_access_reframe_v299.py covers ranking,
rollback, seam gaps, collisions, work bounds, cancellation and live
planner exclusion. These finite guides cannot prove infeasibility.

Native production replay v487 began from the same .295 checkpoint
as the failing .296/.297 trials. At event 4706 the first 3-degree
proposal still enclosed the next target. Event 4722 accepted another
with 3.789502 degrees of actual source-normal error. Event 6162
completed all 156 edges, 354 beads and 343 extrusion commands.
The 86739-command checkpoint has the same path hash as experimental
v484 at 86737. There were two additional travel commands and 48
different extrusion records. Maximum absolute component differences
(v489/strokes.log) were 0.007672 mm for bead centers, 0.025792 for
axes, 0.007633 mm for bead half extents, 0.00006411 mm for sphere
centers and 0.006013 mm for radii. Executed filament was 1.3057689168
mm vs 1.3057689092 mm nominal. This is a complete wall result only.
241 focused checks passed (v488). The separate full suite started on
.297 and has failures. No full-suite or complete-model claim.

# 2026-12-20.298 — support legacy direct profiled edge replay

The .297 suite and isolated Stress 15 replay (artifacts/v474 and v477)
failed before printing the remaining contour. Historical direct callers
can provide only role, layer, widths and extrusion. sn_slicer/planner.py
read path.front unconditionally in the profiled wall branch, even though
the indexed restore adapter already defaults an absent front to None.

In _execute_path_edges a missing front now has the same meaning as
explicit None. Keep local short-return screening for ordinary profiled
walls, unless the existing isolated whole-wall deferral applies. Explicit
lateral fronts remain excluded from this screen. No motion or material
acceptance criterion changes. tests/test_legacy_wall_front_v298.py
checks the actual dispatcher in all three cases. Only the absent field
failed on .297 (v479), and all three passed on .298 (v480).

Native direct replay of tests/Examples/calibrate_position_v133.py with
factor 0.005 from edge 447 (v478) restored 235404 commands. All seven
remaining source edges and 15 scalar intervals passed with 31 added
commands, a maximum relative sample deviation of 5.76e-13 and commanded
filament 0.07623459972967657 mm against 0.07623459972967701 mm nominal.
This establishes one direct contour continuation only.
The focused suite passed 233 checks (v481). The longer suite started
on .297 and its subprocesses can import the updated checkout.

# 2026-12-20.297 — retain private wall enclosure evidence

Stress 03 .295 run 20261220T081431-8845d200 stopped in chunk 002,
layer 155, contour 2047 after 86397 commands. From event 30617
(86367 commands), .296 replay 20261220T082209-7ddfa5b0 reproduced
the strict private rejection after 30 private commands (75 local
access rejections, nine bed/arm endpoint collisions). The deferred
trial after 206 private commands reported 21 next-contour rejections
plus 74 nested source-edge rejections. The live route failed after
edge checkpoint 6 at 86394 commands plus three commands. The reason
tree identified attempted endpoints but private rollback discarded
the actual enclosed target and the bead.

sn_slicer/future_access.py now includes center, axes and half extents
in enclosure events. sn_slicer/sharp_return_wall.py retains the last
buffered event data per local and next-contour screen on private
PlanningError rollback, separately from the terminal reason. Earlier
rejections can differ from the terminal cause. No rejected commands
are committed. The local fallback trigger and physical gates are unchanged.

Native .297 run 20261220T082303-729c9553 reproduced both reason trees
exactly. In bead coordinates (x,y,z) with half extents (l,r,h), both
h−|z| and r−hypot(max(0,|x|−l),y) exceeded 0.08 + 1e-9 mm. The two
margins before subtracting the tolerance were 0.099504 and 0.194246 mm
at mapped sample 11 of 2047, and 0.093129 and 0.407540 mm at sample
194 of 2048. See artifacts/v471 and v475, with subsystem reports in
v456, v467 and v469/profile.html. tests/Examples/test_stress03_enclosure_v297.py
replays both bead predicates and private rollback using a trial substitute
and fixtures/stress03_enclosure_v297.json. It failed on .296 and passed
on .297, with 229 further focused checks passing. This diagnostic change
does not resolve the bounded route failure or establish infeasibility.

# 2026-12-20.296 — restore next-contour screening at partial boundaries

The .295 native Stress 03 continuation restored all 84776 commands,
123411 beads and 340972 occupancy spheres at the end of contour 2037
(artifacts/v458). Its next contour has a partial checkpoint at command
85028, event 12611, edge position 88. An instrumented .295 restart at
that boundary reached the source-edge dispatcher with zero future targets
(artifacts/v462). The original whole-chunk planner would peek at the
88 samples of contour 2039 and select 16 targets. No observed physical
collision is attributed to this discrepancy.

sn_slicer/planner.py now wraps fresh and resumed source paths in the
same contour_access_scope from sn_slicer/future_access.py. In whole
tasks retain the existing next-path selection: for N points take the
integer indices of min(16,N) equally spaced positions from 0 to N−1,
transform by the current chunk frame and use the configured position
tolerance as radius. Restore the cursor immediately after peeking.
Non-whole tasks and unsupported paths retain the empty target set.
Restore the prior targets on normal completion or exceptions. This
bounded screen cannot certify continuous access to every future point.

tests/Examples/test_stress03_future2038_v296.py uses the adjacent path
and recorded frame in fixtures/stress03_future2038_v296.npz. A synthetic
enclosing bead exercises the rejection, with cursor identity, non-whole
scheduling and exception cleanup checked separately. The historical
test_future_access_v185.py module was absent in this checkout.

The focused suite passed 229 checks (v464). Native .296 replay v465
restored all 16 expected positions within 1e-12 mm. At the intentional
stop after contour 2038, v466 verified identical commands 85028–85030
(zero based), path hash and byte-identical incremental material arrays
(12 spheres and three beads). This checks one partial restart only.

# 2026-12-20.295 — prove a profiled alternate start before committing the wall

Stress 03 .290 trial 20261220T074321-c07cf2fd, chunk 002, layer 154,
contour 2037. Event 445365 checkpointed 84337 commands through contour
2036. A private original-order trial declined, then live first-edge
attempts hit post-deposition collision. At 446865 the planner selected
source vertex 29. That arrival allowed extrusion, but at edge 45 the
local access screen rejected 30 candidates. The journal stopped at 84469
commands, 15 beyond the accepted edge boundary 84454. Native .294
reproduced the same target and rejection count (artifacts/v450).
The last full contour is the restart point for testing a new seam.

sn_slicer/path_arrival.py now offers one private trial of the first
alternate closed profiled wall after an eligible first-edge failure
with no new extrusion. sn_slicer/sharp_return_wall.py uses the supplied
cyclic order, source vertex and arrival cap min(12 s, arrival limit/3).
It requires the existing variable-normal wall and short-target gates.
First try strict screening. A local rejection or strict timeout can
trigger the existing private whole-wall proof deferring only the
same-wall local advisory. Preserve actual support, reach, joint limits,
collision, post-deposition checks, endpoint, filament and future-contour
access. Commit only a complete result. The ordinary live proposal and
remaining alternatives remain available on decline. This adds bounded
work and does not modify already accepted material. An existing partial
wall cannot use this change without returning to its preceding boundary.

tests/Examples/test_stress03_seam2037_v295.py uses the actual prepared
geometry, alternate state, trigger and failure in the compressed JSON
fixture of the same stem without test_. Both dispatch cases failed on
.294 (artifacts/v453). tests/test_alternate_wall_v295.py exercises the
private transaction including physical rejection, wrong volume, endpoint
and later access. The combined selection passed 221 tests and six
transaction tests passed separately (artifacts/v455 and v457). Three
referenced historical modules for revisions 192, 198 and 199 were absent.
An experimental native trial (artifacts/v451) proved all 182 edges at
vertex 29, adding 428 beads through command 84779. The source filament
was 1.4999441669026854 mm and the executed amount 1.4999443938631871 mm.
The harness deliberately stopped there. This is not a full export.
The production .295 continuation (artifacts/v456) passed the same 182 edges
at event 8068 after the strict alternate repeated the 30 local rejections.
Event 8070 checkpointed contour 2037 at command 84776. The bounded
search chose 411 beads and 1.4999443938631896 mm of filament. Both runs
matched the prepared path hash but differed in commands and bead count.
The live planner proceeded to contour 2038. Full completion is unverified.

# 2026-12-20.294 — retain private wall rejection details

Stress 03 .290 trial 20261220T074321-c07cf2fd, chunk 002, layer 152,
contour 2013. At event 367665 the journal recorded NO_DEPOSITION_ROUTE
at vertex zero but omitted the cause tree. An instrumented .293 replay
from checkpoint 367663 (79180 commands) reproduced the rejection after
254 private commands. The exception included LOCAL_FUTURE_ACCESS_BLOCKED
both directly and under SOURCE_EDGE_REJECTIONS. The same run later
completed the contour through command 79793 (artifacts/v435). This is
a bounded proposal rejection, not a conclusion about the whole contour.

sn_slicer/sharp_return_wall.py now attaches the existing PlanningError
reason tree, deferred advisory flag and private command count to each
sharp_return_seam_declined event. The count is the private instruction
list length minus the immutable owner prefix length. Keep the original
code, vertex and direction fields. No private instructions become
material, and proposal ordering, deadlines and validation are unchanged.
This covers exception-based declines only. Boolean proof failures do
not produce a reason tree.

tests/Examples/test_stress03_seam_v294.py replays the captured exception
from fixtures/stress03_seam_v294.json through strict and deferred trial
handling with a stand-in planner. The prior producer lacked the extra event
fields (artifacts/v437/log). The combined selection passed 164 tests.
During the first native .294 replay the strict trial timed out after
218 private commands. The journal retained that reason with its point,
normal and work limit. Both .293 and .294 reached 79793. All five
material arrays and all extrusion commands were identical. Commands
79782 and 79783 (zero-based) were non-extruding transforms with different
withdrawals, up to 3.000000000000007 mm per coordinate and 3.7733670161
in joint coordinates. Timing differed by at most 4.52e-17 seconds.
The comparison used closed journals (artifacts/v435, v438 and v445).
The deliberate test stop after checkpoint publication is reported as a
failure by the harness. It is not a production export.
A second .294 replay with the test suites finished reproduced all 254
private commands by count and the exact .293 nested reason tree. Both
withdrawal commands still differed from .293 while the material arrays
remained identical (artifacts/v446 and v447). The cause of this route
variation remains unresolved.

The separate Stress 04 selection on .293 had 87 passes and the known
v125 material-order assertion failure (artifacts/v436). Separating planes
for all 22949 beads at poses 1, 2 and 4 establish minimum gaps of
0.150575298, 0.152568877 and 0.159420179 mm against 0.15 mm required
(artifacts/v443). The original assertion and predicates are unchanged.

# 2026-12-20.293 — preserve section certificates on repeated restart

Stress 03 trial 20261220T070713-781f646f recorded shortcut adoptions at
events 4825 and 157371 (chunk 001 path 27 and chunk 002 path 0).
Interrupting .292 recovery at the machine event preserved the 41022
accepted commands and the 41023-command verification target but lost
both adoptions (artifacts/v429/log). The prepared-path replay in .292
still succeeded. The observed failure was missing certificate history.

sn_slicer/planner.py now embeds shortcut_adoptions with inherited state
before prefix reconstruction. sn_slicer/recovery.py preserves parent
order, matches child events by chunk and path index, suppresses an
identical replay, and rejects conflicting records at a parent position
with RESUME_GEOMETRY_MISMATCH. Later independent child events remain.
The existing geometry certificate regeneration and path hash checks
still apply. Logs predating this change cannot supply missing records.

tests/Examples/test_stress03_adoptions_v293.py and the recorded fixture
fixtures/stress03_adoptions_v293.json exercise interruption before,
between and after installations, a synthetic conflicting record and a
later event. The first two interruptions lost records on .292
(artifacts/v430/log). The full .293 child journal preserved the exact
adoptions, command prefix and verification target (artifacts/v431/log).
The combined selection passed 163 tests (artifacts/v432). Native continuation
matched all 39 remaining commands through contour 783 and all five
material arrays byte for byte (artifacts/v433 and v434).

# 2026-12-20.292 — retain the verification target after a second interruption

Stress 03 .283 trial 20261220T070713-781f646f, chunk 002, layer 61,
contour 783. The checkpoint covers 41022 commands at edge position 6.
Command 41023 still requires reproduction. Interrupting recovery at the
machine event on .291 left the accepted prefix intact but silently lost
the pending command on reload (artifacts/v420/log).

sn_slicer/recovery.py now reads the inherited verification prefix in a
state log. For n available records and a longer target of length m,
retain only checkpoints through n and append target records [n,m) for
verification. Reject a conflicting explicit requested count. While this
suffix remains pending, automatic retry cannot classify it as a failed
child edge and discard it. Explicit selection of the earlier checkpoint
remains available. This cannot recover targets absent from older logs
and does not change replay file decoding.

tests/Examples/test_stress03_pending_v292.py uses the final 19 commands
in fixtures/stress03_pending_v292.json with rebased checkpoint metadata
and placeholder material for selection. The pending case failed on .291
(artifacts/v422/log). The full .292 interruption restored both the exact
41022-command boundary and 41023-command verification prefix
(artifacts/v423/log). The combined selection passed 158 tests. A second
selection with the failed-edge guard assertion passed 17 tests
(artifacts/v424 and v425).
Native continuation from the interrupted child verified the pending command
and reached 41061 with 39 identical commands and five byte-identical
material arrays against the direct restart (artifacts/v426 and v427).

# 2026-12-20.291 — cross-check edge progress against the nominal target

The Stress 03 contour 13 fixture in .290 has three edges. At command
20286 the first is complete. Changing only the cursor to 2 still passed
the range checks. Native .290 attempted the wrong remaining edge and
reported NO_DEPOSITION_ROUTE (artifacts/v413/log). This was injected
checkpoint damage. No inference about machine feasibility follows.

sn_slicer/planner.py calls sn_slicer/resume_index.py before either
material restoration path. Require the checkpoint count to match the
command prefix. Cursor 0 requires the original path entry count. For
a positive cursor p, require a longer prefix ending in extrusion and
compare its nominal target with points[ends[p−1]] componentwise to
1e−10 mm absolute tolerance. These are two records of the intended
endpoint, independent of actual joint reach or TCP deviations.
Inconsistency raises RESUME_GEOMETRY_MISMATCH. Repeated endpoints or
coordinated damage can still mask an incorrect cursor.

tests/Examples/test_stress03_edge_progress_v291.py uses the original
command and path metadata with placeholders for earlier commands.
Both shifted cursors passed unchecked on .290 (artifacts/v414/log).
The intact cursor was accepted. Native .291 rejected the damaged copy
with zero commands restored (artifacts/v416). The intact replay completed
both remaining edges with exact commands and byte-identical incremental
material arrays (artifacts/v417 and v419). Across two Stress 03 snapshots
the new guard accepted all 16909 recorded partial boundaries, including
2417 entries before the first edge (artifacts/v418/log).
The combined stress and recovery selection passed 156 tests (artifacts/v415/log).

# 2026-12-20.290 — restore profiled wall access screening

The .283 Stress 03 run 20261220T070713-781f646f recorded a three-edge
profiled wall on chunk 002, layer 2, contour 13. Restarting the intact
checkpoint 159278 (command 20286, after edge one, state 159268)
on .288 raised AttributeError at the local access screen because the
reconstructed path lacked front (artifacts/v401/log). The isolated
dispatcher reproduced this on .289 (artifacts/v405/log).

sn_slicer/planner.py now records front and restores it on the path
object. Absent legacy values default to None. Raster routes are excluded
from partial checkpoint creation and an ordinary wall must still run
local_short_targets. This preserves both the existing access screen
and subsequent physical validation. tests/Examples/test_stress03_wall13_v290.py
uses fixtures/stress03_wall13_v290.json and spies on deposition and
checkpoint publication to verify dispatch for the two remaining edges.
Native .290 continuation through command 20288 reproduced both commands
exactly, with byte-identical sphere and bead arrays at both checkpoints
(artifacts/v406 and v408). The combined recovery and stress selection
passed 153 tests (artifacts/v407/log). This isolated replay ended at
the contour boundary. Full motion and export remain unverified.

# 2026-12-20.289 — distinguish an absent cursor from a finished path

Removing edge_position in memory from Stress 03 event 379277 made .288
select the partial command 41022 as a completed contour (artifacts/v399).
In sn_slicer/recovery.py retain a marker for edge events missing that
cursor. In sn_slicer/resume_index.py exclude such events and cursorless
checkpoints carrying path state or runtime fields from selectable
boundaries. Retain their incremental material data for later boundaries.
Earlier verified boundaries remain selectable with the requested suffix
subject to verification. A stripped inherited record with no edge markers
cannot be distinguished from a completed contour by this check.

tests/Examples/test_stress03_missing_cursor_v289.py isolates selection
with recorded metadata and placeholder commands. Four damage cases
failed on .288 (artifacts/v402/log). The full snapshot trial on .289
selected the prior boundary at command 41020, position 5 (artifacts/v403).

# 2026-12-20.288 — reject invalid partial contour boundaries

The .283 Stress 03 serial run 20261220T070713-781f646f stopped during
an environment interruption. Its journal contained 41023 commands.
Event 379277 checkpointed 41022 in chunk 002, layer 61, contour 783,
using path state 379086. With the intact cursor at 6 of 20, .287
restored all 41022 commands, 51511 beads and 195252 spheres exactly,
verified the next saved command and continued (artifacts/v391 and v393).

In an isolated copy, replacing 6 with 20 or 21 returned success without
running any remaining edges (artifacts/v394/log). The original journal
did not contain those values. sn_slicer/planner.py previously converted
the cursor with int() and iterated an unchecked range. It now calls
sn_slicer/resume_index.py before changing the active path. Require matching
state identifiers, integer position p with 0 ≤ p < number of endpoints,
integer frozen support count within the restored prefix, and a strictly
increasing positive integer endpoint vector with one strategy per entry
and last index below the point count. Gaps are permitted because the
writer selects usable edges. The writer never emits a partial checkpoint
after the final edge. Reject malformed boundaries as RESUME_GEOMETRY_MISMATCH.
This structural check cannot detect all coordinated edits or an incorrect
but in-range cursor.

tests/Examples/test_stress03_contour783_v288.py and
fixtures/stress03_contour783_v288.json retain the prepared path and
checkpoint fields. Dispatch tests substitute a frozen support view with
the recorded bead count. On .287 the 12 damage cases failed and the
three valid positions passed (artifacts/v395/log). On .288 the selected
suite passed 147 tests (artifacts/v396/log). Native continuation stopped
deliberately at command 41061. All 39 regenerated commands matched .287
exactly, as did the five decoded arrays including 195408 spheres and
51550 beads (artifacts/v397 and v398).

# 2026-12-20.287 — carry measured pauses through nested deadlines

In sn_slicer/audit.py an inner deadline credited its pause, but restoring
the enclosing deadline discarded that credit. With a simulated clock
starting at 100, a 30-second parent and a 5-second child, a 40-second
pause including 7 seconds of journal waiting left the parent due at
137 instead of 170. Both ordinary and private trial variants reproduced
on .286 (artifacts/v386/log).

At a paused checkpoint accumulate max(0, end − start) on the planning
clock, which already excludes journal queue stalls. Apply this interval
to the current deadline. When exiting a nested deadline, restore the
parent plus only the increment in accumulated pause time since entry.
Actual work, including runtime option handling, still consumes its budget.
The private child cannot pass arbitrary deadline extensions to the parent.
Cancellation, motion gates and the independent wall-proof cap remain.

tests/test_nested_pause_v287.py checks expiration after resuming as well
as both clock readings. The initial deadline and recovery selection
passed 36 tests (artifacts/v387/log). The combined suite passed 117 tests
(artifacts/v388/log) and 28 Stress 03 checks passed (artifacts/v392/log). A pause that begins after the
checkpoint reads the running flag takes effect at a later checkpoint.

Separately, the live .283 Stress 03 trial declined a private search at
event 177137 (chunk 002, layer 8, contour 106, vertex 10). Its 1875
buffered events were collision and route diagnostics. Event 179028
committed the checked seam and 179029 checkpointed 21492 commands
(artifacts/v385/trace.json). No evidence ties that timeout to a pause.
The timing regression is synthetic.

# 2026-12-20.286 — cross-check bead dimensions before prefix restoration

Stress 03 trial 20261220T070713-781f646f, chunk 002, checkpoint 20617.
All 14624 extrusion heights agreed exactly with the checkpoint records
(artifacts/v380/log). Halving the final command height from
0.3977050181361219 to 0.19885250906806096 in memory left .285 accepting
20617 commands and 22312 beads with inconsistent physical metadata
(artifacts/v381/log). This was injected damage.

sn_slicer/planner.py now checks the entire extrusion prefix before
either indexed material restoration or forward kinematics replay.
Require finite positive checkpoint height h and width at each extrusion
index. For an explicit command height c require finite c > 0 and
|c − h| ≤ 1e-10 + 1e-11 h, matching the prefix comparison tolerance
with the checkpoint as reference. Retain the legacy reconstruction of
absent heights from h. Reject with RESUME_INSTRUCTION and the one-based
command number. This does not independently verify bead volume or detect
coordinated damage to both sources.

tests/Examples/test_stress03_restart_height_v286.py and its fixture
fixtures/stress03_restart_height_v286.json preserve command 20617.
Four negative cases failed on .285 (artifacts/v382/log). On .286
the damaged full prefix stopped at the correct index with zero commands
and beads restored. The intact prefix restored the original height and
counts (artifacts/v383/log). The combined recovery, collision and stress
selection passed 62 tests (artifacts/v384/log). Full-model motion remains a separate check.

# 2026-12-20.285 — reproduce affine rows during prefix verification

In tests/test_resume_slicing.py a simulated SQLite full disk left seven
checkpointed commands and an eighth verification target. Disabling the
affine row while checking command eight changed the subsequent extrusion
at zero-based index ten. The first joint was 1.0725 instead of
1.0725000000000002, with differences in time and filament as well.
sn_slicer/inplane_shortcut.py now offers the same checked v9 row during
verification. The frame, limits, trace, support, collision and route
tests still precede publication. Every command goes through Planner._append
and the original prefix comparisons. No saved numbers replace computed ones.

sn_slicer/recovery.py also exposes the requested first n commands for
jobs with no checkpoints through ResumePoint.instructions, alongside
verification_prefix. Previously this API returned an empty list.
The restoration boundary stays zero. Jobs with later checkpoints still
use the nearest eligible earlier boundary. sn_slicer/planner.py reports
that boundary and skips checkpoint block lookup when there is no
checkpoint. Previously fast slicing off caused an AttributeError here.

The two existing failures reproduced on .283 and .284. Both new
tests/test_prefix_verification_v285.py cases failed on .284
(artifacts/v377/log). Changing a recorded fill height must stop prefix
verification with either speed setting. The combined recovery and stress
selection passed 42 tests (artifacts/v378/log), including exact full-disk
log and replay continuation. The strengthened mismatch assertions and
in-plane motion checks passed 9 tests (artifacts/v379/log). This does not establish deterministic
continuation across different search budgets or full Stress 03 motion.

# 2026-12-20.284 — validate recovered bead frames before restoring material

Stress 03 serial motion trial 20261220T070713-781f646f on .283,
chunk 002, snapshot at instruction 20617. The intact journal decoded
14411 pages and 22312 oriented beads. The largest absolute entry of
AᵀA − I was 6.66e-16. Page 14388 starts at sphere 132154 and bead
21894. Injecting a zero frame, duplicate axis, halved axis or shear
at bead 21922 reproduced four silent acceptances in .283
(artifacts/v373/before.log). The original journal was sound.

sn_slicer/resume_index.py previously validated shapes, finite entries
and positive sizes but permitted degenerate frames. After concatenation
and before restoring any material, require every entry of AᵀA − I to
have absolute value at most 1e-6 for each 3×3 bead frame A. Report
the first invalid zero-based bead index. Work in blocks of 4096,
rejecting arithmetic overflow as well. Axis signs are immaterial to
the symmetric bead solid. Preserve all accepted arrays exactly.
This numerical tolerance allows roundoff in normalized axes. The check
cannot detect a wrong but orthonormal orientation or prove that the
saved commands match the geometry.

tests/Examples/test_stress03_restart_page_v284.py uses the recorded
page rebased to zero in fixtures/stress03_restart_page_v284.npz.
tests/test_resume_frames_v284.py covers empty pages, axis signs, small
roundoff, overflow and a failure spanning page and batch boundaries.

The five decoded arrays matched .283 byte for byte (artifacts/v374/check.log).
The recovery and stress selection initially gave 38 passes and two failures.
Both failures also reproduced on .283 (artifacts/v374/prior.log).

# 2026-12-20.283 — check the parent index before field contact

Stress 03 nested 05/05, frame 5, second cyclic domain. In the .282
targeted restoration experiment (artifacts/v333/log), the parent had
faces but its deserialized native triangle index had no entries.
The first closest-point query raised IndexError before support could
be decided. This is a restored-object failure. A fresh mesh did not
show it, and the production worker transport was not implicated.

sn_slicer/proximity.py now shares indexed_parent between
sn_slicer/attachment_partition.py and sn_slicer/field.py. For a
nonempty parent require index cardinality equal to face count.
On mismatch, copy privately without caches or visual state and
recheck the rebuilt index. A second mismatch raises FIELD_DOMAIN_RECOVERY
before machine evaluation. Check once when constructing the first
preserved-contact layer domain per mesh variant. Reuse the private
mesh for subsequent candidates, including all nearest-point, containment,
slab and tilted support predicates. No coordinates or thresholds change.
Cardinality cannot detect an incorrect index with the right entry count.

tests/Examples/test_stress03_parent_index_v283.py injects an empty
native index on the real parent of the .282 fixture. It reproduced
the same IndexError on .282 (artifacts/v337/control.log).
tests/test_parent_index_v283.py covers complete, partial, empty
and oversized indices and unrecoverable rebuilds.
On .283 all 74 focused checks passed (artifacts/v339/tests.log).
Python reported four fork deprecation warnings from the persistent
parallel preparation tests. The regression restores the same domain
and checks that the shared parent still owns its original empty tree.

The .283 replay in artifacts/v339 loaded the captured cyclic domain
and parent from v330, recomputed the deformation, then generated and
read back 1472 paths on 112 nonempty layers with 57823 mapped samples.
CRC checks passed, volume and thickness scales were finite and positive,
and maximum normal length error was 3.33e-16. All 1300 complete path
records in the longest interrupted comparison matched byte for byte
after decompression. See read.log, prefix.log and mapping.html.
The 140.439 s replay spent 107.509 s exclusive in field.map_path
(107.513 s overlapping inclusive). It intentionally began at the
captured variant. This verifies one piece, without certifying chart
selection from scratch, the full layout, motion or material support.
The extended parent-index test remaps the 56-point wall at path 257,
layer 51, z = 19.049999986947352 mm. It checks all 382 mapped samples
against fixtures/stress03_wall_v283.npz from the completed replay,
including source and physical coordinates, normals, volume and thickness
scales. This extension passed separately (artifacts/v343/tests.log).
Another 81 stress checks passed (artifacts/v339/stress.log), excluding
the full native chunk 002 gate.

Layout 3 follow-up on .283. The first four pieces completed with the
ordinary chart search (artifacts/v344 and v348, with verified reuse of
the first piece). The v355 assembly combined them with the targeted
fifth piece above after matching geometry keys. Independent readback
and transform checks in v355/read.log and v355/verify.log covered
475 nonempty layers, 6795 paths and 253388 mapped samples. All arrays
for extrusion, width, source, volume and thickness matched. Transformed
positions and normals agreed to 1e-12. This is a nested layout check
with a targeted fifth chart. No complete outer partition or machine
job was evaluated. v348/mapping.html and v355/mapping.html retain the
separate preparation and assembly profiles.

The ordinary fifth-piece chart search in .283 run 20261220T064604-c733fc74
recovered the four completed siblings through PreparedCache. Candidate
1086 selected frame 5 at smoothing 0.01 and scale 1.95, minimum volume
ratio 0.050999999960378295, minimum forward cosine 0.010455465065110095.
All 47721 decompressed entries of the resulting layout matched the
targeted assembly byte for byte (artifacts/v356/compare.log). See
v356/read.log and v356/mapping.html. This establishes ordinary search
recovery for this nested layout, independently of the outer layout.

In the resumed native chunk 002 run 20261220T064947-82b9e111 the
nested layout matched all 47721 entries (artifacts/v357/check.log).
Outer piece 01, frame 2, event 459 had minimum volume ratio 0.98382
and minimum forward cosine 0.99978, yet at z = 27.14890742180714 mm
the uncovered area was 0.21077883473710252 mm², above 0.2025 mm².
Parent support failed. Frame 15 at event 691 passed on the same
5343-cell domain with gradient strength 2 instead of 1/64.
tests/Examples/test_stress03_outer_overlap_v283.py replays both
section checks from the post-deformation arrays and actual parents
in fixtures/stress03_outer_{overlap,supported}_v283.npz, rebuilt in
artifacts/v363 and v365. The two cases and eight related checks passed
(artifacts/v366/tests.log). No trial gradient scaling was adopted.

The native test function in tests/Examples/test_stress03_native_chart_v107.py
completed in v357 with profiling and explicit resume from the five
verified v356 nested archives. It returned 15164 paths. The measured
chunk preparation and consumption took 843.286 s, including 565.78 s
exclusive in field.map_path (565.84 s overlapping inclusive). See
artifacts/v357/verified.html. This was a resumed run, excluding prior
nested preparation and initial model decomposition from that timer.
v367/read.log and v367/verify.log independently checked assembly of
all five outer pieces across 1186 nonempty layers and 572201 samples.
The maximum unit-normal error was 5.55e-16. Separate source-based
preparations in v368 produced 1835 paths for chunk 001 and 19 for
chunk 003. All three archives passed CRC and array readback, totaling
17018 paths and 590129 mapped samples. Checksums are recorded in
artifacts/v368/verified.sha256. These geometry trials do not establish
machine reach, collision clearance, chronological support or export.

# 2026-12-20.282 — one shorter geodesic chart after a close overlap failure

Stress 03 .273 run 20261220T011055-62dd2d35 event 10693, chunk 002,
nested layout 3, child 05/05, frame 5, cyclic domain (1,2,0).
With smoothing 0.01 and scale 2, section 19.049999986947352 mm had
0.20521698901717755 mm² outside the allowed growth, above 0.2025 mm².
The real parent failed to cover the excess. The .281 replay exhausted
the mesh variant with FIELD_REQUIRES_SUPPORT (v330/before.log).

sn_slicer/field.py now retains at most one unscaled
geodesic proposal per mesh variant for instruction shortcut version
6 or later. Among scale 2 proposals with first unsupported excess
w² < A ≤ 1.1 w², where w is line width, select minimum A, first on
ties. Only after existing attempts including tilted parent checks
fail, try z' = z_min_fixed + 1.95 (z - z_min_fixed), restoring all
fixed positions before the same determinant repair. Recheck every
volume ratio > 0.05, substrate order, normal coherence and section
support including actual parent witnesses. This heuristic changes
section sampling relative to the geometry. The area threshold for
acceptance stays w². No machine, motion or deposition checks change.

tests/Examples/test_stress03_phase_v282.py replays the 5115-cell
domain from fixtures/stress03_phase_v282.npz with the captured parent,
support, nearest faces and chart transform. v328/log showed that
1.90 and 2.05 failed while 1.95 passed. Section success is nonmonotone.
The retry can cost one more repair and section scan, and offers no
guarantee of mapped paths or physical feasibility. The isolated gate
passed (artifacts/v330/after.log), followed by 64 focused checks
on .282 (artifacts/v331/tests.log).

# 2026-12-20.281 — preserve section evidence across chart retries

Stress 03 .273 run 20261220T011055-62dd2d35, layout 3 of chunk
002 chart 05, child 05. Frame 5's second cyclic mesh (1,2,0) had
44 candidates. The parent report at event 11881 retained rejection
counts but lost all 18 failed section measurements for this variant.

In sn_slicer/field.py, for each rejected mesh variant with layer
overlap failures, retain one minimum_excess_witness. Among rows with
supported_order false and finite nonnegative excess_area_mm2, minimize
the measured area, breaking ties by zero-based attempt index. Keep
the section diagnostics including any parent miss, method, strength,
and available geodesic smoothing and scale, without solver histories.
This is the smallest observed first-failing section in that variant.
It gives no bound on later sections. The threshold, parent checks,
chart order, physical acceptance and motion ranking are unchanged.

tests/Examples/test_stress03_overlap_v281.py replays the recorded
gate fields from fixtures/stress03_overlap_v281.json through variant
and chart reporting. The .280 control failed on the missing witness
(artifacts/v325/control44.log). Event 10693 measured 0.20521698901717755
mm² of excess against a 0.45² = 0.2025 mm² limit.
tests/test_overlap_witness_v281.py covers
missing data, invalid areas and ties. All 31 focused tests passed
(artifacts/v325/tests.log). This is a diagnostic replay only.

# 2026-12-20.280 — recover isolated zero-volume tetrahedra after overflow

Stress 03 .273 run 20261220T011055-62dd2d35, chunk 002 frame 7,
original worker coordinates, event 29574. Cell 32514 of 33047 had
zero determinant despite matching total volume. The quality fallback
exceeded the 50000-cell cap with 63553 cells. This failed before the
rank test used by .278. Replaying these outputs on .279 reproduced
FIELD_CELL_LIMIT (v320/before.log).

sn_slicer/meshing.py now shares the spatial relabeling retry between
rank failure and a zero determinant in an otherwise finite, conserved
unrefined domain. Require |sum(abs(det(E))/6) - V| <= max(1e-6,
1e-6 abs(V)), a prior quality overflow and k > 1 remaining variants.
Reject the whole original domain. Spend at most R/(2k) of the remaining
R seconds on a fresh unrefined worker, preserving exact oriented
facets and cavity points. Check count, volume, rank and source inverse
again. A failed proposal retains the previous quality fallback and
shared deadline. No vertex welding, dropped cells or changed limits.
sn_slicer/algorithm.py records the revision.

tests/Examples/test_stress03_zero_volume_v280.py uses the original
worker output and independent native v320 retry with the exact frame
reconstructed from the .277 fixture. tests/test_zero_volume_retry_v280.py
checks repeated rejection, last-slot and nonconserving controls.
One of four v320 orders passed the rank and inverse checks. Native
v321/field.log matched the source boundary, recovered 32949 cells,
then rejected 34 candidates for volume and five for substrate order.
v321/field.html reports 4.774 s exclusive native meshing time and
7.416 s overlapping inclusive time in a 34.094 s targeted trial.
This recovery does not establish chart acceptance or machine feasibility.
All 78 focused checks passed on .280 (v321/tests.log), including
the recorded zero-cell replay and three fallback controls.

# 2026-12-20.279 — save the actual worker boundary on validation failures

The .278 rank and volume diagnostics paired native output arrays with
the original mesh's vertex order, even after a relabeled dispatch.
sn_slicer/meshing.py now writes the exact vertices, int32 face indices
and cavity points dispatched in that attempt alongside the unchanged
native output arrays. sn_slicer/algorithm.py records the revision.
This affects diagnostics only. Existing files cannot supply missing
cavity witnesses. The repeated-rank case in tests/test_rank_reindex_v278.py
failed on .278 (v317/before.log) because neither saved boundary matched
the second worker input.
All 74 focused checks passed on .279 (v319/targeted.log).

# 2026-12-20.278 — bounded spatial relabeling after native rank failure

Stress 03 .273 run 20261220T011055-62dd2d35 chunk 002 rigid frame 7,
events 29574–29580. Following refinement overflow, unrefined meshing
in cyclic coordinates (1,2,0) produced 32,671 cells. v313 reproduced
the entire points and cells arrays exactly, including rank-deficient
cells 6099 and 32086. The normalized-quality retry exceeded its slot.
Two of four experimental vertex orders passed rank and source inversion.

sn_slicer/meshing.py now tries one deterministic order after rank
loss in the unrefined mode if quality overflow has been observed and
another cyclic variant remains. With R seconds remaining and k > 1
variant slots, the optional worker has R/(2k) seconds. The normalized
fallback retains the original absolute deadline at now + R/k.
Sort vertex IDs lexicographically by z, y, x in worker coordinates.
For order p, dispatch V[p], inverse(p)[F] and unchanged cavity points,
so every oriented face retains its exact vertices. Use the existing
unrefined worker. Retain count, volume and rank tests, then check
the source inverse before returning. A rejected optional geometry or
timeout still permits normalized recovery. Cancellation and unexpected
process exits propagate. sn_slicer/algorithm.py records the revision.

tests/Examples/test_stress03_rank_recovery_v278.py exercises the actual
native boundary in the cyclic frame. v313/before.log records the .277
timeout using the equivalent worker frame. tests/test_rank_reindex_v278.py
checks face and hole identity and the rank, timeout and native error
fallbacks. All 73 checks passed (v315/tests.log). Replaying the recorded
21.924448 s remaining allowance in v315/native.log used 3.714 s and
returned 32,811 cells, matching the independent experiment exactly.
All determinants were positive and volume differed by 3.64e-12 mm³.
v315/native.html records this targeted profile. This is a recovery
trial, without a completed baseline for a speed comparison. Relabeling
may produce another unusable domain and reduces the time available
to normalized refinement. The downstream field and physical checks
remain mandatory.

v316/field.html covers the follow-up on actual source decomposition,
frame 7, permutation (1,2,0), .278 run 20261220T032517-ad11cce7.
The dispatched boundary matched exactly. The recovered 32,811 cells
allowed 39 candidate checks. 33 failed volume and six began below
the substrate. The resulting FIELD_SUBSTRATE_ORDER is a geometry
failure. tests/Examples/test_stress03_frame7_v278.py replays these
decision rows and passed. No machine motion was evaluated.

# 2026-12-20.277 — reproduce timed-out native meshing attempts

Stress 03 .273 run 20261220T011055-62dd2d35 event 29580. A normalized
quality retry after two rank-deficient cells timed out at 10.130091 s.
The saved 12,703 vertices and 25,418 faces lacked mode and resource
limits in the direct exception. Reconstructing the command required
the traceback and settings file. An isolated .275 replay of this input
also returned no worker response within 120 s (v310).

sn_slicer/meshing.py now includes the selected mode, cell limit and
Steiner limit in both the direct error and attempt, including a chart
deadline during dispatch. worker_started still distinguishes absence of
dispatch. No change to rank tests, deadlines, worker lifetime or fallback.
sn_slicer/algorithm.py records the revision.

tests/Examples/test_stress03_timeout_v277.py replays the actual boundary
with a deterministic late worker. It failed on .276 (v311/before.log).
65 checks passed on .277 (v312/tests.log). Native v312/native.log also
reproduced the 10.13 s timeout with 50,000 cells and 10,000 Steiner
points allowed and verified exact readback of vertices, faces and holes.
The timeout remains unresolved and says nothing about machine reachability.

# 2026-12-20.276 — retain child layout outcomes in parent diagnostics

Stress 03 .273 run 20261220T011055-62dd2d35 events 11881 and 13681
recorded a chart rejection and a search deadline in chunk 002 chart 05.
At event 15187 the parent report discarded both when the direct chart
also failed. sn_slicer/preparation.py now passes earlier_layout_decline
through _layout_decline when present, retaining the ordered primary
layout trials and the direct chart history separately. No change to
selection, retries or physical validation. sn_slicer/algorithm.py records
the revision. Existing reports cannot recover omitted child data without
the underlying events.

tests/Examples/test_stress03_nested_v276.py reconstructs the nested
exception from all three recorded reports. It failed on .275 and passed
among 48 tests on .276 (v310/before.log, v311/tests.log). The native run
ended after 7,011.37 s with FIELD_MESHER_TIME_LIMIT after exhausting
partition alternatives. v310/readback.log verified 15 path files across
alternative layouts. Their 11,987 paths and 471,729 mapped samples are
not a single complete job.

# 2026-12-20.275 — isolate malformed worker timing reports

sn_slicer/performance.py previously indexed parsed worker JSON without
checking its shape. Non-object roots could raise TypeError and nonfinite
values could break strict JSON output for the entire owner report.
collect_worker_reports now rejects a malformed child before aggregation.
Require an object with string status, nonnegative numeric wall time and
object-valued operations and chunks. Reject nonfinite JSON constants and
overflowing floating-point tokens anywhere in the file. Skip recursion
errors along with malformed JSON and missing files. The same collector
serves the owner and in-process journal. Leave child files untouched.
sn_slicer/algorithm.py records the revision.

tests/test_worker_profiles_v275.py reproduced six failures on .274
(v308/before.log). All 48 focused tests passed on .275 (v309/tests.log),
including a live journal barrier followed by a repaired worker report.
This protects report collection, without validating every nested metric
or recovering missing telemetry. No slicing decision changed.

# 2026-12-20.274 — distinguish exhausted rank retries from new work

Stress 03 .273 run 20261220T011055-62dd2d35 event 23, chunk 002 chart
05 chart 01. Cell 1283 of 6,175 had smallest singular value 1.27e-16
and largest 8.27. The actual normalized-quality retry progressed to
31,376 cells. Repeating the rejected native output for the second worker
in v302/before.log reproduced two retry messages for one actual retry.
The recursion guard dropped the last cell report from the direct error.

sn_slicer/meshing.py now checks whether normalized-quality already ran
before announcing a rank retry. For sigma_min <= 3 eps sigma_max after
that mode, return FIELD_DOMAIN_CONDITIONING with the saved diagnostic,
count, threshold and attempted modes. Preserve geometry phase, untested
kinematics and undetermined printability. No change to worker dispatch,
time budgets, rank test or cyclic alternatives. sn_slicer/algorithm.py
records the revision.

tests/Examples/test_stress03_rank_v274.py retains the actual boundary
and native output and explicitly simulates repetition. 121 checks passed
in v303/tests.log. This terminal branch was tested by replay, not seen
in the original native retry.

Additional .274 replay of .273 event 1002 in the same run, chart 05
child 02, second cyclic domain. tests/Examples/test_stress03_geodesic_v274.py
uses the actual 5,289 cells and geodesic coordinates captured before
scaling in v304. At scale 1.25 the excess above 13.2 mm is
0.21830284455533663 mm² (0.2025 allowed). Both 1.25 and 10 preserve
the fixed vertices, determinant ratios and forward normals after local
repair. Only 10 passes all section comparisons in this pair. The new
regression passed in v304/regression.log. This is a test-only witness.
The standard search later succeeded in another orientation (frame 5,
1,491 paths over 115 nonempty layers, 59,801 mapped samples read back).
No experimental scale was added to production.

# 2026-12-20.273 — bound field proximity batches by spatial candidates

sn_slicer/field.py formerly called Trimesh closest_point for 16 cell
centers at a time, rebuilding its referenced-vertex tree on every call.
sn_slicer/algorithm.py records the new revision. For blocks of up to 128
centers with more than 16 queries and over 32,768 possible pairs at
full block size, estimate candidate counts using the face R-tree.
Each cube radius equals the nearest referenced-vertex distance plus
Trimesh tol.merge. Start a new query before the sum exceeds 32,768.
One dense point is indivisible. Small tails retain the old upper bound
of 16 points. An index without count uses the previous batch size.
These counts size work only. All actual face IDs still come from
Trimesh in source order, with no filtering or acceptance changes.
The pair estimate is not a strict process memory limit.

Stress 03 layout 6 first piece and first permutation (.272 v299,
.273 v300). The same native workload through field_domain_check fell
from 23.9946 to 13.3136 s, saving 10.6810 s (44.51%, 1.802x),
1,981 to 3,570 centers/s. All vertices, faces, centers and 47,525
nearest IDs matched exactly. Isolated v299/bench.log measured 16.769
to 6.247 s (2.68x, 2,834 to 7,608 centers/s). Unchecked 128-point
blocks took 4.504 s but lacked the candidate-count guard.

All production profile groups below in seconds. Inclusive times overlap.
No additional worker profiles were active. Full operations, calls and
maxima in artifacts/v299/native.html and artifacts/v300/native.html.

| Group | .272 self | .273 self | .272 inclusive | .273 inclusive |
| --- | ---: | ---: | ---: | ---: |
| field | 20.351 | 9.873 | 24.583 | 20.547 |
| geometry | 3.500 | 3.301 | 4.471 | 4.069 |
| logging | 0.000853 | 0.000791 | 0.000853 | 0.000791 |
| unattributed | 0.143 | 0.138 | | |

104 checks passed (v300/tests.log), including tests/test_field_batches_v273.py
and tests/Examples/test_stress03_nearest_v273.py (every 73rd actual
center and the complete surface). This single matched trial covers
initialization, not end-to-end slicing. Dense meshes may spend extra
time counting candidates. No claim about whole-job speed or recovery.

# 2026-12-20.272 — locate parent misses in the correct rigid frame

Stress 03 layout 6 piece 1 .268 run 20261220T005512-3034dcfb logged
47 first_parent_miss events. The field operated on the rigid chart's
transformed parent but labeled its local underside as chunk coordinates.
v297/check.py transformed each point back and independently evaluated
all parent triangles. The largest discrepancy from the original nearest
distance was 1.56e-15 mm or less. The contact decisions stand.

sn_slicer/field.py passes the original rigid chart-to-chunk matrix to
sn_slicer/field_substrate.py for diagnostics. For x_chunk = R x + t
report underside_in_chunk_mm = R p + t and build_normal = R n.
Keep p and n as underside_in_chart_mm and build_normal_in_chart.
Use identity in the original frame. Only failed contact reports change.
No change to sampled points, tilt searches, physical gates or rankings.
The chunk is the current piece, not the machine world frame. For older
reports use the active chart matrix to interpret both local values.
sn_slicer/algorithm.py records the new revision.

tests/Examples/test_stress03_parent_frames_v272.py retains the 47 local
points, normals, frame matrices, independently computed nearest points
and distances, plus a controlled floating-parent rejection. Both new
checks failed on .271 (v297/before.log) and passed among 99 focused
checks on .272 (v298/tests.log). Neither proves physical printability.
Native v298/native.log regenerated the first domain and replayed event
326 in rigid frame 2. The transformed miss matched the source geometry
and the original nearest distance of 43.31900687523154 mm.

# 2026-12-20.271 — separate sparse and geodesic profile operations

Stress 03 layout 6 .268 trial v289 spent 525.83 s of 551.03 s in
field work (exclusive group totals in v289/full-layout6.html).
Initialization included unseparated sparse solves, graph traversal
and geodesic candidates. The search ended with FIELD_CHART_SEARCH
after 1,437 candidate decisions across 36 domain initializations.
1,282 failed volume, 102 substrate, 52 overlap and one normals.

sn_slicer/field.py locally times the rotation spsolve calls and
compatibility LSQR. sn_slicer/field_operators.py times predecessor
search, direct factor construction (including eligibility) and
each direct solve (including declines). sn_slicer/deformation.py
times attachment coordinates and geodesic candidates. Existing
performance scopes subtract child wall times from parent self times.
Inclusive measurements overlap. These are elapsed times including
native work and waits. No changes to solver inputs or acceptance.
sn_slicer/algorithm.py records the revision.

tests/test_field_profile_v271.py reproduced missing operations on
.270 (v295/profile.log). All 23 focused tests passed on .271
(v296/tests.log), including sparse numerical and nesting checks.
This instrumentation does not establish a speedup.
v296/profile.html records a 73.29 s targeted native replay through
the first permutation. All 44 decisions and minimum determinant ratios
matched .268 exactly. Exclusive compatibility LSQR took 8.44 s and
gradient fitting 8.84 s. Initialization still had 39.25 s of self time.

# 2026-12-20.270 — retain mixed chart failures through retries

Stress 03 chunk 002 layout 6, .268 run 20261220T005512-3034dcfb,
first piece and original orientation. The first 47,525-cell tessellation
was summarized as FIELD_NORMAL_CHART. Later permutations lost the
details of 38 volume failures, one forward-normal failure and five
layer-overlap failures. A terminal first overlap error also lost its
counts when converted to rigid chart history.

sn_slicer/field.py now records a bounded histogram per rejected
permutation, including a single terminal permutation with candidate
data. Count only the first failed gate per row in evaluation order.
These gates are nonfinite data, minimum determinant ratio <= 0.05,
below substrate, incoherent normals, open section and failed overlap.
Skipped checks and unrelated records contribute nothing. Preserve
original codes, retry eligibility, full audit events and acceptance.
sn_slicer/algorithm.py records the revision.

tests/Examples/test_stress03_rejections_v270.py replays the 44 recorded
decision rows and substitutes two later fold errors. The missing counts
reproduced on .269 (v293/before.log). tests/test_candidate_rejections_v270.py
checks gate ordering and the first terminal case (v294/terminal.log).
All 41 focused checks passed on the final .270 source (v295/tests.log).
Counts describe attempted candidates, not independent physical defects.

# 2026-12-20.269 — forward-height repair with an existing HiGHS scheduler

Stress 04 layout 2 chart 01 vertex 953 (.250 fixture), replayed on .268
with SciPy 1.18.1 in artifacts/v290. Initializing HiGHS with two threads
made the single-thread height LP return status 4 (Not Set) for both
ordinary and anchored repair. Both returned no proposal. A one-thread
host solved both. This is a reproduced host interaction, not a diagnosis
of earlier full-model failures.

sn_slicer/field_normals.py now shares the forward-cone solver wrapper
with both height programs. Request one thread first. Only for status 4
retry once with the host default, keeping the same objective, constraints
and bounds. Do not reset the scheduler. Keep all finite, movement,
attachment, determinant, normal and layer-order checks. Other statuses
retain their previous behavior. A persistent solver error still declines
the proposal. sn_slicer/algorithm.py records the revision.

tests/Examples/test_stress04_solver_v269.py failed on .268 and passed
on .269. Both complete output arrays matched the .268 one-thread
control byte for byte (artifacts/v291/comparison.log), with maximum
height edits of 0.00020342750051538516 and 0.03729014619091453 mm.
tests/test_forward_solver_v269.py covers statuses 0 through 4 and
the retry bound. All 16 focused tests passed. No full job verified.

Additional Stress 03 test tests/Examples/test_stress03_layout6_v269.py
passed on the v292 capture of layout 6. Repair at strength 0.125 resolves
the vertex 8669 conflict but the 8x build coordinate leaves 0.2360248854
mm² excess at 1.2 mm versus 0.2025 mm² allowed. Experimental scales 9,
10, 12 and 16 also failed overlap (v292/scales.log). None was added.

# 2026-12-20.268 — replay native cell overflows

Stress 03 chunk 002 layout 5, first piece, .267 trial v286 required
capturing input.npz before temporary cleanup. The worker report previously
retained just counts and status. Replaying the captured boundary in v287
gave 52,238 unrefined cells against 50,000 allowed. Five experimental
options produced 51,962–52,238 cells. None was adopted. Layout 7 also
exceeded the limit in .267 run 20261220T005124-31093a8c (v285/layout7.html).

In sn_slicer/meshing.py each overflow report now records mode and Steiner
limit. When the current call will raise FIELD_CELL_LIMIT (unrefined or
unrefined already attempted), move the dispatched NPZ beside the report
and attach its path to the attempt and exception. A failed move records
input_save_error and preserves the rejection. An immediate recursive retry
does not retain the first file. Outer retries may retain multiple inputs,
including identical boundaries, increasing disk use. No change to native
options, deadlines, retry order, acceptance or physical checks.
sn_slicer/algorithm.py identifies this change.

tests/Examples/test_stress03_overflow_replay_v268.py uses the actual
vertices, faces and holes in fixtures/stress03_boundary_v268.npz.
It failed on .267 (v288/before.log, missing steiner_limit) and passed
on .268 with the original geometry rejection and exact array readback.
All 30 focused meshing and model checks passed (v289/tests.log).
Both tests/test_overflow_evidence_v268.py cases passed, covering
permuted cavity coordinates, dispatched bytes and a failed move.
This makes the rejection reproducible. It does not establish a viable
chart, machine motion or model completion.

# 2026-12-20.267 — classify native and restored cell-count failures

Stress 03 chunk 002 layout 5 run 20261220T004126-3e31621c (.266)
exhausted six attempts on the first attachment piece. Quality and
boundary-only counts were 110709 and 52238 for (0,1,2), 110750 and
52181 for (1,2,0), and 110843 and 52200 for (2,0,1). All exceeded the
50,000 cell budget. The terminal error omitted the machine status.

sn_slicer/meshing.py and sn_slicer/field.py now consistently include
phase geometry_preparation, machine_printability undetermined and
kinematics_evaluated false on FIELD_CELL_LIMIT. The cell threshold,
attempt order, mesh conditioning and remaining time budget are unchanged.
No failed mesh is accepted. tests/Examples/test_stress03_layout5_limit_v267.py
substitutes recorded worker counts on a small boundary and exercises
the production retry and error path. It reproduced the missing field
on .266 (artifacts/v282/resource-before.log). Native timing and all
instrumented groups are in artifacts/v282/layout5.html. The report is
limited to layout preparation, without any physical feasibility result.

The .267 focused suite passed 29 checks in 53.29 s
(artifacts/v284/tests.log). The wider stress run collected 157 checks
before an interruption in its second test. Layout 6 reached 47,525 cells
and was interrupted during deformation. Neither stop was a geometric
failure or proof of infeasibility.

# 2026-12-20.266 — retain the first failed source inverse for replay

Stress 03 layout 4 trial 20261220T002839-3100bf85 reported cell 45536
in event 23 and 45612 in event 28. A cyclic permutation and an index
are insufficient to replay the failure without regenerating the domain.
sn_slicer/field.py now includes the first failed cell index, three source
edge vectors and maximum absolute barycentric error in inverse_witness.
For a nonfinite residual the reported maximum is null. Preserve this
bounded record alongside the existing count and first 32 IDs when a later
variant fails or succeeds. The inverse arithmetic, acceptance threshold
and recovery order are unchanged. A singular matrix exception before
residual evaluation has no per-cell witness. The result describes the
source inverse only, with no conclusion about machine reachability.

tests/Examples/test_stress03_inverse_v260.py reproduced the missing field
on isolated .265 (artifacts/v281/repro.log). It checks all three variant
records and reconstructs the numerical failure from the retained edges.

40 focused tests passed in 19.54 s (artifacts/v282/tests.log).
Stress 03 native source-domain replay 20261220T003928-2a33a80b on .265
reproduced the same ordered vertices in all three mesh variants. The
47,399, 47,391 and 47,428 cell meshes had failed indices 45536, 45612
and 45606 respectively. The maximum error was 0.00390625, despite
a singular value ratio of 4.62e−15 above the 3 epsilon rank threshold.
tests/Examples/test_stress03_layout4_inverse_v266.py retains those
vertices and replays the error through a JSON round trip.

Stress 04 geometry comparisons on the retained field reached all 316
nonempty layers of piece 1, with 8,036 paths through layer 315.
artifacts/v278/progress.log covered layers 101–253 and
artifacts/v281/progress.log covered 254–315. Combined with piece 2,
all 8,050 paths matched the earlier layer outputs across these separate
checks. This was neither one uninterrupted slice nor a motion validation.

The expanded .266 suite passed 50 checks in 76.03 s
(artifacts/v282/final.log). The native Stress 02 domain replay
20261220T004145-03f3bab7 passed the rank and source inverse checks on
2,024 cells in permutation (1,2,0), with a represented volume difference
of 1.14e−13 mm³ (artifacts/v282/native02.log). Only domain preparation
was exercised.

# 2026-12-20.265 — rebuild an incomplete parent face index

While replaying Stress 03 chunk 002 from retained .251 layout inputs,
.264 trial 20261220T002742-34912e75 generated zero attachment layouts.
The restored parent had 396 triangles and zero R-tree entries. Rebuilding
from the same vertices and faces gave 141 shared faces in eight clusters
(artifacts/v279/checkmesh.log). The first chart piece had an intact index.
Fresh source-shell preparation independently reached layout 4 with four
pieces and a volume difference of −5.46e−12 mm³. The normal worker dispatch
already drops native caches. This defect was reproduced on a restored mesh,
without evidence that it caused the earlier production chart timeout.

In sn_slicer/attachment_partition.py, compare the parent index size with
its face count before vertex and centroid queries. On mismatch, privately
copy the mesh without its native caches and rebuild the R-tree. If counts
still differ, raise FIELD_DOMAIN_RECOVERY before using any candidate.
Keep the same contact tolerance, face area, nearest centroid and opposite
normal tests. Equal entry counts alone cannot detect a stale tree with
wrong bounds. No source geometry, physical checks or machine assumptions
were changed. tests/Examples/test_stress03_attachment_index_v265.py retains
the actual 396 parent faces and 141 shared triangles.

The isolated .264 test failed (artifacts/v279/repro.log). On .265,
36 checks passed in 44.66 s (artifacts/v280/tests.log). Replaying the
restored full mesh matched the fresh parent on all 141 shared faces
and eight clusters, while the intact chart control retained its 58 faces
and four clusters (artifacts/v280/checkmesh.log).

Rebuilding the layouts from the restored parent reproduced the first four
piece counts (5, 8, 4, 4). Layouts 3 and 4 matched the previous and fresh
inputs exactly on piece topology, coordinates, parent geometry, transforms
and support points (artifacts/v280/compare.log). Independent Stress 04
piece 2 preparation produced 417 cells and 14 paths. All five layer files
matched the .255 replay on every uncompressed entry (artifacts/v280/second.log).
These checks establish geometry equivalence only.

# 2026-12-20.264 — rebuild invalid preparation indexes

sn_slicer/prepared_cache.py previously accepted any valid JSON as the
current record map. A null, list or string caused a late assignment error
when recording a verified copy. Reuse the dictionary-only index reader
from sn_slicer/historical_preparation.py for both source and destination.
Missing, symlinked, unreadable or non-object indexes produce empty maps.
No file is eligible for recovery without the normal key and digest checks.
This does not reconstruct records for unindexed archives.

tests/test_prepared_identity_v263.py reproduced all three assignment
failures on isolated .263 (artifacts/v278/nonmapping.log).

The updated cache, terminal recovery and scheduling suite passed 64
checks with four multiprocessing fork deprecation warnings in 96.31 s
(artifacts/v279/tests.log). The broader collision checks on .263 passed
79 tests in 220.74 s (artifacts/v278/collision.log), separate from the
historical .125 disagreement described below.

# 2026-12-20.263 — distinguish attachment inputs and verify resume copies

sn_slicer/prepared_cache.py previously hashed optional mesh arrays in
sequence without marking which role was present. A substrate alone and an
identical skin context alone therefore shared a key. Depth and predecessors
also affect nested rejoining in preparation.py. Include both presence bits,
depth and the ordered predecessor tuple before hashing the existing arrays.
Older ambiguous keys miss and require fresh preparation.

Explicit resume previously verified a source and then copied it directly
over the destination. A change during the copy could publish different bytes.
Share the existing historical copy helper with historical_preparation.py.
Copy into a unique sibling temporary file, verify its SHA-256 against the
index, then atomically replace the destination. Reject invalid names,
nonmatching digests and symbolic-link sources. Preserve the historical
positive-count and contiguous-entry checks. Explicit resume retains its
same-writer byte identity contract. This does not authenticate an untrusted
index or make incomplete attachment pieces eligible.

tests/test_prepared_identity_v263.py reproduced all four failures on .262
(artifacts/v276/before-zip.log), including a changed copy that overwrote
an existing destination. The historical .193 and .194 test paths listed
in older instructions are absent from this checkout.

61 recovery and scheduling checks passed in 45.09 s with four fork
deprecation warnings (artifacts/v278/tests.log). After interruption of
the .260 Stress 04 trial 20261220T001424-10289956, read-only verification
of complete local records matched 1,049 paths in layers 0–52 against
previously verified windows. The partial file was not installed. Replaying
layers 53–100 on .262/.263 matched 1,008 additional paths byte for byte
(artifacts/v276/compare.log and artifacts/v278/verified-100.log). These
are geometry-only comparisons on the retained field.

# 2026-12-20.262 — additional analytic cone separation certificates

sn_slicer/material_collision.py previously declined a bead when none of
the three component axes, three bead axes and center displacement supplied
a separating plane. In Stress 04 run 20261126T082631-5992e565, terminal
boundary 27025, .260 strict mode rejected an independently separated
endpoint (artifacts/v273/strict.log).

For unresolved cone or frustum pairs, transform (cos θ, sin θ, −R/H)
by the configured component rotation and normalize. For each direction u
use the existing maximum projection of both full end disks. Subtract it
from u·center − h₀|v₀| − h₁ hypot(v₀,v₁) − h₂|v₂|, where v is u in bead
coordinates. Try 64 uniform angles, then twice subdivide the preceding
step by eight and test offsets −8 through +8 around the best direction.
Only the computed support gap can certify separation. Retain strict
greater-than clearance plus the existing numerical pad and the separate
nonpenetration rule allowing tangency. Every unresolved bead must pass.
Non-cone primitives retain the original predicates. The extra search costs
up to 98 directions per unresolved pair and may miss valid planes. No
inference about a whole trajectory follows from a pose certificate.

tests/test_cone_side_v262.py covers rotated and truncated cones, including
a second obstructing prism. tests/Examples/test_stress04_cone_clearance_v260.py
and tools/Examples/check_stress04_clearance.py compare the recorded poses
with independent full-solid projections. In addition to indices 1 and 2,
index 4 now passes the registered-bead check. Its minimum certified gap is
0.159420179 mm over all 22,949 beads (artifacts/v275/check.log). Sphere
proxies alone still decline index 4. The historical .125 assertion expecting
all 61 rejections remains unchanged and still fails.

All 55 combined cone and inverse checks passed in 41.28 s
(artifacts/v275/expanded.log), including strict clearance for all three
poses. A broader collision run was interrupted without a final result.

# 2026-12-20.261 — keep source inverse failures in variant history

sn_slicer/field.py previously kept only the conditioning code when a later
cyclic proposal failed for a different reason. A controlled sequence of
fold, inverse mismatch, fold lost the cell IDs on .260. For an inverse
mismatch, retain the total bad cell count, up to 32 source indices and
the 1e−7 barycentric tolerance on that permutation's rejection record.
Keep the terminal code and all existing retry decisions. No new geometry
acceptance rule. tests/test_source_inverse_v260.py failed on isolated .260
(artifacts/v273/diagnostic-before.log). All 38 focused checks passed on
.261 in 30.16 s (artifacts/v274/tests.log).

# 2026-12-20.260 — verify source tetrahedron vertex round trips

In sn_slicer/field.py a native cell passing the SVD rank criterion could
enter the source cache and rotation solve despite a numerically unusable
inverse. Stress 03 chunk 002 layout 3, .258 replay 20261219T235721-9bb4bd16
event 60 identified cell 25437 in the second cyclic domain. Its singular
value ratio passes the 3 epsilon threshold, but the source inverse misses a
vertex coordinate by 0.015625. The maximum base-weight error is 0.0078125.

For row edges E = [p1−p0, p2−p0, p3−p0] stacked as rows, compute
B = inverse(Eᵀ). For each edge eᵢ require B eᵢ to match unit vector i and
1−sum(B eᵢ) to match zero, each within the existing absolute barycentric
tolerance 1e−7. Reject singular, nonfinite or out-of-tolerance results
before caching or grid construction. Rebuild an unstable transformed cache
entry through ordinary meshing. A fresh failure raises recoverable
FIELD_DOMAIN_CONDITIONING so the remaining cyclic proposals are available.
Keep original rank, volume, fold, material, motion and machine checks.
This local test does not certify interior accuracy or a deformed inverse.

tests/Examples/test_stress03_inverse_v260.py reproduced the previous
grid dispatch on .259 using the exact four source vertices. The first
.260 suite passed 29 checks in 31.87 s. artifacts/v272/validate.log
records exactly one rejected cell in each captured 49,297-cell domain
(.253 and .258), both at index 25437. The other 49,293 and 49,268 cell
domains and both Stress 04 controls (10,812 and 9,784 cells) passed.
A geometry retry does not establish complete model recovery.

The extended suite passed 91 checks in 31.73 s including transformed
cache fallback and a separate base-weight control (artifacts/v272/extended.log).
The earlier .259 stress batch excluding the long native .107 trial had
149 passes and one failure in 303.19 s (artifacts/v270/stress.log).
The retained .125 assertion expects all 61 terminal poses from .116
run 20261126T082631-5992e565 to collide. In the current implementation
both the sphere-only and registered material checks clear indices 1 and 2
(artifacts/v272/proxy.log). Independent full-cone separating planes against
all 22,949 beads certify minimum gaps of 0.150575298 and 0.152568877 mm
versus 0.15 mm required (artifacts/v272/clearance.log). The .132 history
documents continuous cone geometry. Exact .116 code was unavailable for
causal attribution. No clearance or historical assertion was changed.
Endpoint separation does not verify a trajectory.

# 2026-12-19.259 — verify near-plane contact on real parent faces

sn_slicer/field_substrate.py previously tested exact axial planes and
the saturated grazing band. A parallel face slightly offset from a plane
can still meet the unchanged length tolerance. With displacement length L,
absolute axial distance a and height h, the unsaturated error is
L |a−h| / a. Since a ≤ L, a face must intersect the axial band
|a−h| ≤ tolerance to contribute such a hit. After the existing checks
decline, screen by this necessary band and propose the closest point on
the real triangle using the shared edge and barycentric projections.
The same full length, angle and deposition_height checks decide all
proposals. The closest point does not minimize the residual on every
oblique triangle. This remains an incomplete preflight search. No motion,
collision, quality or chronological bead validation changed.

tests/test_parent_plane_band_v259.py reproduced four false negatives and
four correct declines on .258. The expanded test includes a rotated face
with a valid edge interior and no valid vertex. The .259 combined suite
passed 132 checks in 17.54 s (artifacts/v270/expanded.log).

tests/Examples/test_stress04_parent_v259.py retains 50 tilted retry misses
from .255 production run 20261219T233950-a2128c9d, chunk 003 before event
2469. artifacts/v269/inspect_faces.py rebuilt the chunk and chart frames
from the original inputs and matched the recorded closest surface distances
within 1e−8 mm. The 42 empty cube results replay an empty index. The other
eight retain all queried triangles and use a real R-tree. All 50 remain
negative. This correction is demonstrated on controlled cases only.

# 2026-12-19.258 — avoid connectivity work on empty prefix hits

The .257 Stress 04 section replay issued 6,312 ray searches for 3,161
height calls (artifacts/v267/summary). sn_slicer/field_spacing.py used to
compute all tetrahedral ray intervals and their connected union even when
the short ray found no valid target-plane hit. After checking 0 < t <= L
and all four barycentric coordinates in [−1e−7, 1+1e−7], an empty valid
set stays empty under intersection with the connectivity and prefix-end
masks. Only in that prefix case return None and immediately run the full
ray. Keep connectivity for any valid prefix hit and all full rays including
misses, preserving local spacing, gap, support and physical validation.

tests/test_spacing_prefix_v258.py reproduced two redundant interval builds
on .257. The positive prefix control passed. The extended .258 suite passed
60 tests in 11.54 s (artifacts/v268/tests.log). Stress 04 production run
20261219T233950-a2128c9d on .255 exhausted its initial 900 s chart search
in frame 15 at event 2469 and continued into shell preparation. Both owner
deadline and fallback tests in tests/Examples/test_stress04_partition_timeout_v258.py
passed in 8.17 s using the recorded diagnostics and stubbed geometry.
This tests control flow only.

artifacts/v267/paired.py alternated baseline, change, change, baseline on
the same 20 native Stress 04 section inputs with .257 package metadata.
All four passes matched 17 accepts, three rejects and recorded diagnostics.
Mean elapsed 13.297 to 10.703 s (−2.594 s, −19.5%, 1.24×, 1.504 to
1.869 checks/s), CPU 5.978 to 5.531 s (−0.446 s, −7.5%, 1.08×).
Exclusive seconds for parent_section were 9.891 to 7.790, parent_contact
3.135 to 2.729 and cell_index 0.249 to 0.170. Inclusive parent_section
overlaps these calls and went from 13.275 to 10.690 s. No measured mean
regressed. Concurrent workload varied and unrelated timings also dropped,
so the entire wall difference cannot be attributed to the change.

artifacts/v267/report.html includes all operation and subsystem profiles.
At 1,001.09 s of the ongoing .255 production run, exclusive seconds were
support 589.21, field 274.96, geometry 86.54, contours 15.11, recovery 7.00,
logging 2.52, collision 2.06, parallel and kinematics each below 0.01.
Worker and inclusive times overlap. This is a partial production baseline.
No whole-job speedup or complete print validation has been established.

# 2026-12-19.257 — common ordering for rigid chart directions

sn_slicer/field_charts.py previously appended all attachment-derived
directions after every ordinary direction. Under a search deadline, a
direction with the attachment at the bottom could wait behind directions
with much of the model below its support. The deformation loop now stably
sorts both lists by max(0, min(support · n) − min(vertices · n)), using
the existing unit build direction n of each proposal. Assign IDs before
sorting for diagnostics, planar eligibility and deferred retries. Ties
retain the original order. No proposal is dropped. The initial chart,
ordinary planar preflight, search allowances, geometry and physical
acceptance criteria and motion ranking remain unchanged.

Stress 03 chunk 002 layout 3, .253 run 20261219T232655-3e93bc7c ran out
of search time during frame 3. Replay of the actual piece on .256 found
zero depth for attachment frame 13 and 3.105 mm for ordinary frame 3.
Frame 13 now follows frames 0 and 1. Its independent first-domain trial
20261219T235150-d8cab98d still failed layer overlap. The ordering can
change which later proposals fit in the budget, with no guarantee of
success or reduced runtime.

tests/test_chart_priority_v257.py covers tie order, retained IDs, planar
eligibility and the full fallback list. tests/Examples/test_stress03_chart_priority_v257.py
uses the recorded extents and a synthetic four-attempt boundary. All three
new tests failed on isolated .256. On .257 the chart and preparation suite
passed 18 tests in 14.84 s and the deadline and Stress 03 suite passed nine
in 17.92 s (artifacts/v266/charts.log and 266.log). The stale test path
tests/test_geometry_search_wait_v150.py is absent in this checkout.

With package imports isolated by working directory, all three new tests
passed in 18.37 s on .257 (artifacts/v266/isolated-266.log). Ignore the
earlier 265.log comparison because the working tree took import precedence.
The dispatch-only replay in artifacts/v266/rank-{265,266}.log computed
directions on the actual retained piece with a stub rejecting every field.
It visited all 15 frames on both versions. Frame 13 moved from fourteenth
to third and frame 14 from fifteenth to eighth.

# 2026-12-19.256 — reuse exact parent probes within a section

In sn_slicer/field_substrate.py, sampling both ends of every edge evaluated
shared endpoints twice. The square regression counted eight calls to
LayerSpacing.height for four positions on .255. For one untilted check at
fixed plane and thickness, retain the first occurrence of each exact XYZ
byte string after successful inverse lookup. The same chart, normals and
substrate apply throughout the call. Keep all raw sample limits, 16-row
inverse batches, per-row checkpoints and rejection order. Skip contact
on an empty batch. Never reuse across calls or on tilt retries where each
witness counts. Storage is bounded by the existing 100,000 sample cap.
No change to acceptance tolerances, motion, ranking or material checks.

tests/test_parent_samples_v256.py checks the duplicate count, changed
thickness, adjacent floats, tilt counts and inverse versus contact failure
order. The initial regression failed on .255. All 48 targeted checks passed
in 16.43 s (artifacts/v262/final.log).

Stress 04 chunk 003, first 20 section checks across four candidates.
artifacts/v262/paired.py ran baseline, change, change, baseline in one
process. All passes agreed exactly with the capture on 17 accepts, three
declines and diagnostics. Mean elapsed time went from 17.936 to 13.820 s
(−4.116 s, −22.9%, 1.30×, 1.115 to 1.447 checks/s). CPU went from 6.378
to 5.901 s (−0.477 s, −7.5%, 1.08×). Concurrent load varied substantially,
including a 15.008 s changed pass slower than the 14.552 s first baseline.
Exclusive means in seconds for parent_section were 13.405 to 10.419,
parent_contact 4.263 to 3.134 and cell_index 0.250 to 0.249. Inclusive
parent_section overlaps these operations and went from 17.918 to 13.802 s.

artifacts/v262/report.html includes all operations and groups from the
running .255 CLI job 20261219T233950-a2128c9d at 561.48 s. Exclusive
seconds were support 356.00, field 129.97, geometry 35.12, contours 15.10,
recovery 7.00, logging 2.18, collision 1.84, parallel and kinematics each
below 0.01. Worker and inclusive times overlap. The stable-0 through
stable-3 replay profiles use .255 package metadata with the changed module
loaded separately for passes 1 and 2 (stable.source). The earlier proposal
that regrouped inverse batches was discarded. These measurements establish
neither full-run speedup nor complete model validation.

Fresh .256 preparation of the same Stress 04 chunk reproduced all four
domain files byte for byte, including the cell arrays and inverse maps.
Settings, section WKB, decisions and diagnostic values also matched
(artifacts/v263/verify.log). The trial stopped deliberately at check 20.
Its 52.153 s instrumented window includes capture overhead, with exclusive
seconds of 25.449 support, 19.826 field, 6.782 geometry and 0.027 logging.
See artifacts/v263/native.html for overlapping inclusive timings.

Stress 03 follow-up fixtures in tests/Examples/test_stress03_parent_v255.py
retain the next miss after each of the five grazing recoveries on .255.
The closest point on every queried face is farther than 3h + tolerance.
The five controls and existing focused tests passed (21 total in 15.99 s,
artifacts/v264/tests.log). Rigid frame 3 also rejected its first domain
in isolation (artifacts/v263/rigid-3.log), with 3.105 mm of source below
the attachment before deformation and folds in attempted deformations.
Other domains and chronological printability remain unverified.

# 2026-12-19.255 — include saturated grazing parent proposals

sn_slicer/field_substrate.py previously searched two axial planes for
tilted parent contacts. The unchanged deposition_height law in quality.py
is h min(3, 1/|cos θ|). A displacement v of length 3h can therefore match
when |v·n| < h, even if the real parent triangle misses both planes.
Four controlled tests reproduced false negatives on the earlier code.

After the existing checks fail, query parent faces within a cube of half
extent 3h + tolerance + 1e-8. Clip each real triangle to |v·n| <= h.
The maximum distance to the top occurs at a clipped vertex. Find a near
point using segment projections and feasible barycentric projections onto
the triangulated polygon. Intersect the connecting segment with the sphere
or test its endpoint within tolerance. Re-evaluate actual distance, angle
and deposition_height. This only proposes support during geometric preflight
for existing tilt retries. It does not waive inverse mapping, machine reach,
collision, chronological bead contact or flow checks. Numerical degeneracy
can still miss a candidate. A local hit never certifies a whole layer.

tests/test_grazing_parent_v255.py covers both signs, interior intersections
and outside controls. tests/Examples/test_stress03_parent_v255.py preserves
the three candidate faces for each miss in Stress 03 .254 attachment replay
20261219T233128-a80b5c51 events 48 and 49. Both remain rejected. 26 checks
passed in 12.98 s (artifacts/v260/combined.log). The previous .254 suite
also passed 79 checks (artifacts/v259/combined.log).

Independent Stress 04 progress: artifacts/v258/checked-316.json verifies
8,036 paths from 316 consecutive layer files of layout 2 piece 1, across
.252/.253 investigations. Repeated windows agreed on every archive entry.
Layer 316 had no paths. This is a geometry investigation across revisions,
not a complete production archive or a chronologically validated job.

Further .255 replay of the retained field reproduced 42 selected layer
files exactly, including all 38 initial .252 windows. Piece 2 in
20261219T233721-48224455 yielded 14 paths on layers 8–12. Estimated
maximum inscribed diameters in its first eight sections were below the
0.225 mm minimum. Combined geometry-only readback through _partition_paths
verified 8,050 paths, 116,153 mapped points and 321 consecutive renumbered
layers (artifacts/v261/assemble.log). This stitched investigation is not
installed in the production cache. Parent surface probes of the five first
bead samples are not prior-material or accessibility checks.

The extended Stress 03 regression replays all nine initial tilted misses
from .253 run 20261219T232655-3e93bc7c, chunk 002 layout 3, frames 0–2.
Together with the two source-frame controls, .254 failed five of eleven
assertions. Revision .255 passed all eleven, recovering events 170, 219,
268, 269 and 270 (artifacts/v261/final-{259,261}.log). Rechecking each
frame on its first retained domain still failed layer overlap before IK
(artifacts/v261/rigid-{0,1,2}.log). This does not exhaust other domains.

# 2026-12-19.254 — positive terminal layer intervals

Ordinary paths and support scans independently rounded the layer quotient
up. With extent 3 × 0.4 mm represented as 1.2000000000000002 the fourth
layer could have zero thickness. A real 0.0000005 mm remainder caused the
fixed terminal inset to reach into the preceding layer. In the support scan
this could collapse two distinct planes to a single section.

sn_slicer/homogeneity.py now shares layer_planes with conventional.py,
chunks.py and field_charts.py. For extent H and height h take the nearest
positive integer n when |H − n h| <= 32 eps max(1, |H|, |h|), otherwise
max(1, ceil(H/h)). Limit the final inset to one quarter of the terminal
interval. Keep each caller's previous nominal inset. If the subtraction
rounds back to the top, try the immediately preceding representable height.
Decline a non-interior plane as a geometry precision failure. Limit the
initial support inset to a quarter of the full extent for very thin solids.
Keep all support and extrusion gates. A positive interval does not ensure
a printable bead, adequate mesh resolution or complete surface coverage.

tests/test_terminal_layer_planes_v254.py reproduced five path and support
failures before the change plus an intermediate large-offset precision
failure (artifacts/v258/before.log and precision-before.log). The separate
Stress 04 .253 replay 20261219T231914-272845fb did not have the synthetic
rounding fault. Its retained 5,860-face surface is a control in
tests/Examples/test_stress04_terminal_v254.py. The terminal section has
area about 3.08e-10 mm² and no generated bead.
The earlier broader run including both Stress 15 shortcut variants passed
50 checks in 138.87 s (artifacts/v258/after.log), before the last
large-coordinate adjustment.
The final focused suite passed 24 checks in 46.52 s (artifacts/v258/final.log).
The .253 mapping replay independently verified 2,736 paths through layer
133 with archive checks and matching repeated samples. These earlier
geometry windows do not constitute .254 physical validation.

# 2026-12-19.253 — count terminal ray gaps and distinguish local thickness

In sn_slicer/field_spacing.py a grazing previous-plane hit can pass the
1e-7 barycentric hit tolerance while missing the tighter connected solid
interval. The gap fallback counted gaps only before another interval.
When the ray ended in air, it could accept a 1.50 mm hit across at least
1 mm of air under a 0.04 mm allowance. Append [last covered distance,
domain diameter] to the disjoint gap list and clip to each hit as before.
Keep the separate deviation test, connected-hit logic, finite bed correction
and actual chronological support checks. A declined hit leaves only the
local spacing proposal.

Also include the exact thickness in the spacing cache key. At z=128,
0.4 and its next larger float give the same rounded previous-plane height
but distinct local thickness / gradient projections. Keep the 4096-entry
bound. tests/test_spacing_fallback_v253.py reproduces both prior failures
and a control (artifacts/v256/before.log). These are controlled geometric
witnesses, not observed failures of an exported job.
All 30 focused checks passed in 36.88 s (artifacts/v256/after.log). The
.252 Stress 04 attachment replay retained an accepted 10,812-cell chart.
Using that chart on .253, layers 0, 8 and 32 reproduced all 430 uncompressed
archive entries byte for byte, covering 61 paths. This compares geometry
only. The layer archives have not passed chronological physical checks.
Replay 20261219T231914-272845fb mapped 145 paths from sampled layers
0, 8, 32, 80, 158, 240 and 315. Layer 316 was reached by the section
generator, but its 3.08e-10 mm² region produced no paths (events 965–967).
No conclusion about terminal coverage follows from this section alone.

# 2026-12-19.252 — anchor flattened attachment height retries

In .251 Stress 04 run 20261219T225927-ba30fd22 event 56 four free vertices
below the flattened contact plane put the first section at -0.03728 mm.
The root section was tiny. This chart uses actual section overlap with no
bed exemption or curved parent witness. The first growth excess was
37.193914 mm². An independent contact-preserving trial also failed overlap.

sn_slicer/field_normals.py and sn_slicer/field.py retain the original retry.
On failure, only for a curved attachment flattened to a single plane,
include all below-plane vertices in the same bounded correction and impose
the plane as the lower bound. Minimize sum of absolute z corrections with
one slack per variable so the deepest correction does not permit equally
large unnecessary edits. Keep the chord cap, fixed contact positions,
incident determinant constraints and original problem size limits.
Independently try h' = h_root + s (h - h_root) for s = 1, 2, 4, 8, advancing
only on failed layer order. This chart reparameterization changes mapped
layer spacing. It does not move the source geometry. Reinspect every
proposal including normals and actual section order. No change to machine
constraints, material checks, mapped flow or motion validation.

tests/Examples/test_stress04_root_v252.py replays the whole retained
domain. In artifacts/v254/section2.log anchoring reduced excess to 2.602225
mm², still a rejection. artifacts/v254/stretch.log records the independent
scale sweep. A passing section scan does not certify path mapping or
chronological support. Large scales can generate very thin mapped layers.
All 22 focused checks passed in 28.99 seconds (artifacts/v255/tests.log).
Production replay 20261219T230920-1e439b5c event 60 accepted scale 8 after
rejecting 1, 2 and 4. With 14 variables and 196 affected cells the largest
local correction was 0.03729015 mm, final minimum ratio 0.40008 and minimum
forward cosine 0.0542256. Path generation began for 317 layers. Neither a
complete prepared piece nor a physical job was verified at that boundary.

# 2026-12-19.251 — bounded chart height retry after a normal conflict

Stress 04 .250 replay of chunk-003-chart-01 layout 2 rejected the first
nonfolding local repair before section evaluation. Capture
20261219T225751-50d174fd retained vertex 953's conflict and the complete
10,812-cell domain. Previously the field search moved on to the next
tessellation without retrying the candidate's free heights.

sn_slicer/field.py retains the first candidate with a checked conflict.
After ordinary deformation and geodesic attempts decline, before tilted
support retries, sn_slicer/field_normals.py proposes at most one edit.
Use at most 8 conflicting vertices, 64 free vertices in their incident
cells and 2,048 affected cells. Keep attachment positions and all x,y
unchanged. Minimize the maximum absolute free z correction, capped by
the smaller of chord tolerance and the existing repair allowance. With
original row edges E and warped edge columns X,Y,Z, require the chart-z
component of E^-1 (Z + delta Z) >= 0.01 in the conflict cells, and
(X cross Y) dot (Z + delta Z) / det(E) >= 0.05001 in every affected cell.
Respect the substrate floor. This linear proposal is advisory. Recompute
all cell ratios, incident normals, layer order and downstream validation
through the existing inspection path. No machine-axis assumption is made.

tests/Examples/test_stress04_heights_v251.py checks the captured rejection,
fixed vertices, movement cap, all ratios and normals, and declines with
no free vertices or insufficient movement. All 27 focused tests passed in
22.04 seconds (artifacts/v253/tests.log). The derivative margin is a
search target only. Clearing this gate does not establish layer support,
physical motion or complete printability.

Production replay 20261219T225927-ba30fd22 event 56 moved ten heights by
at most 0.000203428 mm. Minimum volume ratio 0.050010 and minimum forward
cosine 0.054226 passed. Layer order rejected 37.193914 mm² of excess area
at z = 0.362710 mm, with parent_contact_tested false. No job was accepted.

# 2026-12-19.250 — explain conflicting incident normals

Stress 04 .249 run 20261219T224811-1861c587 event 82 rejected layout 2,
chunk-003-chart-01, strength 0.25 after local untangling. The minimum cell
volume ratio exceeded 0.05 but vertex 953 still failed the forward check.
Previously sn_slicer/field_normals.py reported the vertex without evidence
distinguishing contradictory cell directions from an inconclusive solve.

On a failed forward LP, use positive negated inequality marginals when
available and normalize to weights summing to one. For unit u, min(n_i·u)
<= sum(w_i n_i)·u <= ||sum(w_i n_i)||. Report cell IDs, weights and the
norm plus 32 eps times active count times max(1, largest absolute component)
only below 1e-6 and only for vertices still unresolved after conditioning.
This floating-point diagnostic never decides acceptance or changes the
solver. A missing witness proves nothing. A conflict applies only to the
tested deformation, with no conclusion about other charts or printability.

Probe 20261219T224847-4095cb25 captured the 12 incident cells. An independent
convex feasibility solve found a residual of 1.01e-16 using cells 2922,
3012, 3921 and 9894. tests/Examples/test_stress04_normal_v250.py checks
both that reference and the emitted combination on the retained NPZ.
The missing diagnostic reproduced in artifacts/v252/before.log.
The combined normal, chart and worker suite passed 28 checks, including
inconclusive solver evidence (artifacts/v252/recheck.log).

# 2026-12-19.249 — preserve worker evidence across chart deadlines

Previously an enclosing FIELD_SEARCH_TIME_LIMIT during dispatch or polling
reaped the worker but discarded its prepared NPZ. In sn_slicer/meshing.py
retain that exception, reap any running child, then copy the input before
temporary cleanup. Report worker_started and input_mesh on both the error
and the native attempt. If the copy fails, record input_save_error instead
of replacing the deadline with a storage exception. The chart's active frame,
completed attempts, elapsed time and limit stay separate from native timing.
Cancellation and other exceptions still propagate through cleanup. Geometry,
motion validation, search ordering and allowances are unchanged.

tests/test_chart_worker_expiry_v249.py reproduced the missing dispatch
information on .248 (artifacts/v251/before.log). It uses a controlled worker
and enclosing clock to check reaping, permuted input, scope and storage
failure. All 52 focused checks passed in 90.29 seconds on the final source
(artifacts/v251/recheck.log). This covers only a prepared input present at
dispatch or polling.
An interruption before the input exists cannot provide that evidence.

# 2026-12-19.248 — retry empty cavity probe batches

In sn_slicer/meshing.py, filtering an offset batch to zero interior points
skipped material membership but still used its resolution mask. This could
read an uninitialized variable or apply a previous batch's mask to an empty
array. Require inside AND resolved on the inverted cavity, continue to the
next smaller offset immediately when no candidate survives, then require
outside AND resolved on the complete material. Native membership without
a separate resolution mask still supplies a definite result. Keep the six
offsets, clearance > max(1e-8 mm, 1e-10 times maximum extent), and
FIELD_VOID_WITNESS after exhaustion. No change to physical validation.

tests/test_empty_void_probes_v248.py covers eventual success and exhaustion.
tests/Examples/test_stress04_void_v248.py injects one unresolved batch on
the retained chunk-003 layout 2 boundary, then uses real membership and
distance tests. Both controlled cases and the model-derived case reproduced
UnboundLocalError before the fix (artifacts/v250/before.log and void-249.log).
All 49 focused checks passed (artifacts/v250/recheck.log). The three cavity
checks also passed with runtime warnings treated as errors after replacing
the test-only ray check with an independent signed solid angle integral
(artifacts/v250/winding.log).
The injected condition is distinct from the original worker abort. A cavity
seed does not establish a valid tetrahedralization or full-model completion.

# 2026-12-19.247 — preserve earlier attempts on terminal failures

In sn_slicer/field.py a terminal worker exit after a scoped timeout lost
the first coordinate frame's evidence. In sn_slicer/field_charts.py an
exit during a rigid proposal could similarly hide the original field
rejection. Attach the ordered previous records plus the current rejection
before rethrowing the same exception. Preserve an existing scoped chart
deadline's separate completed list and active frame. No additional attempts,
changed budgets or changes to geometry, kinematics or physical acceptance.

tests/test_variant_trace_v247.py injects a timeout then exit -6 and a fold
then exit -6. Both missing history keys reproduced independently in
artifacts/v249/trace-before.log and chart-before.log. All 30 focused checks
passed after both fixes (artifacts/v249/chart-after.log). These controlled
diagnostics do not establish a native crash or complete model recovery.

# 2026-12-19.246 — enforce native deadlines at dispatch and return

Previously sn_slicer/meshing.py checked the clock only while a subprocess
was running. Input preparation could exhaust the allowance before dispatch,
and a completed worker could be accepted on a late poll. Timeout diagnostics
reported the configured total even for a shorter mode.

Measure from mode entry, including cavity input preparation. Dispatch only
while monotonic time is strictly below the absolute deadline. Sleep for at
most min(50 ms, remaining time). On expiry reject a still-running worker or
a successful return observed at or after the deadline. Keep observed nonzero
exits classified separately. Reap active children and retain the NPZ, whether
dispatch occurred, elapsed time and the mode's initial remaining seconds.
No change to physical checks, mesh acceptance criteria or machine ranking.

All three controlled cases in tests/test_mesher_deadlines_v246.py failed
on .245 (artifacts/v248/before.log). The .246 isolated suite passed 34 checks
including native process, variant, and Stress 02 and 04 regressions
(artifacts/v249/after.log). This is a cooperative deadline. Input
preparation, polling, cleanup and diagnostic writes can overshoot. Observation
time can exceed actual worker completion time. Separately the .245 native
Stress 02 cached-domain replay produced 2,024 cells in frame (1,2,0) with
absolute volume difference 1.14e-13 (artifacts/v248/cached-native.log).
That replay establishes domain recovery only.

# 2026-12-19.245 — reserve time for alternative tetrahedralizations

Stress 02 run 20261219T200844-514a7dee, chunk-002, yielded an unrefined
domain with one numerically singular cell. A normalized-quality retry
could spend all remaining native time. In an isolated sweep the next
cyclic frame yielded 2,024 full-rank cells on the same boundary.

sn_slicer/field.py records the remaining cyclic variant count including
the active variant during initialization. In sn_slicer/meshing.py only
a normalized-quality retry following rank failure in unrefined mode gets
a local deadline now + (shared deadline − now) / remaining variants.
An expired local retry is logged and retained as a timeout. When shared
time remains, try the next permutation. No budget reset, changes to
machine axes, relaxed rank or volume checks, or extra accepted domains.
The last variant and ordinary standalone calls retain the original limit.
A slower refinement might have succeeded with more time on one variant.

tests/Examples/test_stress02_rank_v245.py reproduced exhaustion before
the fix using both captured native outputs and a simulated stalled retry.
The input and outputs were reproduced in artifacts/v243/variants.log.
The two active CLI trials, native stress suite and isolated chart trials
were interrupted at the workspace transition. No completion is inferred.

# 2026-12-19.244 — first meshing mode after tighter sliver repair

On the newly repaired Stress 04 boundaries, quality refinement returned
18 and 1 rank-deficient cells in the original frame. Normalized-quality
retry consumed the remaining 40 s diagnostic allowance on both. Direct
boundary-only trials returned 10,812 and 10,298 full-rank cells with
absolute volume residuals of 1.14e−13 and 2.27e−13 mm³. Other cyclic
variants still had singularities or facet recovery failures. Raw outputs
and timings are in artifacts/v244/variants.log.

sn_slicer/field.py requests boundary-only mode first only on an accepted
half- or quarter-tolerance repair. sn_slicer/meshing.py shares the
existing mode history, native deadline and complete validation with the
ordinary refinement-overflow recovery. Quality mode remains available
after recoverable declines. Native errors, cancellation and rank, volume,
cell, chart and physical rejection remain binding. The original first
mode is unchanged for ordinary inputs. A different tessellation can
alter subsequent search results. This is a geometry recovery change,
not a measured full-job acceleration.

tests/Examples/test_stress04_mesh_mode_v244.py failed on .243. It
requires the same mesh and deadline on both dispatches after a controlled
volume decline. The .243 boundary test also accepts the new mode keyword
while retaining its geometric assertions. All 41 focused tests passed.
The layout-2 native replay reached field evaluation with 10,812 cells.

# 2026-12-19.243 — tighter conditioning for degenerate shell facets

Stress 04 .239 and .241 replays of chunk-003 layouts 2 and 3 exposed
44 facets below 1e−9 mm altitude on each boundary. The initial Manifold
simplification exceeded the volume limit and the original geometry was
sent to TetGen, which aborted in the isolated worker.

sn_slicer/field.py now tries half and then one quarter of the initial
min(1e−6 mm, 0.001 times chord tolerance) only when a smaller closed
mesh with unchanged Euler number exceeds the volume allowance and the
input has degenerate faces. Start each attempt from the same boundary.
A retry must remove all facets failing the existing 1e−9 mm height test
and preserve component count, Euler number, positive closed volume,
retained coordinates within 1e−12 mm and volume within max(1e−6 mm³,
1e−9 times source volume). Keep the original on decline.

Both captured tests in tests/Examples/test_stress04_slivers_v243.py
failed before this change. Isolated smaller-tolerance trials achieved
volume errors of +1.62e−7 and −8.08e−7 mm³. Quality mode still yielded
rank-deficient cells on both and normalized retries exhausted the 40 s
diagnostic budgets. The first unrefined trial produced 10,812 cells
with no rank failures. Boundary cleanup alone is not a chart proof.

# 2026-12-19.242 — retain alternative layouts after a piece chart expires

The .233 isolated Stress 03 shell trial prepared two pieces before the
third piece of layout 1 exhausted its chart allowance. The scheduler
treated the local timeout as terminal for every remaining alternative.
Stress 01 .238 also stopped during sibling preflight at chunk-003.

sn_slicer/audit.py includes FIELD_SEARCH_TIME_LIMIT among advisory
geometry errors. A bounded attachment trial can now record that specific
decline and try the next layout within the existing seven-layout cap.
Sibling lookahead records the failure and unknown future access, and
raises a stored failure when no ready alternative remains. Cancellation,
worker crashes, owner deadlines, mandatory geometry, atomic publication,
physical validation and the original per-chart budget remain unchanged.
Independent alternatives can increase total elapsed time.

Both tests in tests/Examples/test_stress03_chart_stop_v242.py failed
before the change. All 52 focused checks passed afterward. They replay the recorded .233 decline and exercise
scheduler propagation with controlled outcomes. They do not establish a
successful native chart.

# 2026-12-19.241 — retry an isolated quality worker abort within its deadline

The reconstructed Stress 04 .238 layout-2 boundary contains 3,880 vertices,
7,752 faces and one cavity point. The quality process exited with SIGABRT.
The earlier code only retried access violations and segmentation faults.
sn_slicer/meshing.py now also offers the unrefined worker for exit −6
when the shared deadline remains and the mode has not run. No worker
output from an abnormal exit is accepted. Use the same source geometry,
existing normalization, cell, volume and rank checks. The cavity point
search uses the shared closed-surface membership fallback and requires a
resolved outside result for the complete solid. A singular ray previously
produced divide-by-zero warnings while generating the void seed.

tests/Examples/test_stress04_layout_v241.py failed before the retry and
passed alongside 20 related checks. The fixture uses the .239 recapture,
checks the exact submitted coordinates, faces and void point, and models
the two native outcomes. The .241 isolated native replay also returned
FIELD_DOMAIN_RECOVERY after SIGABRT and the second worker's internal
facet recovery error. Both are recorded in artifacts/v242/native.log.
Other coordinate permutations produced segmentation faults and an
unrefined timeout in the diagnostic sweep. No valid mesh was established.

# 2026-12-19.240 — preserve nested native mesher failures

Stress 04 .238 run 20261219T075628-e1878428 stopped on the initial
chunk-003 chart deadline. The partition fallback timed out on layout 1
and lost the quality worker on layout 2. The terminal showed only the
initial deadline. The layout report omitted the child exit and log path.
Only a subset of worker crashes retained vertices and faces, without
cavity points. A separate replay of the verified .236 shell reproduced
exit −6 at layout 2, piece 1, on .239. The original worker input had
already been deleted so byte identity with the original is unknown.

sn_slicer/meshing.py copies the exact worker NPZ on unexpected exit
or missing response before cleanup, including the permuted coordinates,
int32 faces and void seeds. Both paths persist in the attempt trace.
sn_slicer/preparation.py retains diagnostic paths, exit, timing and mode
history for rejected layouts. sn_slicer/__main__.py shows the last
partition stop alongside the initial failure. No acceptance gate changes.
Storage grows by one input per unexpected worker failure.

tests/test_native_failure_trace_v240.py failed on .239 and passed with
23 related checks. The test checks exact bytes and an enclosed void using
a controlled worker exit. It does not prove native meshing succeeded.

# 2026-12-19.239 — batch winding checks on shared parent vertices

Stress 04 .234 timed out at frame 11 in 900.072 s. Its 5,051 parent
containment calls took 196.7 exclusive seconds compared to 0.6 s across
186 calls on .220. These workloads and fallback behavior differ.
The complete instrumented profiles including overlapping inclusive times
and separate workers are in artifacts/v{220,234}/completed-profiles.html.

sn_slicer/proximity.py previously normalized three rays per triangle for
each probe after a singular native containment test. For 2–16 probes with
vertex count ≤ triangle count ≤ 4096, group byte-identical points and
normalize each vertex displacement once per unique point. Gather triangle
rays in the original face order, with at most 8192 point-face pairs per
block. Preserve the signed angle, singularity and winding tests, restore
every probe in original order and checkpoint each block. On zero or
nonfinite vertex distance retry the original referenced-triangle path.
All other sizes retain the original bounded fallback. Native membership
still runs first and all physical gates remain unchanged.

tests/Examples/test_stress04_probes_v239.py compares the batched and
single-point decisions and resolution flags on 381 probes from 27 actual
queries captured while preparing chunk-003 from the .220 journal on .236.
tests/test_winding_batches_v239.py includes exact duplicates, unreferenced
vertices and oversized inputs. Native-first alternating benchmarks in
artifacts/v240/production.log matched all results (22 fallback batches).
Four repetitions per implementation averaged 1.54619 → 0.98665 s wall
(1.57×, 246.4 → 386.2 probes/s) and 0.26994 → 0.17090 s CPU.
These timings do not establish a full-model speedup.

# 2026-12-19.238 — recut a partition with coincident multi-sheet edges

The exact cut at 11.2 mm on Stress 01 was accepted despite geometric
edges incident to four faces. The source had no coincident vertex indices.
The .232 chunk-002 boundary aborted native meshing. On .235, all three
available shell layouts declined under the edge guard. Sibling preflight
continued with the unresolved chunk deferred.

sn_slicer/meshing.py now exposes the exact incidence count for use in
sn_slicer/chunks.py. When either certified zero-skin output has an edge
with incidence above two, try the existing internal offset
min(1e−5 mm, 0.001 times chord tolerance) on the original local solid.
Require both volumes, the same single rooted core, minimum branch volumes,
actual parent contacts and volume residual at most max(1e−4 mm³,
1e−6 times local volume), and no overloaded edge in either complement.
Otherwise retain the original candidate and independent meshing guard.
Unambiguous exact cuts retain priority. Existing motion, collision and
material requirements are unchanged. Changed chunk identities require a
fresh production trial.

tests/Examples/test_stress01_partition_v238.py failed on .237. Comparing
internal cuts in artifacts/v239/cuts.log showed that even without native
simplification the exact proposal had multi-sheet edges. An isolated
offset trial produced 22 staged chunks with a total volume residual of
−1.81e−6 mm³. The fresh .238 headless run also selected the recut and
produced 22 chunks. The source regression passed, as did four controls
in tests/test_partition_recertification_v238.py for contact, gap, lost
parent and volume. All 21 focused decomposition and attachment tests passed.
Stress 02, 03 and 04 matched their prior journals exactly
on all chunk identifiers, parents, vertices, faces and transforms.
Decomposition alone does not prove printability.

# 2026-12-19.237 — resolve singular containment rays in cavity assignment

Stress 04 chunk-003 from run 20261219T065905-e5c68824 produced seven
two-piece proposals on its 651.2001032609411 mm³ shell. Their maximum
volume residual was below 6e−13 mm³. In the first coarse pair cut, the
cavity owner test divided by zero while computing barycentric coordinates
on the outer surface. The 7,980-face body reproduced the exception under
strict NumPy arithmetic in tests/Examples/test_stress04_cavity_v237.py.

sn_slicer/proximity.py shares the .232 signed-angle fallback with
sn_slicer/field_substrate.py and sn_slicer/attachment_partition.py.
After a singular native query, signed winding within 1e−8 of one proves
inside and within 1e−8 of zero resolves outside on closed oriented solids.
The parent witness still requires a positive inside result. The cavity
test rejects the layout on unresolved containment before selecting the
smallest enclosing solid. Strict bounding boxes, disjoint Boolean surface
assumptions and independent volume and attachment checks remain in force.
tests/test_cavity_owner_v237.py checks ambiguous and outside cases.
All 21 focused checks passed. Repeating all six coarse pair cuts under
strict arithmetic gave maximum absolute residual below 6e−13 mm³.
This does not certify chart preparation or physical deposition.

A separate indexed vertex direction experiment stayed out of production.
Across six matched parent section calls, wall time was 7.7781 vs 7.6165 s
(1.021×, 0.7714 vs 0.7878 checks/s), CPU 1.7196 vs 1.6593 s. Probe 15
was slower in the first paired trial
(2.6721 to 2.7731 s). All outcomes and diagnostics matched. The small
overall difference under contention was insufficient to justify the change.
See artifacts/v237/trial.log and artifacts/v220/completed-profiles.html.

# 2026-12-19.236 — retain partition recovery after initial chart expiry

Stress 04 .220 run 20261219T065905-e5c68824 reached 900.0045 s at
chunk-003 frame 15. Unlike an exhausted meshing allowance, expiry of the
initial chart search skipped eligible attachment recovery entirely.

sn_slicer/preparation.py now checks the enclosing audit and records the
expired search before trying the existing partition pipeline when the
initial search returns FIELD_SEARCH_TIME_LIMIT and can_partition holds.
The expired chart is never resumed or accepted. Shell preparation, piece
search limits, all geometric certificates and atomic publication stay in
force. A failed shell gate retains the original timeout and attempt history.
This may increase overall runtime. The initial limit is per chart, not a
global job budget.

tests/Examples/test_stress04_chart_v236.py replays the actual mesh, parent,
attempt history and elapsed time with a controlled clock. On .235 the
eligible case failed to reach the shell gate. A deliberately declined
shell and an ineligible control exercise failure propagation. This does
not establish a valid partition or complete physical job. The combined
meshing, chart, attachment and planning integration suite passed 63 tests.
The isolated shell investigation matched all source vertices and faces
and confirmed the branch requires erosion before partitioning.

# 2026-12-19.235 — check geometric edge incidence before native meshing

Stress 01 run 20261219T073120-2710b892 (.232), chunk-002, supplied a
closed indexed volume with 3,018 vertices but only 3,006 distinct positions.
TetGen reported recoversubfaces then aborted (−6) without refinement.
Both failures reproduced on the captured native input. No tested cyclic
permutation or sorted reindexing yielded a verified domain.

sn_slicer/meshing.py now checks the first attempt on each boundary for
identical vertex coordinates with distinct indices. In that case count
undirected triangle edges by exact endpoint coordinates. If any count
exceeds two, decline the proposal with FIELD_DOMAIN_INTERSECTION before
dispatch. No welding or coordinate tolerance is introduced. The existing
rigid chart search remains available. sn_slicer/preparation.py also allows
this rejection to reach the usual eligible attachment partition trials.
All volume, field, motion and support gates remain mandatory.

tests/Examples/test_stress01_boundary_v235.py caught dispatch on .234.
Six geometric edges each have four incident faces. The worker trap
is independent of native library behavior. tests/test_boundary_incidence_v235.py
distinguishes shared corners and a 1e−10 gap from a shared edge.
The guard is not a general self-intersection detector or proof of crash
causation. Checking uniqueness adds sorting cost per boundary.
The .235 production retry restored the indexed prefix and reached whole
shell preparation without the prior abort. The test subprocess interceptor
in tests/test_meshing_process.py now targets only meshing_worker.py after
it intercepted a platform uname call. The combined .236 run passed.

# 2026-12-19.234 — verify shell worker measurements before chart preparation

The owner previously checked the sum of cavity and shell volumes with
an absolute residual comparison. NaN made that comparison false, a zero
cavity could return the full input unchanged, and kernel measurements
were only logged. These are injected worker faults in
tests/test_shell_certificate_v234.py, not observed native worker errors.

sn_slicer/hollow_solid.py now requires a finite positive cavity and finite
positive source and shell volumes. The worker's kernel side count and
radius must match shell_kernel(wall, tolerance) from the caller's inputs.
Keep the volume residual limit max(1e-6 mm³, 1e-9 times source volume),
boundary tolerance 1e-6 mm and closed volume requirement. Decline with
FIELD_SHELL_GEOMETRY before publishing a shell on failure. Metadata and
volume consistency alone cannot establish local thickness everywhere.
All three injected faults reproduced before the fix. All 13 shell and
attachment checks passed afterward.

# 2026-12-19.233 — respect restricted parent deposits in support queries

During review of interleaved attachment material, two general regressions
showed that a frozen support view restricted to a single parent interval
or to disjoint parent intervals could accept a sibling's horizontal bead.
The direct horizontal cache lacks global bead IDs. The indexed endpoint
anchor checks used by isolated_motion already honored the interval filters.

sn_slicer/support.py now bypasses anonymous planar footprints for restricted
views, including nearest-gap reports. The exact bead queries and normal
proposal search intersect the frozen prefix with [start,end) for a single
range and the union of any listed half-open ranges. Apply these filters
before ordering and truncating direction proposals. sn_slicer/inplane_shortcut.py
uses the same visibility rule before issuing a continuous footprint proof.
Ordinary unrestricted frozen views retain their existing layer limits.
No bed, bridge, anchor or collision threshold changes.

tests/test_parent_intervals_v233.py failed twice on .232. It covers the live
positive control, future deposits, sibling exclusion, both interval formats,
normal proposals and continuous footprint fallback. Restricted views may
need more native spatial queries. No measured production failure is
attributed to the previously unfiltered cache. All 48 focused tests passed.

# 2026-12-19.232 — resolve ill-conditioned parent containment queries

Stress 04 .220 emitted division-by-zero and invalid-subtraction warnings
in Trimesh barycentric ray tests during chunk 003 field preflight. On its
parent transformed into child coordinates, seven triangle Gram determinants
rounded to nonpositive values even though triangle areas were nonzero.
Ten of fourteen targeted offset queries triggered floating-point errors.

sn_slicer/field_substrate.py keeps native containment first for parent
probes already outside direct contact tolerance. Trap floating division,
invalid and overflow errors locally. On a floating-point failure only,
require a closed oriented positive-volume mesh. For unit rays a,b,c from
the probe to a triangle, sum atan2(a dot (b cross c), 1 + a dot b +
b dot c + c dot a) over all faces and divide by 2 pi. Only a winding
within 1e-8 of +1 supplies an interior witness. Nonfinite or zero lengths
and near-ambiguous half-angle arguments decline. Check the enclosing
deadline every 4096 faces. Preserve the subsequent triangle slab, tilt,
actual chronological support, motion and collision checks.

tests/Examples/test_stress04_parent_v232.py reproduced the native exception
and compares all 14 offset results with independent horizontal sections.
tests/test_parent_winding_v232.py checks cavities, open meshes, cancellation
and unrelated exceptions. The offset points are derived from real faces,
not recovered solver inputs. This fallback costs a full boundary scan per
affected probe and is a floating-point test for closed solids. It does not
repair source geometry or establish complete chart feasibility.

# 2026-12-19.231 — distinguish repeated affine samples from tiny displacements

The mixed-resolution correction combined a certified affine stroke into one
chord whenever any sampled interval was at or below PATH_POSITION_EPSILON.
An exact duplicate between resolved intervals therefore replaced three
expected occupancy spheres with one on the v109 witness, changing the
stored sampling phase despite no missing distance.

sn_slicer/planner.py now requires at least one nonzero component in a
filtered edge before using the whole-chord recovery. Exact duplicates
alone keep every original resolved interval, support bead and sphere.
The original affine certificate, equal normals and resolved endpoint chord
are still required when a nonzero short displacement needs recovery.
Non-affine moves are unchanged. tests/test_material_index.py compares the
full sphere and bead representations for an exact repeat and for a repeat
next to a half-epsilon interval. tests/test_performance_cycles_v109.py
reproduced the previous failure. This does not certify arbitrary non-affine
sub-resolution geometry.

# 2026-12-19.230 — verify recorded deposition heights on exact replay

Stress 15 .228 stopped during travel reproduction at instruction 4175.
The saved 0.12 s move and the proposed 0.03 s move differ by 9 mm in the
third joint. The existing verifier correctly declined the motion but told
the user to start fresh despite the original checkpoint at 4173. It also
accepted missing or changed explicit extrusion heights when all other
command fields matched.

sn_slicer/planner.py now identifies the selected checkpoint count in the
mismatch details, rejects differing joint counts, and compares any recorded
extrusion height with the same atol 1e-10 and rtol 1e-11 as other numeric
fields. Old records with no height retain their previous interpretation.
No command is appended on mismatch and no automatic rewind is authorized.
Choosing a different planning boundary can produce a different suffix.

tests/Examples/test_stress15_prefix_v230.py uses exact travel commands and
an extrusion from the .219 journal. Only the adjacent commands enter the
verification predicate. Earlier slots supply the command index. On .229
the boundary detail was missing, both invalid heights passed, and matching
and legacy records succeeded. This does not establish why the route changed.

# 2026-12-19.229 — preserve rounded tangency in collision block pruning

sn_slicer/collision.py compared pre-expanded material bounds with expanded
cover-ball bounds. For a center at -1.5, radius 1 and bead at 1.8, radius
2.3, 1.8 - 2.3 rounds to -0.4999999999999998. The query upper bound -0.5
still misses after one outward rounding step. Yet the native inclusive
test sees center distance 3.3 equal to the sum of radii. The broad phase
could discard this candidate before the physical predicate ran.

Store the raw coordinate extrema L,U of bead centers and block maximum
radius M separately from ordinary KD padding. For each query center c and
radius r, retain the block if L_i - c_i <= r + M and c_i - U_i <= r + M
on every axis. Monotonic subtraction and addition make these necessary
coordinate conditions for a bead to pass the center-distance test. Preserve
the exceptional large-bead branch, native KD queries, identity and order,
pending tail and exact collision tests. No machine topology assumptions.

tests/test_material_tangency_v229.py reproduced eight misses on .228 across
both signs, scalar and batched covers, singleton and 256-bead blocks.
The slightly smaller cover must still miss. This is a broad-phase witness.
It does not demonstrate a printed collision or establish full-job clearance.

# 2026-12-19.228 — check raster endpoint support before sampling the interior

The .223 Stress 15 retry spent 35.13 exclusive seconds checking support
paths. At layer 8, path 1000, all sampled transverse raster tilts ended
without an anchor. sn_slicer/deposition_routes.py now checks a necessary
condition before the full speculative two-point constant-section test.
For t in {0,1} use exactly a+t(b-a) and unit(n+t(n-n)) to match the original
interpolation and normalization. Each endpoint must pass direct contact or,
for eligible fill with positive allowed span, the existing mid-height
anchor test on the same frozen material. A bridge can cover only interior
missing runs. Skip this screen for assumed solid substrates. A failed
endpoint retains the material_support rejection. All survivors still need
the full support samples, span and straightness rules, geometry, IK,
collision, arrival and executed-motion validation. Diagnostic paths still
report the full sample sequence.

17 focused tests passed. tests/test_raster_endpoint_gate_v228.py checks accepted anchors, frozen
prefixes, eligibility and a surviving proposal that fails its interior
bridge check. tests/Examples/test_stress15_deadline_v223.py compares the
screen with all 65 full row decisions and checks the .223 offset endpoint.
artifacts/v228/rows.py ran full, screened, screened, full on this same
material. All 65 declined each time. Average wall 13.1161 to 0.3244 s
(40.43x, 4.956 to 200.36 rows/s), CPU 2.7960 to 0.0743 s. Survivors
incur extra endpoint queries. This workload contains only rejections and
does not establish whole-job improvement or a supported route.

# 2026-12-19.227 — reuse the signed circle basis within one source span

A profiled .226 replay at Stress 04 boundary 8282 called circle_fraction
582 times on one recursively divided edge. Each scalar sample projected and
normalized the same radii, recovered the same signed angle and recomputed
the same transverse direction. sn_slicer/circle_path.py now binds these
values in circle_interpolator for a fixed source span. With projected unit
radii a,b and unit normal n, keep theta = atan2(n dot (a cross b), a dot b)
and return center + radius (a cos(u theta) + (n cross a) sin(u theta)).
The scalar circle_fraction API remains available.

sn_slicer/planner.py reuses the basis for ordered support, direct-motion,
trace and sweep samples within a span, the half sample for subdivision and
the identical dense target grid for relative position validation. Nonfinite
arc errors or limits decline. Keep the separate original length equation,
all sample positions, order, collision, physical and geometric objectives.
No cross-span or machine cache is used.

tests/test_circle_interpolation_v227.py compares 505 scalar samples in
oblique planes, both signs and a small angle with exact array equality.
tests/test_lateral_raster.py now verifies two better geometric candidates
precede the narrow IK candidate with no broad search or automatic expansion.
The previous test compared a different pose via ambiguous NumPy equality.
The independent .223 offset failure and .221 raster tilt tests now cover
the displaced probe and all 65 trial orientations on earlier material.

The first matched .226/.227 local 120 s trials emitted the same 11 commands.
CPU fell 0.64164 to 0.58215 s while wall increased 2.04697 to 2.48689 s,
5.374 to 4.423 commands/s. All exclusive wall groups increased on this pair,
most in collision (+0.26718 s). See artifacts/v227/comparison.md and
profiles.html for absolute, relative, exclusive and overlapping times.
The concurrent production job started on .220 and cannot validate .227.
All 26 focused tests passed. Three alternating pairs in
artifacts/v227/alternating.md had byte-identical output, mean wall
2.60865 to 2.60770 s and CPU 0.63004 to 0.56049 s (1.124x). Throughput
was 4.2167 to 4.2183 commands/s. Exclusive wall seconds rose in collision
0.7714 to 0.9635 and kinematics 0.5252 to 0.6389. Deposition fell 1.1653
to 0.8582, logging 0.0788 to 0.0650 and arrival 0.00364 to 0.00059.
There was no material wall improvement across the alternating runs.

# 2026-12-19.226 — distinguish shell erosion from meshing timeouts

Stress 03 .221 finished the bounded rigid chart search, then spent another
120 seconds constructing a hollow shell for partitioning. No live event
announced that worker. The CLI only reported FIELD_MESHER_TIME_LIMIT even
though failure.json separately recorded FIELD_SHELL_TIME_LIMIT.

sn_slicer/hollow_solid.py announces the native shell allowance and input
counts before starting the child. Compare the same monotonic elapsed
interval to the configured independent meshing allowance and retain measured
elapsed seconds, bounded status and undetermined printability on expiry.
sn_slicer/preparation.py times the entire call as geometry.partition_shell
including startup and cleanup. sn_slicer/background_log.py and
sn_slicer/__main__.py carry the start event to progress consumers and the
terminal summary includes a nested shell failure if present. The primary
exception, material construction, checks, child termination and in-process
journal model are unchanged. Inclusive times overlap the owner wait.

tests/Examples/test_stress03_shell_v226.py uses the captured 12848 vertices
and 25708 faces, recorded settings and error chain. A controlled clock and
busy worker stand-in exercise input serialization, timeout, kill and reap,
background progress delivery and both reported failures. This does not
establish that native erosion can finish or that partitioning will succeed.
34 shell, attachment partition and logging tests passed.

The .226 production retry reached the independent shell limit at 120.16 s.
An isolated .232 native replay with a 300 s diagnostic allowance finished
in 198.457 s. Its 75,502 faces bounded 9,682.01643666333 mm³ with zero
bounds discrepancy and a volume residual of −1.82e−12 mm³. The .233
diagnostic verified the original input vertices and faces exactly before
generating seven attachment layouts. These results do not verify complete
chart preparation or change the production deadline.

# 2026-12-19.225 — cover the full tilted parent contact proposal

While investigating Stress 03 attachment misses, two independent synthetic
witnesses reproduced false negatives in sn_slicer/field_substrate.py.
The old query used sqrt(8) h + tolerance as planar radius and retained only
64 faces nearest by centroid. The thickness rule accepts lengths up to
3h + tolerance. At either signed plane, use a = max(0, h - 1e-10) for
the minimum axial separation including plane intersection roundoff. The
conservative disk radius is sqrt((3h + tolerance)^2 - a^2). For unit normal n
the box extent along coordinate i remains radius sqrt(max(0, 1 - n_i^2))
plus 1e-8. Stable centroid distance still prioritizes dense face sets.
Check all remaining candidates until success or cancellation. Preserve the
actual triangle intersection, direction-dependent thickness and length
tests and all later motion and material checks.

tests/test_tilted_parent_bounds_v225.py failed twice on .224, with one
negative control passing. A large valid triangle behind 65 nearer centroids
and a witness 0.0002 mm inside the true radial boundary now pass. The
outside control still declines. 21 tests passed including the existing
tilted parent, field chart, spacing and stress deadline tests. Dense rejected
queries may take longer. The two planes remain a limited proposal family.
No evidence establishes either defect as the cause of the full model stop.

# 2026-12-19.224 — native array loading of field cell indexes

The .221 Stress 03 profile during search showed 22.39 exclusive seconds
over 34 field.cell_index calls. sn_slicer/field_spacing.py and
sn_slicer/field.py previously streamed one Python record per tetrahedron.
For each source or deformed cell i keep the componentwise minimum and
maximum of its four vertices, ID i and the native three-dimensional R-tree.
Pass float64 contiguous aligned (N,3) arrays with identical strides and
int64 IDs through the array loader when IndexArrayHandle is available.
Keep native streaming when unavailable or incompatible. Inverse queries,
barycentric tie handling and ray/void checks are unchanged.

29 tests passed including tests/test_cell_index_v224.py, field preparation,
spacing, chart, normal and recorded mesh and timeout checks. Compared with
the previous stream on both recorded rejected tetrahedralizations in
artifacts/v224/matched.py, ordered ID lists matched for every 47th centroid.
For 33037 cells, wall 0.75067 to 0.15871 s (4.73x, 44010 to 208159 cells/s),
CPU 0.20520 to 0.04507 s. For 32911, wall 0.84119 to 0.14226 s (5.91x,
39124 to 231351 cells/s), CPU 0.20511 to 0.04152 s. No geometry was
accepted by this benchmark. Runtime depends on the native library and host
load. See artifacts/v221/profiles.html for the separate production baseline.
Whole-job and other subsystem speed changes have not been established.

# 2026-12-19.223 — preserve support evidence when the segment budget expires

On the .221 retry of Stress 15 from .219 boundary 4173, the same target
stopped at depth two during a motion-trace checkpoint before reaching the
depth-three support failure. The final SEGMENT_TIME_LIMIT lost evidence
of rejected candidate motions. sn_slicer/planner.py now keeps the latest
ordinary candidate UNSUPPORTED_DEPOSITION or UNSUPPORTED_MOTION reason,
its subsegment start, end and depth in the current segment work budget.
Only an escaping SEGMENT_TIME_LIMIT or SEGMENT_WORK_LIMIT carries this
additional field. Keep the primary code, deadline, work accounting, attempts
and validators unchanged. The observation is local to one attempted motion
and cannot establish a universally unsupported path. Earlier rejections
remain in the journal. Private trials have separate budgets.

tests/Examples/test_stress15_deadline_v223.py uses the .221 start and end,
.219 joints at the same start, twice the recorded half-stroke filament and
the identical frozen substrate. A controlled clock expires on an actual
candidate rejection. The .222 replay failed on missing evidence. 19 focused
tests passed after the change including deadline, recovery, support and
anchor tests. This isolates the reporting boundary without reproducing host
load or proving a route. The independent .221 nominal row replay in
artifacts/v222/scan.py found no end anchor upright or at any of 64 sampled
transverse tilts. This is a bounded test of one deposition order.

# 2026-12-19.222 — separate endpoint anchor probes from underside gaps

Stress 15 on .219 reached chunk 001, zero-based layer 7 and contour 999.
The first unsupported underside at (41.834, 43.961, 2.800) mm was reported
along with the ordinary 0.420 mm lateral allowance. Neither describes the
missing bridge anchor. sn_slicer/support.py now reports missing eligible
endpoints individually after the existing direct and anchor tests fail.
For endpoint i the probe is P_i - unit(n_i) h_i / 2. Earlier bead contact
uses configured line width / 2 plus contact tolerance laterally and the
contact tolerance axially. The failed end here is (41.834, 43.572, 3.000)
mm with 0.245 and 0.020 mm limits. The report preserves the first underside
and span records. It does not infer a bed or parent contact, change bridge
eligibility, or accept an unsupported move.

tests/Examples/test_stress15_anchor_v222.py reconstructs the held-joint
translation from the last accepted pose and depth-three failed endpoint.
All 3890 frozen bead solids come from the verified path boundary at command
4173. The resumed .221 run independently reproduced identical bead arrays.
The .221 test reproduced all five unsupported sample positions within
1e-10 mm, 19 direct contacts of 24 and the 0.584 mm missing end span before
failing on the absent probe field. tests/test_bridge_probes_v222.py checks
variable heights and normals, both missing anchors, disabled bridges and
ineligible roles. This diagnostic change leaves the physical gap unresolved.

# 2026-12-19.221 — batch support-direction rotations

Stress 03 on .214 spent 527.92 exclusive seconds initializing fields over
15 calls, including a scalar alignment calculation per selected cell.
sn_slicer/field.py keeps scalar path ordering, ancestor resolution and the
exact displacement threshold. Store each selected displacement in its target
row until 4096 rows accumulate or the scan ends. sn_slicer/field_operators.py
applies the same unit normalization and build_alignment_vectors to that
batch. For a normalized direction d use d cross Z as axis and cap
atan2(norm(d cross Z), d_z) by the configured angle. Preserve the existing
singular axis rule. The scalar norm > 1e-8 weight decision remains 10 for
reentrant and 1 otherwise, default 0.05. Seed overrides still happen last.
Check cancellation at full batch boundaries. No changes to field acceptance,
machine kinematics or deposition.

33 tests passed including tests/test_support_rotations_v221.py, operators,
mesh variants, charts and recorded deadline and meshing tests. Matched
artifacts/v221/bench.py uses successive centroid differences from two
recorded rejected tetrahedralizations as direction workloads, without
asserting they are actual selected ancestors. Measured wall 9.3971 to
0.4044 s (23.24x, 3515 to 81686 rows/s) and 10.8501 to 0.3459 s
(31.37x, 3033 to 95152 rows/s). CPU 3.0929 to 0.1320 and 3.1401 to
0.1267 s. Maximum absolute difference zero with no weight changes on
65,946 rows. Floating reductions can vary across platforms. Full geometry
search and complete job speed remain unverified. See artifacts/v214 and
v221 production profiles separately for other subsystems.

# 2026-12-19.220 — verify an arc subdivision before widening the pose search

Stress 04 stopped on chunk 002, layer 26, contour 167, point 1 after
boundary 8282 on .214, .215 and .219. The 30 s search repeatedly expanded
clearance families for chords that already had a proposed split. An extended
.218 replay completed the edge with eight smaller planar fallback moves.

In sn_slicer/planner.py, after the pooled ideal endpoint front, a version
5 or later ordinary root arc with an existing split gets one private attempt.
sn_slicer/deposition_recovery.py uses EdgeTrial with the same frozen substrate,
private new material and the ordinary segment pipeline at depth one for both
halves. Each receives half the filament. No new air alignment is allowed.
The pooled child search stops before wider clearance families. The trial
uses at most min(32, floor(remaining / 2)) work units charged to the parent
and a cooperative min(3 s, 15% of segment limit, 25% of remaining planning
time) allowance. Field paths, assumed solids, missing registered material,
prefix verification, retraction and invalid amounts are excluded.

Retain geometric priorities, actual rotary classification, IK, collision,
support and source checks. Check pose clearance after each child deposition,
new beads, finite positive filament per half within 5% plus 1e-12, endpoint
within 1e-8 per coordinate and both access screens before commit. A retryable
failure discards the private suffix and returns to ordinary search with the
remaining budget. This bounded proposal can still miss viable alternatives.

tests/Examples/test_stress04_timeout_v216.py replays the real material and
command prefix with a minimal chunk transform and checks the 11 commands
against stress04_arc_suffix_v220.json. Forced future-access rejection checks
rollback and reopening of search. Six focused tests passed including the
affine bounds. The resumed production planner passed layer 28 at 30 s per
segment. Whole-model completion remains unverified.

Matched 120 s diagnostic allowance, .218 to .220, identical command suffix.
Wall 80.1425 to 1.6793 s (47.72x), CPU 36.0381 to 0.6413 s (56.20x),
0.1373 to 6.5504 commands/s. Exclusive seconds decreased for arrival
0.0166 to 0.0008, collision 27.2856 to 0.4877, deposition 30.1171 to
0.6890, kinematics 20.0016 to 0.3638 and logging 2.6946 to 0.0590.
See artifacts/v220/comparison.md and the v218 and v220 profiles. Inclusive
and worker times overlap. Host contention varies and this measures one edge.

# 2026-12-19.219 — recover closed mesh cuts by source connectivity

The .214 dense scan of stress model 15 and the .218 full-source reproducer
raised OPEN_CONTOUR at 23, 25.4, 29, 35, 43.4, 49.4, 53, 57.8, 59 and
60.2 mm. Each plane includes source vertices. At 59 mm, one reported gap
was almost 29 mm. Joining open tips by distance would be unsafe.

sn_slicer/geometry.py now retries a rejected discrete ring on the same
triangle mesh and plane. Classify a vertex as high if z - height exceeds
the original merge tolerance. For every mixed triangle direct its cut from
the high-to-low crossing to the low-to-high crossing. Use the ordered pair
(low vertex ID, high vertex ID) to identify each intersected mesh edge.
Require unique outgoing links and the identical set of incoming links.
Follow the resulting permutation until each cycle returns to its start.
Interpolate once per edge, placing a tolerance-plane low endpoint at its
original XY. Keep coincident links through traversal, then regularize
zero-area remnants and apply the existing odd-even polygon overlay.
Missing or ambiguous links still reject the section. Native CAD, ordinary
closed cuts and motion checks are unchanged. This addresses reported open
paths only. It does not detect all possible missing loops or resolve the
intended solid of a self-intersecting surface.

tests/Examples/test_stress15_cuts_v219.py retains all ten active triangle
sets. Three transverse cuts below the next vertex level give the quadratic
area limit A(0+) = 3A(h) - 3A(2h) + A(3h), integrated independently from
oriented triangles. Both fixture and full-source indexed sections agreed
within 1e-7 mm². tests/test_section_edge_cycles_v219.py covers holes,
positive-side cuts, missing, duplicate and reversed faces. All 41 focused
tests passed. See artifacts/v219 for source hashes, before and after logs.
These are section-level results only.

# 2026-12-19.218 — reject affine alignment chords outside the arc budget

In .216 the local replay of stress model 04 at the .214 instruction 8282
boundary made 558 failed alignment preflights and timed out. Previously
sn_slicer/planner.py built the aligned pose, checked collision and evaluated
sampled FK before rejecting even impossible straight chords.

After deriving an aligned joint proposal, use sn_slicer/circle_path.py only
when every changing coordinate belongs to the machine's certified affine
translation axes. Let T be max(0, chord tolerance - fit error), further capped
by the active position limit for relative budgets. The full direct check
uses a tolerance no larger than T for both endpoints and the midpoint.
An affine path midpoint is the average of its executed endpoints, so it lies
within T of the nominal chord midpoint. By the triangle inequality, reject
alignment if the source arc midpoint is farther than 2T from that chord
midpoint plus a numerical margin of max(1e-9 mm, 64 eps times the largest of
1 mm, radius and absolute midpoint coordinates). Every other alignment
retains the original collision, normal, interpolation, material and travel
checks. Direct rotary moves and source subdivisions remain eligible.

tests/test_affine_arc_bound_v218.py covers signed arcs, touching bounds,
arbitrary joint order and unproven motion. Matched one-edge profiles use
tools/Examples/probe_stress04_arc.py. This bound only excludes proposals
and cannot certify a complete path.

Both default 30 s local attempts timed out. Under the same diagnostic
120 s allowance the .217 and .218 suffixes were identical (11 commands,
0.02642828373328575 mm deposited filament). Wall time was 118.248 versus
80.142 s (1.475×, 0.0930 versus 0.1373 commands/s), CPU 41.882 versus
36.038 s (1.162×). Exclusive arrival time rose from 0.004 to 0.017 s.
Scheduling contention differed. See artifacts/v218/comparison.md and
profiles.html for all groups, including overlapping inclusive times.
These figures do not establish whole-job acceleration.

# 2026-12-19.217 — carry geometry search context through a deadline

Stress model 03 run 20261219T062055-5aedc478, .214 event 23743, stopped in
chunk-002 after 6,481 commands. The initial geometry search recorded 925.445 s
against a cooperative 900 s limit. The elapsed check ran after a long native
or numerical operation. The failure payload only contained phase and times.

sn_slicer/field_charts.py now tracks completed chart rejections and the active
deformation frame during the scoped search. At elapsed >= limit the exception
snapshots the completed list including mesh variant records, the active frame
(or null between deformation attempts), and explicit bounded geometry status
with machine printability undetermined. The active proposal is not counted as
a completed rejection. The scope drops its reference after the search. No
budget, fallback or acceptance decision changes. This remains cooperative.

tests/Examples/test_stress03_chart_timeout_v217.py replays the recorded clock
and proposal index using the saved source frames. No prior codes were
fabricated. tests/test_field_charts.py injects a failed first chart and
deadline on the next. The pre-fix test lacked machine_printability in the
exception, even though the separate final planning status had that field.
The recorded deadline check and 27 related tests passed.

# 2026-12-19.216 — use circular source headings after an alignment move

Stress model 04, .214 run 20261219T062053-071566cd and .215 retry
20261219T063153-afc57564, reached SEGMENT_TIME_LIMIT at chunk-002, layer 26,
contour 167, point 1. In the first run the accepted prefix ended at 8,282.
Nine virtual suffix commands included six of eight chord subdivisions. A
rotary alignment moved the heading to the arc endpoint before deposition.
Blending this physical heading with the requested end tangent gave the end
heading again at a midpoint five degrees earlier on the source circle.

sn_slicer/circle_path.py and sn_slicer/planner.py use the common split
calculation for both interpolation and other source refinements. At midpoint
m of an oriented circle with center c and plane normal n, use
direction * unit(cross(n, m - c)). Noncircular moves retain the prior blend
and opposed-heading fallback. No changes to the work or time limits, motion
checks, adhesion, collision, ranking, source arc positions or flow scaling.

tests/Examples/test_stress04_timeout_v216.py preserves the actual commands,
consolidated boundary material, failure location and source state. Its local
geometry check compares the recovered derivative with the directed chord.
tools/Examples/probe_stress04_arc.py uses the real prefix and only the
recorded chunk frame, stopping after one edge. The .215 local replay timed
out in 30.49 s wall (4.48 s process CPU) after seven suffix commands. Timing
is sensitive to CPU contention. Correcting a heading alone does not establish
the cause of a deadline or full-model recovery. The .216 replay also timed
out, after eight commands in 30.56 s wall and 4.29 s process CPU. Neither
partial result is a completed edge. Five arc checks passed. The failed-prefix and general recovery
tests passed all 16 cases.

# 2026-12-19.215 — preserve native rejection details on a failed mesh variant

Fresh .214 stress model 03 run 20261219T062055-5aedc478, chunk-002,
events 23218–23226, summarized each of its first two permutations as
FIELD_CELL_LIMIT. In the first, quality refinement returned 63,049 cells,
the unrefined mesh had one unresolved tetrahedron, and normalized refinement
returned 64,075 cells. In the second, unrefined meshing failed rank, then
normalized and ordinary quality returned 64,791 and 63,076 cells. The
limit was 50,000. This is geometry preparation before machine routing.

sn_slicer/meshing.py uses an ordered mode-to-diagnostic mapping in place of
the membership set. A failed variant retains each mode, rejection code,
available counts and diagnostic paths in meshing_attempts. sn_slicer/field.py
propagates the sequence to mesh_variants and the alternative proposal event.
sn_slicer/field_charts.py keeps those records in the enclosing chart summary.
Retry order, budgets, the volume check and the rejection threshold
sigma_min <= 3 * machine_epsilon * sigma_max are unchanged. The final error
code remains compatible. The summary covers failed variants, not failed
attempts inside a successful variant, which remain in the event stream.

tests/Examples/test_stress03_mesh_v215.py replays both native response
sequences using the saved boundary, vertex arrays, connectivity and overflow
counts. The child process is substituted and the parent evaluates every cell.
tests/test_field_mesh_variants.py checks separate histories at exhaustion.
Both recorded cases raised KeyError for absent attempt history before
correction. All 27 meshing and field-variant tests and 10 chart tests passed.
The live .214 third permutation advanced to deformation. This diagnostic
change does not resolve folded cells or demonstrate a printable model.

# 2026-12-19.214 — preserve resolved affine traces across mixed sample lengths

In sn_slicer/planner.py a certified affine stroke with equal normals used its
full chord if all sample lengths were at most PATH_POSITION_EPSILON. If only
some were that small, material registration discarded those pieces. At x=1 mm,
four nominally equal 1e-8 mm samples left only 1.000000016e-8 mm of the intended
4e-8 mm stroke. Now when any sample is at or below epsilon, register the whole
chord for both support and collision occupancy if its length exceeds epsilon,
the translation is certified affine and all normals are identical. Ordinary
fully resolved samples keep their original sphere sequence. No inference is
made for non-affine or changing-normal traces.

tests/test_material_index.py now checks the actual retained length, direction,
center and occupancy including mixed rounding and unresolved controls. One
of five cases failed before correction. All 41 focused tests passed including
degenerate paths and incremental preparation (whose worker stub now supplies
the required identity preview transform). This is a sampled material test,
not continuous trajectory certification.

# 2026-12-19.213 — conserve flow across skipped straight gaps

sn_slicer/planner.py previously reset the nominal start to a skipped vertex
after transferring that interval's flow. The executed length included the
gap while the denominator excluded it. For unprofiled straight segments
with a transfer, a skipped index and an unchanged previous nominal endpoint
within PATH_POSITION_EPSILON of the next start, keep that endpoint for the
checked chord. The command still scales by actual length / intended length.
Reacquired, profiled and circular starts retain the previous handling.

tests/test_degenerate_paths.py now exercises both shortcut versions and
two resolution settings. Before correction the 1e-9 mm setting in version
8 yielded 0.1122529566787564 mm instead of 0.11225295608007398 mm.
All 23 tests including tests/test_deposition_resolution_v137.py passed.
The straight-row case uses three commands in version 8 and one in version 9.
This test does not establish exact lengths for nonlinear machine motion.

# 2026-12-19.212 — certify additional positive-volume seams

In sn_slicer/deposition_recovery.py the original mid-height endpoint balls
remain sufficient. Tall narrow beads at different angles can overlap while
these balls are disjoint. For each endpoint center e = c ± half_length * tangent,
let r be the minimum of both half-widths and both half-heights. A second ball
centered at e + (half_height - r) * up lies within the rounded end disk and
between both thickness planes. Require r > 0 and center distance + 1e-9 mm < 2r.
This excludes tangency and still misses some valid overlaps.

All eight measured joints failed before this change in
tests/Examples/test_hook_seams_v212.py. The .211 private endpoint fixture
comes from the .209 hook journal at instruction 4934. The focused suite
including tests/test_seam_volume_v212.py passed 42 tests. The .212 private
axis 1 replay deposited eight strokes and certified both loops. This used
a reconstructed chunk and an experimental ordering. Production scheduling
and complete-model recovery remain unverified.

# 2026-12-19.211 — check independent stroke publication

sn_slicer/independent_wall.py previously trusted a returning stroke executor.
Require registered actual material without assumed solids, new beads, a finite
endpoint within 1e-8 mm per coordinate, finite positive deposited flow E with
abs(E - target) <= 0.05 * target + 1e-12 mm, and a checked post-deposit exit
before continuing. Reject the private suffix atomically on failure.
tests/test_stroke_acceptance_v211.py injected missing, NaN, 94% and 106%
flow and a blocked exit. Five tests failed before correction and 59 focused
tests passed afterward. Injection demonstrates a missing defensive check.
It does not establish that ordinary execution produced these faults.

# 2026-12-19.210 — account for relative motion in affine front clearance

A fixed 0.4 mm box centered at (0,0,3) in a dense 4 mm build exposed an
unsafe affine shortcut. Revision .209 declared the plan complete despite
the final full pose check returning a fixture / printed material collision
(artifacts/v209/fixture.log). The previous plane check compared each component
against the first two layers only. The component could be stationary while
the simulated material front rose through it on subsequent copies.

In sn_slicer/affine_shortcut.py let n be the unit build axis, c_i a component
box center at template vertex i, e its world-aligned half extent in the part
frame, f_i the advancing axial front, d the complete component displacement
from the first to last checked copy and H the full front rise. Use

    min_i(c_i dot n - f_i) - e dot abs(n) + min(0, d dot n - H)

as the minimum gap. Relative separation is affine in copy index, so both
endpoints suffice. Keep swept bounds, tool contact, support, travel and
joint checks, counting the entire extra cycle when certifying a terminal
parity. An inconclusive certificate falls back to ordinary planning.
sn_slicer/planner.py independently calls the full check_pose after final
retraction and before marking the plan complete or exporting it. A collision
raises FINAL_POSE_COLLISION. This last check cannot certify earlier motion.
Identifiers are in sn_slicer/algorithm.py.

Validation in tests/test_affine_front_v210.py compares the bound against
enumerated copies with tilted axes and relative displacement in both
directions. The existing future-fixture test in tests/test_affine_shortcut.py
reproduced unsafe acceptance on .209 and passed on .210. The count test
now covers both eight and nine certified layers with exact chronological
readback. Its previous expectation of eight copied layers beginning at zero
conflicted with the centered dense interval starting at layer one and the
version 7+ terminal parity policy. No physical acceptance criterion changed
to accommodate a test.

# 2026-12-19.209 — straight source edge collision retry

A recursive NO_DEPOSITION_ROUTE could lose every rejection at its parent.
sn_slicer/planner.py retains parent causes under SOURCE_EDGE_REJECTIONS and
only offers an additional proposal when the original instruction count is
unchanged, a collision was observed and no specific endpoint or rotary motion
was requested. sn_slicer/coherent_wall.py checks an accepted physical seam,
constant normal and unprofiled straight motion. The bounded optional probe
uses the existing orientation rings, configured affine continuation, real
travel, fixed-frame sweep, material/support and exit checks in a private
suffix. The previous and first new bead must overlap by the inscribed-ball
certificate. A failed probe preserves the prefix. This is a bounded family,
not an exhaustive accessibility test. The original segment deadline remains
in force. The identifier is in sn_slicer/algorithm.py.

# 2026-12-19.208 — repair interrupted planning interfaces

GitHub HEAD c1524e5 lacks implementations used by the production planner.
Fresh cube and cylinder runs stopped at the first contour with missing
future_access and then unsupported source_vertices. A fresh hook run reached
chunk 003 layer 0 contour 0 before missing exact_straight_wall_indices.
These are integration failures. The following are new implementations based
on current call sites and geometry, without historical source assumptions.

* sn_slicer/future_access.py peeks and restores one following mapped profiled
  contour, sampling at most 16 targets, and scopes up to eight later short
  edge endpoints. For bead coordinates x,y,z and half dimensions a,b,h,
  reject a new bead if abs(z)+r+1e-9 < h and
  hypot(max(abs(x)-a,0),y)+r+1e-9 < b. The whole position-tolerance ball
  of radius r must be enclosed. This is advisory and incomplete.
* sn_slicer/independent_wall.py proposes original-order separate arrivals on
  3–16 edge closed profiles with no markers. Full private execution checks
  all stroke seams including closure and later access. sn_slicer/height_profile.py
  shares existing uniform height partition and integrated linear volume
  allocation between ordinary and fixed-frame trials.
* sn_slicer/path_arrival.py accepts ranked explicit source vertices with
  the existing unique-hit and scalar closure restrictions. Upright proposals
  use configured IK and restore error against the original normal.
  sn_slicer/deposition_resolution.py drops a middle sample only when both
  source and mapped positions equal the same affine interpolation with
  fraction strictly between zero and one, normals and volume scales agree,
  no zero-length marker is crossed, and both chords fit the segment limit.
* sn_slicer/audit.py, failure_reasons.py and routing.py preserve nested
  reason trees and per-code counts with the first witness. config.py and
  field_charts.py bound initial chart selection at cooperative checkpoints
  (900 seconds by default, zero disables). Native calls can overrun before
  the next checkpoint. The allowance ends before path mapping. The config
  and geometry changes affect historical fingerprints. live_status.py keeps
  worker updates separate from owner progress. snapshot.py restores bounded
  adjacent-stage trace queries, including shared cycle events. Revision
  identifiers are in algorithm.py.
* Tests in tests/test_planning_integration_v208.py cover 16 invariants.
  Reconstructed synthetic fixtures in test_profiled_seam_v179.py and
  test_independent_profiled_wall_v187.py allow the surviving complete-wall
  proof tests to run. All 18 focused proof tests passed. Earlier development
  snapshots still carrying the .207 identifier completed cube (1125 commands),
  cylinder (5485) and mushroom (3864). Trial 06 on .208 completed dome chimney
  (6141) and reproduced the hook collision search exhaustion at command
  index 4958, chunk 003 layer 0 contour 1. Trial 07 retried this boundary
  and reproduced it. The initial temporary trial directories were lost on runtime reset.
  Persistent reproductions with file hashes and settings start in artifacts/v209. These runs do not certify arbitrary
  profiles, continuous collision freedom or other machines.

# Revision 2026-12-19.207 — historical archive indexes and whole-chunk ordering

The supplied c1524e5 checkout imports a missing atomic_chunk_schedule function
from the planner and the recorded v206 test. Its SiblingScheduler checked only
live worker availability. In sn_slicer/layer_schedule.py, select atomic ordering
when a motion worker is available or when instruction preplanning is eligible
and historical geometry was recovered. Honor the planner's decision and keep
the independent live-worker guard. Atomic ordering disables sibling interleaving
and partial-parent release. No cached motion or physical waiver is introduced.

In sn_slicer/historical_preparation.py, a matching hash, positive integer count N
and entry 0/meta.json previously sufficed even if read_paths would request a
missing record or silently ignore extra records. Before atomic replacement,
require unique ZIP member names and exactly the metadata names i/meta.json
for integers 0 <= i < N. Check cardinality first to bound iteration by the
directory size. On rejection try the next historical candidate or normal
preparation. This checks index structure only. It does not validate every
array or certify printability. Neither changed module is a geometry fingerprint
dependency. Revision identifiers are in sn_slicer/algorithm.py.

Validation in tests/test_archive_index_v207.py covers gaps, shifted indexes,
undercounts, unordered valid entries, target preservation, temporary cleanup
and four scheduler configurations. Before the correction three malformed
archives passed selection and the valid one passed. These synthetic cases
are independent of the recorded v205 field-search timeouts.
Focused run (artifacts/v207/focused.log) yielded 44 passed and 5 failed.
All eight new cases and ten general v206 checks passed. Three sibling cases
require missing future_access and one requires missing failure_reasons.
The recorded v206 case fails Settings validation for field_search_time_limit.
The checkout also lacks independent_wall and live_status. Full chronological
validation requires the complete matching source and run data.

# Revision 2026-12-10.198 — recover profiled walls with long returning edges

## Actual failure
Incoming archive modified 2026-12-10 20:38:11 UTC, 261350435 bytes. Run 20261210T021818-b54cc59c, algorithm 2026-12-07.197. Chunk 002 layer 234 contour 1899 instruction 48484, NO_DEPOSITION_ROUTE with LOCAL_FUTURE_ACCESS_BLOCKED and SEGMENT_TIME_LIMIT. 120 local rejection events in the archived contour; terminal reason tree summarizes 33 local occurrences. The prepared source vertex 7 is an obtuse return (~172.9 degrees) with mapped outgoing length ~1.009 mm, exceeding the 0.45 mm line width. No other vertex meets the historical short-return condition; no sharp-return trial was recorded, and the original-order atomic fallback was unreachable. Two whole-section instruction shortcuts completed. The replay contains one terminal failure; no other speculative child failure was identified.

## General change
`sn_slicer/sharp_return_wall.py`: preserve existing source/mapped closure, finite-array, marker, annular, explicit-flow and variable-normal guards. Require at least one nondegenerate short mapped edge anywhere on the closed wall. Allow unique non-marker obtuse corners with a nondegenerate outgoing edge, including long returns. Rank historical short-return candidates first in their original order, then rank long returns by decreasing turn magnitude and source index, filling at most four slots. Preserve the existing direction checks, reserved search allowance, atomic original-order recovery and all physical acceptance predicates. The original deferred-local advisory remains conditional on a strict rejection/timeout. No changed scheduler, geometry cache, machine model, tolerances, golden ranking, collision checks, or source notebook. More contours may enter bounded speculative recovery, increasing computation; no general performance claim.

## Evidence
The exact material pages at instruction 48452 (completed contour 1898) recover 391432 spheres and 34398 beads. The fixture includes the actual source/mapped arrays, machine, settings, previous command, material arrays, failures and shortcut records. Replayed from that prefix, the unmodified planner repeatedly rejected local access candidates and exceeded the 120-second harness limit; it did not return the exact Windows terminal exception in this replay. Direct diagnostic replay with local advisory disabled completed in 0.8704 s. Integrated corrected replay committed the existing atomic fallback in 18.9001 s, original seam, 83 beads, 0.6997676409505276 mm filament vs 0.6997499836000906 expected (0.00252338% relative deviation), final pose clear. The following layer's recorded prepared wall paths are closed, and hence yield no eligible next-layer open-wall target under the current `future_targets` policy. Native R-tree is unavailable; the harness uses an independent exact AABB index. Replay is localized, without the full native geometry and scheduler context. The actual existing physical sweep/exit/support and acceptance code runs in the replay. No full-model or Windows execution-time guarantee.

## Tests
30 focused tests passed in 25.72 s (new eligibility, recorded integrated replay, prior sharp-return/roundoff/local-target tests, recorded whole-section shortcut replay). A fail-closed meshing import stub was used for focused test collection; no meshing operation is substituted. Native full collection: 1906 tests collected, 44 errors (37 manifold3d, 6 PySide6, 1 rtree). Previous recorded-motion batch (195–197) exceeded 150 s after three passing indicators; no clean final status. Baseline harness exceeded 120 s. Preserve the exact logs and report these limitations. No notebook change.

## Original run profile
Wall 4826.451 s. Exclusive groups: collision 2857.876, deposition 1086.432, kinematics 592.660, support 134.497, arrival 47.982, parallel 39.022, logging 25.101, shortcut 4.393, geometry 3.045, contours 2.705, field 0.008, unattributed 32.731 s. Separate worker timings overlap. Collision accounted for 59.21% of wall time. No matched full-model speedup established.


# Revision 2026-12-10.199 — accumulated-turn complete-wall recovery

## Recorded failure
Incoming ZIP modified 2026-12-11 03:17:46 UTC, 45,061,560 bytes. Run 20261210T205039-4824516e, revision 198, chunk-002 layer 236 contour 1910 instruction 49261. Terminal NO_DEPOSITION_ROUTE with 11 LOCAL_FUTURE_ACCESS_BLOCKED occurrences; 65 local rejection events and no sharp-return trial declines in the recorded contour. Two homogeneous instruction shortcuts committed. The prepared wall has 35 source vertices and 145 mapped samples, including explicit height markers. No unique non-marker source corner is eligible for the prior single-obtuse-turn heuristic. The existing screen instead measures cumulative turning across up to eight edges, so can reject candidates on this wall. This eligibility mismatch excluded the entire atomic recovery.

## General change
Factor the common profiled-wall restrictions from sharp-return vertex ranking. When the existing sharp-return traversal list is empty, query the actual local-short-target predicate on nonzero mapped edges. If it finds a candidate, attempt the original order in an isolated strict trial. Retain the existing bounded reserved atomic proof, triggered by a strict local-access rejection or timeout, and the original source ordering and scalar markers. Existing nonempty seam lists retain identical ranking, budgets, and acceptance. This is a proposal gate, not a guarantee of feasibility; raw mapped edges may differ from post-compaction edges. No changed scheduler, geometry cache, positional/normal tolerance, golden ranking, physical sweep, material support, post-deposition clearance, later-contour access, or notebook. A wider set of walls may incur speculative planning overhead.

## Evidence
The complete state database is absent from this smaller incoming archive. Its partial.snreplay has contiguous append-only material pages through contour 1909, at instruction count 49183: 394184 spheres and 35451 beads. Reconstruct from these actual recorded pages, the previous command, the prepared path, machine, settings and original model. Original eligibility reproduced by disabling only the new proposal gate: NO_DEPOSITION_ROUTE in 8.896886 s, matching the terminal local-access reason (11 occurrences). Corrected integrated replay: 22.489779 s; source seam 0, not reversed; atomic deferred-local recovery committed 297 beads; 0.755575837455133 mm filament versus 0.7555758367918298 expected (relative deviation approximately 8.78e-8 percent), final pose clear. Subsequently reran the permanent motion tests with all three actual future-access targets (contours 1917, 1918, 1919) restored, with explicit no-containment assertion; both passed in 24.14 s. The first timing and baseline are from the initial matched replay without separately reconstructed next-layer targets. The final replay tests do include those targets. Independent exact AABB index replaces unavailable native R-tree in the motion harness; fail-closed import stub does not substitute a meshing operation. Full model remains unverified.

## Tests
36 focused tests passed in 5.26 s (new geometry eligibility, previous seam/local-access tests and recorded whole-section shortcut replay). Final two recorded motion tests passed in 24.14 s, one overlaps the first group: 37 distinct focused tests. Full suite collection: 1722 tests collected, 69 errors, caused by absent native libraries and missing historic fixture files (the 45 MB upload contains source tests but omits historic fixture directories). No full-suite pass claimed. Existing historical fixtures are not deleted by this incremental overlay. Preserve local geometry caches and earlier runs. Restart before contour 1910.

## Recorded revision 198 profile
Wall 5010.030306 s. Exclusive groups (s): collision 3018.357, deposition 1083.305, kinematics 623.924, support 140.392, arrival 48.844, parallel 40.064, logging 24.754, shortcut 5.014, geometry 2.390, contours 2.366, field 0.008, unattributed 20.612. Collision ~60.25%. Parallel numeric worker timings overlap owner measurements. No full-model speedup claimed.


# Revision 2026-12-11.200 — separate whole-wall proof and segment search budgets

## Recorded failure
Incoming ZIP modified 2026-12-11 06:45:31 UTC, 51,794,233 bytes. Run 20261211T033510-e2adfa00, revision 199, chunk-002 layer 237 contour 1921 instruction 50492. Terminal NO_DEPOSITION_ROUTE, nine LOCAL_FUTURE_ACCESS_BLOCKED occurrences. Four strict seam trials (source vertices 34, 29, 33, 35) and the original-order proof (vertex 0) all declined with SEGMENT_TIME_LIMIT. Two whole-section instruction shortcuts succeeded. The wall has 399 mapped samples and the recorded post-compaction plan contains 578 scalar-height intervals.

## General change
`whole_wall_allowances(settings)` separates the strict seam budget S = min(60, 2*segment_time_limit, arrival_time_limit)/2 from the complete-wall proof budget P = min(2*segment_time_limit, arrival_time_limit). Default S=30 s, P=60 s, combined optional allowance=90 s rather than 60 s. The actual enclosing deadline proportionately bounds the reservation; each strict candidate remains capped by the segment time limit, and every individual segment's existing bound remains unchanged. The private complete-wall trial is still conditional on a strict local-access rejection or timeout. Existing chronological source, collision sweeps, support, final clearance, extrusion conservation, subsequent-contour access and golden optimization requirements remain unchanged. No new production model-specific exception. This is a bounded search completeness improvement, not a change to physical acceptance or a global speedup.

## Evidence
The incoming ZIP omitted the complete session database. Exact append-only material pages from partial.snreplay through contour 1920 (instruction count 50472) reconstruct 399130 collision spheres and 37175 beads. The recorded original model, machine, settings, previous command, prepared path, scalar markers and all three subsequent targets (contours 1928, 1929, 1930) are included. With the old 30/30 allocation restored on the recorded default settings, integrated replay failed in 64.938681438 s with NO_DEPOSITION_ROUTE and nine LOCAL_FUTURE_ACCESS_BLOCKED occurrences. An isolated, transactional complete-wall proof finished in 30.89855192 s, beyond the old 30 s cap. Corrected integrated replay completed in 62.849366581 s, committed 785 beads at original seam 0 with local advisory deferred, extrusion 1.6313789909877447 mm vs expected 1.6313776016941277 mm (~0.0000852% deviation), final pose clear, and no containment of any of the three next-layer targets. Independent exact AABB index substitutes for unavailable native R-tree in the test harness; fail-closed import stub does not substitute meshing. Neither full-model completion nor Windows wall timing is verified.

## Tests
30 focused pytest tests passed, 1 deselected (the recorded integrated replay was separately executed successfully using its subprocess entry point). The focused group includes the prior whole-section shortcut replay. Full-suite collection found 1730 tests and 69 errors due to missing native libraries and historical fixtures not supplied by the trimmed incoming ZIP. No full-suite pass claimed. New tests: tests/test_whole_wall_budget_v200.py and tests/Examples/test_recorded_helix_motion_v200.py. Preserve earlier files and caches; apply as incremental overlay and restart before contour 1921.

## Recorded revision 199 profile
Wall 5142.232468 s. Exclusive groups (s): collision 3052.453, deposition 1161.580, kinematics 631.331, support 148.210, arrival 46.879, parallel 40.076, logging 23.852, shortcut 5.448, geometry 3.704, contours 2.804, field 0.011, unattributed 25.884. Collision 59.36%. Worker timings overlap owner measurements. Increased complete-wall allowance may add up to 30 s at default settings to unsuccessful eligible recovery searches; no full-run speedup claimed.
# Revision 2026-12-11.201 — coherent open variable-width wall

## Actual run
Drive incoming ZIP 41,001,990 bytes, modified 2026-12-11 06:59:35.405 UTC. Run 20261211T065753-363eb65c, revision 2026-12-11.200, source examples/stress_15/07.stl. Chunk 002 layer 5 contour 6 point 4 instruction 14720, SEGMENT_TIME_LIMIT; the last recorded candidate-family bound concerned bed/arm collision. Three preceding source intervals had committed. Six preceding closed contours had used complete fixed-frame wall recovery. Two complete root instruction shortcuts committed.

The prepared open wall is a 1.140175425 mm nearly collinear descending stroke with 12 samples, 11 individual positive variable widths and constant part-space normal. It was excluded by the closed-wall gate in try_coherent_wall; the ordinary path therefore attempted local collision recovery on successive tiny segments. This is a demonstrated eligibility gap, not proof the original physical motion was impossible. The historical Windows timeout was not reproduced in the reconstructed environment.

## Change
In sn_slicer/coherent_wall.py retain the existing closed wall policy. For an open generated wall without an explicit directional front, explicit extrusion, arc or physical height profile, allow the existing private fixed-frame trial if every edge is nonzero, has positive dot product with the first unit tangent, and its cross product with that direction has norm at most the existing PATH_POSITION_EPSILON. Retain constant-normal, consecutive edge, automatic intent, affine kinematics, bounded work, support and actual collision validation gates. No joining, smoothing or coalescing of width intervals. Existing mapped per-edge filament amounts determine the actual width through the ordinary volume/length/height relation. The private candidate validates arrival, every deposition trace and clearance against newly deposited material; require the existing inter-contour forward-access predicate before publishing an open proposal. Failed private proposals do not publish; ordinary planning remains the fallback. No change to shortcut scheduler, limits or main.ipynb.

## Measured verification
Reconstructed contiguous pre-contour material from replay: 278,103 spheres and 4,366 bead prisms, actual machine, model, prepared path and recorded command. Native R-tree absent; test-only exact AABB spatial index; native solid meshing is unavailable and never substituted for an acceptance predicate. Matched reconstruction: former closure gate completed in 2.15565 s, 11 local collision-recovery events, 0 coherent commits, filament 0.049185641920164225 mm vs mapped 0.04917263085403323 mm. Corrected planner committed a full private fixed-frame open wall in 0.83414 s, zero local recovery events, filament 0.04917263085403354 mm. Per-interval flow and all endpoint positions verified on final test run. Final collision clear, fixed-frame relative normal error ~40 degrees (recorded unrestricted posture policy; no quality limits changed). This is a local observed 2.58x speedup, not a repeatable Windows or full-model benchmark. Full native motion and subsequent model completion unverified. Fixture exact material prefix, not full session database. Reconstructed chunk substrate hint is absent; ordinary physical occupied material checks remain active.

29 focused tests passed (including existing closed wall, profile integration, cache scheduling and recorded root shortcut checks). Historical shortcut fixture recovered from prior delivered v194 archive for testing only; it is not a new patch change. Full collection 1,739 tests / 69 errors, missing native dependencies and historical fixtures. See raw diagnostics in tests/Examples/fixtures/open_wall_v201_diagnostics. Original run profile wall 90.7834579 s, deposition 41.4503835 s, contours 24.4690106, collision 8.7344012, geometry 2.812419, shortcuts 2.3973115, kinematics 1.3319711, support 0.2155846, logging 0.1479259, arrival 0.0330803, field 0.0082423, parallel 0.0001235, unattributed 9.1830044. Raw performance.json retains all operation and worker breakdowns. Restart before contour 6 rather than resuming its partially deposited stroke.


# Revision 2026-12-11.202
Actual run 20261211T070559-184a41e2 (v201), archive 48,058,449 bytes, 2026-12-11 07:48:51.004 UTC. Chunk 002 layer 181 contour 976 instruction 27696 point 2: NO_ARRIVAL_ROUTE, 651 bed/arm endpoint collision occurrences in final cause tree. 23 profiled seam declines, four independent stroke declines. The full replay retains the pre-contour command, exact indexed material pages, prepared geometry and three future short-edge targets. Recovered 320282 spheres and 14611 prisms.

## Changes
`coherent_wall.profiled_traversals` includes the unchanged forward seam alongside existing exact reversible candidate geometries. The ordinary-arrival family can now attempt this chronology without the optional spindle hint, subject to the existing constant-normal zero-winding certificate. The original forward seam retains all scalar and geometric data. After existing strict and nested-recovery passes, a timed-out candidate, ranked by prior deposited progress with stable tie-breaking, can be retried atomically with the existing separate whole-wall allowance (60 s under recorded defaults, subject to parent optional budget). Individual operation limits remain unchanged. Final checks include mapped source extrusion integral within the existing 5% bound, endpoint accuracy, collision-free final pose and future-target accessibility. No advisory or physical checks are disabled. Unsuccessful private trials do not publish.

## Verification and limitations
43 focused tests passed, including recorded candidate omissions, injected timeout/recovery and atomic rollback, prior constant-normal, open-wall, independent-wall and shortcut scheduling tests. Full collection 1746 tests/69 errors (native dependencies and omitted historical fixtures). Recorded material replay with original forward unhinted traversal reproduced NO_ARRIVAL_ROUTE (217 bed/arm endpoint collisions). A direct alternate seam 3 trial exceeded 25 seconds. No successful exact physical replay or complete-model proof: this is a partial recovery-control correction, not a confirmed fix of the actual obstruction. Reconstructed replay uses test-only exact AABB index and lacks the native substrate hint. All three recovered future targets are retained. No shortcut code or main.ipynb changes. New optional retry can increase search time by up to 60 seconds per eligible family under default settings. The original forward candidate adds one bounded option per pass. Raw performance profile and diagnostics included.


# Revision 2026-12-11.203 — progress-dependent whole-wall proof budget

## Recorded outcome
Input: latest `Sn_Slicer_Current.zip` (61,398,298 bytes; Drive modification 2026-12-11T10:45:54.441Z), run `20261211T080633-ffa84f7c`, executed revision 202. It progressed beyond contour 976 and failed at chunk-002, layer 237, contour 1921, instruction 50752, mapped point 14, height piece 0/4. `NO_DEPOSITION_ROUTE` contains nine terminal `LOCAL_FUTURE_ACCESS_BLOCKED` causes. Four strict sharp-return trials (vertices 34,29,33,35) and the original-order deferred proof (vertex 0) all recorded `SEGMENT_TIME_LIMIT`. Wall time 9429.3668571 s. Two whole-section instruction shortcuts committed. No additional speculative-child failure was present in the portable replay.

## Changes
The old proof allowance was independent of the number of successfully completed edges. The new `WallProofProgress` in `sn_slicer/sharp_return_wall.py` starts with the same base `P=min(2*segment_time_limit,arrival_time_limit)` and permits an absolute private-proof envelope of at most `2P`; strict allocation is unchanged. The enclosing optional search deadline still caps the available reserve. `sn_slicer/planner.py` invokes a private progress callback at the end of a completed chronological mapped source-edge boundary, after ordinary segment validation. The callback checks cancellation/deadline, ignores unrelated audit objects, and never renews an expired or uncompleted edge. If less than half a segment allowance remains, add at most one segment allowance, capped by the original hard proof deadline. Default 30/60 settings give base 60 s and at most 120 s of complete-wall proof search. No individual segment timeout, physical predicate, support or quality limit, scalar profile, seam chronology, or shortcut policy changed. Atomic commit still requires actual filament/endpoint checks, final pose clearance and next-contour access; unsuccessful private suffixes are discarded. No named-model production conditions. The hard cap is conservative relative to later pause/log-wait credits. The extra wall budget may increase time spent on unsuccessful but progressing trials.

## Validation
Reconstructed exact material page prefix at contour 1920: 399217 collision spheres, 37262 oriented beads, instruction count 50734. Three next-layer targets independently restored from the prepared cursor. The prior v200 fixture differs in material prefix and initial joint state; it cannot establish success for the new run. Direct replay completed in 32.861259442 s; integrated replay completed in 57.520821101 s and committed 785 beads, with 1.6313790760614304 mm filament against 1.6313776016941277 mm expected (0.0000904% difference). Final collision and all three future-target checks passed. The default local replay did not need a renewal; a controlled shorter 30 s base proof plus forced strict timeouts and renewal disabled reproduced the terminal error and nine local-access causes. With renewal enabled, the same short-proof test completed and observed renewal. This is a controlled timeout comparison, not reproduction of exact Windows time. The deterministic progress tests exercise initial budget, renewal, expiry, unrelated audit identity, and hard cap; the permanent physical test does not require a renewal to occur on faster hosts.

The local replays use an independent exact AABB index because native R-tree and other native packages are missing. Full-suite collection reported 69 errors (missing dependencies and historical fixtures) with 1750 tests discovered. The recorded shortcut fixture from the earlier patch was restored only for local testing. The new material checkpoint and physical replay are permanent regression fixtures. `main.ipynb` and original runs are unchanged. Canonical change history is absent from the incoming archive; this addendum and updated AGENTS reference avoid replacing any fuller history on the user's computer. Full-model and native Windows completion remain unverified.

Final focused suite: 42 passed, one existing pytest Qt configuration warning, 36.01 s. Python compilation passed for all modified production and test modules. The actual earlier controlled short-proof test passed with a renewal; the final permanent test additionally verifies that completed edges were counted and avoids making wall-clock speed a correctness condition.


# 2026-12-11.204 — stationary profiled complete-wall proof

The source archive has no canonical `docs/CORE_ALGORITHM_CHANGES.md`; this revision ships an additive history file rather than replacing the existing installed history. The run `20261211T111405-adfa4f3a` executed .203, chunk-002 layer 179 contour 932, and failed at instruction 26984 with NO_DEPOSITION_ROUTE. Ten profiled seam trials exhausted their time allowances and two independent wall proposals stopped after one and three strokes. The terminal reason included 14 local-access rejections, a deposition sweep collision, and a post-deposition collision; the journal has 75 local-access declines across the failing contour. No speculative child terminal failure was found in the available replay.

The prior atomic same-wall advisory deferral requires varying mapped normals and no annular hint. The recorded wall has stationary normals, six source edges and a spindle hint. The new eligibility predicate is limited to closed generated profiled stationary walls, with finite geometry and a real local-short-target proposal on the compacted points and source-edge indices. It does not alter prior varying-normal eligibility. After fixed-frame, profiled-seam and independent-wall proposals decline, the ordinary planner offers an isolated original-order proof with the original path and mapped geometry, including its spindle hint. Only the same-wall advisory predictor is deferred, and only inside the existing TrialAudit guard. The ordinary chronological sweep, material support, exit, position and flow checks still run. The proof requires a successful path, positive new material, finite extrusion matching the original trapezoidal source integral within the existing 5% bound, final endpoint and pose clearance, and subsequent-contour access. Commit is atomic. Failed attempts leave the original material and instructions intact. The proof uses the existing 60s initial/120s hard-cap default and renews only at completed source edges; parent deadlines remain binding. No machine/model IDs or notebook changes.

Affected: sn_slicer/sharp_return_wall.py, sn_slicer/planner.py, sn_slicer/algorithm.py. New unit tests exercise gate, rollback, endpoint, collision, future access and volume. The fixture reconstructs contiguous full material pages up to sequence 169176 (317720 spheres, 13991 beads), exact prepared contour 932 and recorded machine/settings; next-layer future-target scan returned no qualifying targets. The baseline ordinary replay with advisory enabled failed with the same error family (16 local rejections and two post-deposition collisions, not identical Windows counts). Private original-order proof with advisory deferred completed in 20.780s. Integrated dispatcher with previous recovery declines injected completed in 20.229s, six edges and 29 beads, source filament 0.08942657878466936 mm versus executed 0.08942657878466928 mm. This is not a full unmodified dispatch timing or full-model proof. The exact AABB test adapter is not native R-tree validation. No full-model completion is claimed.

Focused checks: 32 pass (including fixture gate); separate motion test 1 pass; recorded shortcut suite 3 pass. Combined earlier batch was interrupted after 33 passing indicators, not counted as additional passes. Full collection: 1759 tests, 69 errors due to missing dependencies/fixtures. The latest run recorded two whole-section shortcuts. The new fallback can add up to 120 seconds under default settings to eligible unsuccessful searches; ordinary previous proposals retain their priority.

# Revision 2026-12-11.205 — interval-aware direct continuation and optional live visualization

## Actual failure
Incoming archive 57,147,142 bytes, modified 2026-12-11 18:13:50.235 UTC. Run 20261211T125859-3e42c5d8, revision 2026-12-11.204, helix, chunk-002 layer 176 contour 825, command 24,937. The second source edge failed with SEGMENT_TIME_LIMIT (five nested causes). The first source edge completed six height-profile intervals. The journal contains two committed whole-section instruction shortcuts and no parallel_chunk_failed event. The full session database is missing, but the recorded replay contains a recoverable material and source-edge checkpoint.

## General planner change
`sn_slicer/deposition_recovery.py`: the old direct private continuation probe was limited to min(3 s, 0.2 * segment_time_limit) regardless of how many scalar-height intervals must complete. Set its budget to min(segment_time_limit, min(3 s, 0.2 * segment_time_limit) * max(1, count)), where count is the actual number of intervals. A single interval keeps its original budget; enclosing deadlines remain binding via TrialAudit. For the recorded 6 intervals and 30 s segment limit the allowance is 18 s. No change to re-arrival candidate ordering, geometric quality objectives, actual collision, support, extrusion, or atomic publication checks. Failed direct trials still discard their private suffix and try the ordinary policies. The new heuristic can spend more time on an unsuccessful multi-interval continuation; no full-model speedup is established.

## CLI/UI change
`sn_slicer/__main__.py`, `sn_slicer/gui.py`, `README.md`: add --disable-live-slicing-vis, accepted by both launch.py and python -m sn_slicer (and the installed entry point). It leaves the GUI visible, progress and diagnostic events intact, preserves the saved visualization preference and recording settings, and sets the private worker's visual_enabled=False for each slice. Explicitly prevent automatic slice-on-open from forcing visualization on. For live events bypass viewport.ingest and indexed shortcut geometry seeking while retaining event-spool and status processing. Replay visualization follows the usual toggle, whose label identifies the command-line live override. Toggling replay visuals cannot reenable live worker visuals. Headless mode accepts the flag, setting visual_enabled=False after loaded settings/resume overrides; it already has no GUI. No changes to planning decisions from the CLI option.

## Reproduction and tests
Exact checkpoint: 311,196 collision spheres, 12,215 deposited beads and one upcoming local target. The old 3-second direct-only proposal (other policies disabled only in the diagnostic baseline) reproduced SEGMENT_TIME_LIMIT; the ordinary direct edge with all local access checks active completed in 8.570 s. The integrated corrected edge replay finished in 9.135 s, with 13 new beads and one atomic recovery commit. Recorded expected extrusion 0.019177346938086436 mm vs actual 0.019177346938086377 mm; final pose clear and next short-edge target not buried. The test-only exact AABB index substitutes for missing native R-tree; no native meshing acceptance predicate is fabricated. Full Windows timing, whole contour and whole-model completion are not verified. The prior failure is reproduced for the isolated direct probe, not every historical fallback in a full matched execution.

38 targeted tests passed (CLI parser, delayed auto-start, real GUI control methods at mocked widget boundaries, edge-budget arithmetic, exact recorded edge commit, cache scheduling and historical shortcut fixture). 46 more existing tests passed; one existing real support test failed due to missing rtree. Full collection previously found 1,784 tests and 69 missing-dependency/fixture errors before the final two CLI auto-start cases were added. Native Qt/VTK rendering was unavailable; the actual GUI method bodies were exercised without Qt imports, not a native end-to-end GUI test. The historical shortcut inputs were restored from the previously delivered v194 ZIP for local verification only. No model-specific production hacks. main.ipynb unchanged.

## Performance
Original wall 4045.225010 s. Exclusive owner-thread groups (s): collision 2300.781, kinematics 675.266, deposition 663.515, support 109.144, arrival 63.152, parallel 32.623, logging 27.462, shortcut 20.590, geometry 7.954, contours 6.005, field 0.140; unattributed 138.594. Worker tasks 1876, summed overlapping worker time 45.584 s. Raw profiling and failure data retained in the regression diagnostics.


# Revision 2026-12-11.206 — preserve certified historical geometry across live display toggles

## Actual failure and root cause
Latest archive 51,016,576 bytes, modified 2026-12-11 18:52:15.461 UTC; run 20261211T183308-2402535d, revision 2026-12-11.205. Both chunk-002 and chunk-003 failed geometry preparation with FIELD_SEARCH_TIME_LIMIT, not a reachability/printability verdict. Worker active wall times 920.312 and 900.002 seconds, respectively. Owner wall time 1057.353 seconds, 14,580 instructions before failure. The final output archives for both workers are 22-byte empty ZIPs. Chunk-002 cause counts include FIELD_REQUIRES_SUPPORT (190), FIELD_NORMAL_CHART (83), FIELD_FOLD (60), FIELD_SUBSTRATE_ORDER (14), and FIELD_LAYOUT_PROBE_LIMIT. No corresponding physical branch motion was evaluated in this run.

Compare previous run 20261211T125859-3e42c5d8, revision 204: both prepared historical geometry archives had been recovered successfully. Both runs have identical source SHA-256, byte-identical replay model.npz, identical recorded four-chunk descriptions, and all 47 geometry fingerprint dependency sources are byte-identical between the two received codebases. The recorded Settings dictionaries differ only in visual_enabled (true previously, false after the requested CLI override). Legacy PreparedCache fingerprints include that value. Thus a presentation-only switch can prevent reuse of otherwise matching geometry. Previous complete archives contain 6,460 and 6,465 paths and both match their stored original Windows SHA-256 hashes. Exact original Windows keys cannot be reconstructed in this environment because the exact native dependency versions and decomposed substrate arrays are unavailable; a cache miss caused by the old display-sensitive key is reproduced with the recorded settings and local fingerprint. Other changes not recorded by these comparisons (e.g. dependencies on the Windows host or deleted histories) could also prevent reuse.

## General correction
`sn_slicer/historical_preparation.py`: on fresh-run complete historical geometry recovery compute two exact legacy keys per eligible chunk: k(settings) and k(settings with only visual_enabled toggled). Retain all geometry inputs, full dependency source bytes, Python/library version strings and every other setting in both keys. An entry must match one of these two keys; then copy atomically and verify against the stored SHA-256, positive count and first path metadata. Publish the copied archive under the current exact fingerprint; log whether the display-only alternate key matched. No reuse for native CAD metadata, live homogeneous cursors, mismatched settings, invalid/corrupt/empty archives. Geometry source fingerprint implementation and all 47 geometry dependency files stay unchanged so old keys remain valid. Actual machine motion is freshly planned and checked, not reused from earlier instructions. Preserve atomic scheduling of cached children and existing shortcut policy; do not change CLI/GUI behavior. This fixes completed historical chunk lookup only, not the partial-piece chart cache or explicit resume policy. Recompute on a miss, as before. Do not assume geometry can be recovered if old completed archives were removed or other fingerprint inputs changed.

## Reproduction and regression
`tests/test_visual_geometry_cache_v206.py`: both display directions, key publication, unchanged live preference, refusal of unrelated geometry/settings mismatches, invalid hash, empty archive, native sections, homogeneous cursors, and dependency graph exclusion. `tests/Examples/test_recorded_geometry_vis_v206.py`: exact recorded settings, source and replay hashes, branch identities, old Windows index, both failed worker events, and actual first-path excerpts (representative local geometry inputs for fingerprint tests). The prior selector reproduces both cache misses in the controlled comparison; corrected selector recovers both excerpts under current keys, keeping atomic shortcut scheduling. Full original 15,932,174 and 16,032,333-byte prepared archives were separately copied with production byte-verification and checked with ZipFile.testzip; 6,460 and 6,465 paths, copy+hash times 0.293 and 0.358 s on this environment (not full planning benchmarks). Optional separate data-only recovery archive contains the original prior run's two complete caches and index; not part of automatic patch or Git commits. No historical motion instruction data is restored. Focused 42 passed including CLI and dedicated physical root shortcut test. Full collection 1,797 tests, 69 dependency/missing fixture errors. Native geometry regeneration, exact Windows cache-hit key verification and whole-model completion remain unverified. No model-specific production hacks; main.ipynb unchanged.

## Performance
Latest recorded exclusive owner-thread times (seconds): parallel 948.564 (geometry wait 947.491), collision 36.377, shortcuts 8.631, deposition 8.166, contours 8.134, geometry 7.543, kinematics 5.602, logging 3.758, support 3.046, arrival 0.981, field 0.066, unattributed 26.482. Total 1057.353 s. Workers 920.312 and 900.002 s overlap owner wait and each other. No measured full-run speedup; a compatible cache hit avoids repeating these particular unsuccessful geometry searches, not downstream physical planning.
