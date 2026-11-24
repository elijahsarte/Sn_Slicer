# Field-normal rotary selection and executed-heading recovery (v27)

**Baseline:** The latest `Sn_Slicer_Current.zip` in Google Drive `SnSlicer/incoming`, run `20261124T024345-0ca4fbf7` (algorithm revision `2026-11-24.25`). The v26 patch was withdrawn and **none of its source edits are included**. The archived program was cancelled during `chunk-002`, layer 71. This is a partial run, not a finished sliced job.

## Reproduced run evidence

The `events.jsonl` / lossless `session.snlog` records 24,156 extrusion instructions on `chunk-002`: 14,830 `conventional`, 5,829 `quality_fallback`, 2,004 `planar_fallback`, and 1,493 `rotary`. Using the **actual joint movement annotations** rather than the selected mode names, 3,086 moved at least one rotary joint (1,493 rotary, 1,522 planar-fallback, 71 quality-fallback); 21,070 did not. These include both walls and solid raster instructions, so the counts are not a wall-only measurement.

`classify` correctly describes 143 wall contours as curved/rotary and 378 straight solid contours as field-rotary. Nevertheless, in the field-driven **straight solid** routes there are 6,991 conventionally labeled extrusion instructions. The code's original `rotary` boolean is reserved for tangent-following walls, not normal-following fields: it is `False` for these solid contours even when `_field_active` is true. `kinematics.solve(..., rotary=False)` then accepts a fixed-rotation `affine_continuation` as soon as its normal error lies inside the 3-degree tolerance. The planner may therefore commit a physically admissible conventional instruction before inspecting a rotating solution with better alignment.

To verify that this is more than a mode-label discrepancy, 73 systematically spaced instructions among these recorded solid/field conventional commands were evaluated using the exact logged eight-axis machine and the existing `generic_ik.rotary_orientation_continuation(..., rotary=False)` solver. All 73 produced endpoints with real rotary-joint movement; **71** passed a direct 1.05x length-ratio bound and a 0.12 mm part-space interpolation error bound (0.04 mm chord plus 0.08 mm position). The local probe does not prove the material support or collision status of these candidates, and no global optimality claim is made. The first four successful sample comparisons have fixed-normal versus moving-normal endpoint errors (degrees): `2.259 -> 0.00436`, `0.567 -> 0.00012`, `2.351 -> 0.00284`, `0.221 -> ~0`.

Additionally, the run records 247 winding/lookahead rejections and physically relevant rejection events, including 4,495 rejected colliding deposition endpoints, 1,285 deposited-material collision events, and 875 component-envelope overlaps. Some fallbacks may therefore be necessary; they must remain available and validated.

## Changes

1. A **normal-field** stroke (`_field_active` with `rotary=False`) now probes the machine's general `rotary_orientation_continuation` with `rotary=False` *before* accepting a held-axis affine move. It is labeled rotary only when actual declared rotary joints change. This tracks the varying field normal **without requiring tangent-following yaw on otherwise straight fill strokes**. The candidate must pass the original direct interpolation prefilter, and the existing full endpoint, swept-collision, chronological bead-support, extrusion, and fidelity checks still own acceptance. Failure simply falls through to existing candidates and fallback.
2. The planner retains independent **source heading intent** so a curved wall cannot accidentally regain the label `rotary` through a normal-only candidate that ignores its tangent constraint.
3. After a curved-wall free-heading fallback, a new rotary re-entry gate compares the **executed** tool heading (in the part frame) with the target heading projected into the deposition plane. It uses `settings.orientation_tolerance` instead of the old fixed 30-degree angular threshold, plus the existing `settings.segment_length` distance gate to avoid re-searching every microscopic subdivision. The re-entry travel and subsequent extrusion remain physically checked. No fallback mode is prohibited.

The source introduces no model-specific, chunk-specific, axis-count, fixed-coordinate, or hard-coded test-geometry exception. No edits are made to `main.ipynb`, `Old/`, the field-height subdivision algorithm, the core CAD geometry, or the overall deposition acceptance constraints.

## Mathematical summary

For a field-normal target \(\mathbf n\), the actual tool normal in part space is \(\mathbf u(q)=R_\mathrm{bed}(q)^T R_\mathrm{tool}(q)\mathbf u_0\). A held-affine solution freezes \(q_\mathcal R\), permitting

\[ \epsilon_n=\cos^{-1}(\mathbf u(q)\cdot\mathbf n)\le\tau, \qquad \tau=\text{orientation\_tolerance}. \]

That inequality proves only **acceptability**, not that the held pose is the best available normal-tracking pose. The new candidate search explicitly constructs \(q'\) with \(\exists j\in\mathcal R: |q'_j-q_j|>10^{-7}\) and attempts to reduce \(\epsilon_n\), leaving tangential yaw free for straight field strokes. It then verifies \(\max_u\|\mathrm{TCP}_{\mathrm{part}}(q(u)) - p(u)\|\) and executed path length before forwarding the candidate to full physical validation.

For curved-wall reentry, the desired heading is \(\hat{\mathbf t}=\mathrm{normalize}(\mathbf t-\mathbf n(\mathbf n\cdot\mathbf t))\), while the executed heading is \(\hat{\mathbf h}=R_\mathrm{bed}(q)^TR_\mathrm{tool}(q)\mathbf h_0\). The next checked rotary approach is eligible when

\[\cos^{-1}(\hat{\mathbf h}\cdot\hat{\mathbf t})>\tau\quad\text{and}\quad\|\mathbf p-\mathbf p_\mathrm{fallback}\|\ge s_\mathrm{min}.\]

A 30-degree universal retry threshold does not depend on the configured angular fidelity cone. Here the policy is determined by the actual machine geometry and the requested tolerance.

## Validation and limitations

- 20 targeted regression tests passed, including four new v27 tests and v24/v25 tests. The tests ran using narrow import-only placeholders for unavailable **unrelated** native mesh-index libraries; the actual inverse kinematics and planner candidate-generation code were exercised. No collision world was replaced in production.
- Python compilation passed. ZIP is checked against the exact base source and contains only modified/new full files.
- The native full-model slicer run was **not** replayed. The isolated environment lacks `manifold3d`, `rtree`, and other native geometry dependencies, and the run includes large deposited-material state. Consequently, improved command ratios for a complete re-slice are **not yet measured**. The patch does not assert a 100% rotary result or guarantee completion where collision or joint limits genuinely obstruct it.

Apply as ordinary project-relative replacement files. Keep the previous source ZIP intact for rollback and make a fresh run; do not resume the in-progress v25 instruction prefix with changed planning logic.
