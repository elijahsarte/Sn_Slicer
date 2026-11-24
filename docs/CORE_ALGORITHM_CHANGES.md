# Core algorithm changes — revision 2026-11-24.35

## 2026-11-24.35 — Reduce dense collision unions and batch material recovery

- **Previous behavior.** Each union of overlapping KD-tree balls ran through NumPy's general sorted unique operation. In later Stress 01 layers the same dense bead IDs occurred in many balls. Bulk recovery evaluated each accepted joint chord in a separate forward-kinematics batch.
- **Decisions and mathematics.** Let `i_min` and `i_max` bound the joined integer point IDs. For at least 256 joined IDs and a span at most eight times their count and at most 2,000,000 positions, mark `mask[i-i_min] = true` and scan in ascending order. The resulting union retains every distinct ID including distinct spheres at identical coordinates. Sparse queries keep the general unique operation, and a single nonempty ball only needs sorting. Query radii, collision resolution, contact exemptions and physical separating tests retain their original definitions. Recovery batches at most 16 accepted short traces and 128 joint samples from the original `q₀ + u(q₁-q₀)` chords. Each trace keeps its own sample count and exact rows. Deposition remains chronological, long traces keep the existing path, and pending material is rebuilt before publishing each block.
- **Files and validation.** `collision.py`, `planner.py` and `algorithm.py`. For 1,574 late Stress 01 poses and 347,313 saved spheres, both collision decisions and failure pairs matched. Median check time fell from 38.43 s to 29.53 s including exact capsule refinement. The chronological proxy-only probe also matched all 512 decisions and fell from 15.37 s to 11.98 s. Reconstructing 83,002 commands took 64.55 s versus 82.87 s with identical SHA-256 hashes for all 347,313 spheres, 187,719 oriented support primitives and the recovered pose. The 38 collision tests and 23 selected restoration tests passed.
- **Limits.** Dense index marking trades up to 2 MB of scratch space for less sorting. The gain depends on the spatial density and ID span. Recovery still regenerates geometry, verifies the path digest and reconstructs every bead.

## 2026-11-24.34 — Decode only needed program and checkpoint payloads

- **Previous behavior.** Loading a saved slicing prefix decoded whole journal events with their context, clock strings, visual entries and solver mathematics, even when the caller needed only instructions or a recovery boundary.
- **Decisions.** Use the existing indexed sequence and event-block decoder to read required event data. Resolve any array references in that data and expand instruction blocks through the existing recipe reader. Full event and replay consumers retain the original decoder. Missing required data still raises an error. Instruction sequence validation, SHA-256 verification of the regenerated path, reconstruction of accepted material and all subsequent physical checks retain their existing definitions.
- **Files and validation.** `snapshot.py`, `recovery.py` and `algorithm.py`. Loading the original 83,205-command journal took 7.20–7.45 s versus 13.06–16.52 s. The hash of every command, chosen 83,002-command boundary, path digest and 71,382 deposited-material entries matched. Ten targeted state and terminal recovery tests passed.
- **Limits.** This reduces journal read overhead. Reconstructing the model's path geometry and checking subsequent motions still take most of a long recovery.

## 2026-11-24.33 — Reuse a completed IK seed and batch restored support indexing

- **Previous behavior.** A numerical narrow solve and its later broad solve both started from the same clipped current joints and could recalculate the first bounded seed. During bulk material recovery, each bead computed its R-tree box when added and again when streamed into the index.
- **Decisions and mathematics.** Cache seed zero only after a narrow numerical solve completes, including a completed miss. The key contains exact normalized point/normal/tangent and current-joint bytes, solve space, heading constraint, stopping policy, evaluation limit and geometric tolerances. A matching broad solve retains the cached result at seed zero, then runs the remaining seeds and the original endpoint deduplication, golden ordering and independent motion checks. Physical contact is never part of the cache. For bulk support recovery, compute each round-cap prism half-extent in a batch as `a |tᵢ| + r sqrt(tᵢ² + sᵢ²) + (h/2) |nᵢ|`. Stream the same bead IDs and boxes in chronological order into the existing R-tree. Ordinary online inserts keep their scalar validation.
- **Files and validation.** `kinematics.py`, `support.py` and `algorithm.py`. In seven recorded narrow-to-broad comparisons the optimized code returned identical candidates and reduced 4,473 residual evaluations to 3,964. Six index builds on 64,000 generated capsule prisms measured median 0.54 s versus 1.64 s; all boxes were bit-identical and 200 index queries retained their results and ordering. The 68 selected IK, material, collision and recovery tests passed.
- **Timed result.** The shared warm Stress 01 trial performed 6,713 fewer IK residual evaluations and verified the saved prefix 1.58 s sooner. Both runs reached the same path digest and 45,912 commands at contour 558 within 0.02 s of each other close to the 600 s cutoff. This interval showed diminishing live gains.
- **Limits.** Exact seed reuse helps only when a completed narrow solve is followed by the identical numerical problem. The previous seed's residuals remain in its original scope and a reuse event records the broad request. Bulk indexing saves part of the recovery cost. It still reconstructs the accepted material geometry from the prefix.

## 2026-11-24.32 — Reduce full-state journal overhead and fix legacy conversion

- **Previous behavior.** The ring buffer and full-state writer individually recursed into every element of small finite diagnostic arrays. Small individual schema-4 values still used zlib level 9. A legacy conversion compared event counts while the final schema-4 block could still be buffered, incorrectly rejecting otherwise valid journals.
- **Decisions.** Normalize built-in finite floats through the scalar math library. Finite native arrays of ordinary numeric types are converted in one operation. Nonfinite and other values follow the same recursive encoding rules. Live schema-4 records use zlib level 3 when it shrinks the record. The same format, lossless data, event and instruction ordering, and checkpoint commit policy remain. Legacy conversion flushes the final event block before comparing row counts and running the database integrity check. Physical planning, fidelity and golden ranking retain their existing definitions.
- **Files and validation.** `audit.py`, `snapshot.py` and `algorithm.py`. The seven-case integrated IK probe retained all 3,259 residuals and exact candidate values. With two workers, its timed solve and journal interval measured 3.36 s using the faster serialization, compared with 5.06 s before. The legacy conversion regression passed. On the wider diagnostic and recovery selection, 16 passed and the eight remaining failures also reproduced on the pre-change control.
- **Limits.** The lower compression level can enlarge some journal records. The overlap of preparation, solving and storage still varies with the job and machine.

## 2026-11-24.31 — Run independent numerical IK seeds concurrently

- **Previous behavior.** General bounded multistart IK ran each numerical seed on the planner thread, including its residual calculations and diagnostic writes. Most of the main process used one CPU core during the difficult Stress 01 field strokes.
- **Decisions.** With parallel and fast slicing enabled, the owning planner reserves one logical CPU for itself and accounts for active geometry workers. A pool with at least two available configured slots can evaluate independent numerical seeds. Each worker uses the same machine, bounds, settings, target, residual weighting, Jacobian and original seed index. The owner restores results and residuals in seed order, applies the same endpoint deduplication and golden score ordering, and owns every collision, support, reach, interpolation, timing and volume check. Serial planning handles single seeds, unsupported worker startup, legacy mid-path verification, and worker infrastructure errors. A shared generation invalidates unfinished requests on deadlines and cancellation, with owner-side checkpoints throughout the wait and journal replay.
- **Files and validation.** `parallel_ik.py`, `kinematics.py`, `planner.py`, `preparation.py` and `algorithm.py`. On seven recorded hard Stress 01 targets with full-state journaling, the warmed two-worker pool took 5.06 s versus 6.47 s. All 3,259 recorded residuals and candidate values matched, and an expired owner deadline left the pool reusable. The parallel preparation, recovery and motion suites passed 32 tests, with two fork-only cases skipped on Windows.
- **Timed result.** The ten-minute cold-cache trial executed 609 parallel requests with no process fallbacks. After the saved prefix was verified, the identical contour 423 boundary took 467.91 s versus 495.84 s with serial seeds. A dedicated Windows spawn test passed with a coupled nonlinear axis and an independent attachment.
- **Limits.** Process startup, result transfer and serialized journal writes limit gains for cheap seeds. When a partial request expires, completed results and diagnostics can be discarded with that request. The owning deadline, recorded input context and normal fallback behavior still apply.

## 2026-11-24.30 — Reduce work inside generic IK evaluations

- **Previous behavior.** Every local component accumulated a full joint-count derivative array with mostly zero columns. Every newly evaluated rotary operation normalized its direction again. Each solver residual also built the same joint-limit diagnostic array.
- **Mathematics and decisions.** If component node `k` has world transform `F_k = F_parent L_k`, its derivative is `dF_k = dF_parent L_k + F_parent dL_k`. Apply the parent derivative to all its columns and add the local term only in the joint coordinates attached at `k`. For each local column, multiply its operation derivative by the original ordered prefix and suffix. Custom nonlinear operation derivatives still use the original per-axis finite difference. A bounded cache keys rotation direction normalization on all three IEEE-754 input coordinates, preserving signed zeros. Axis limits, names and the diagonal joint-motion regularizer are constructed once per configured machine. The bounded least-squares solver, seed sequence, endpoint tolerances, ranking and physical acceptance checks retain their existing definitions.
- **Files and validation.** `generic_ik.py`, `kinematics.py`, `math3d.py` and `algorithm.py`. Seven recorded Stress 01 IK requests produced identical 3,259 residual evaluations and 32 feasible candidates. Across two runs per implementation, total median-per-case solve time decreased from 3.54–3.57 s to 2.91–2.97 s. The 53 selected finite-difference, coupled-axis, collision and golden alignment tests passed.
- **Limits.** The benefit depends on the size of the component graph, the number of transforms and the stability of the evaluated direction expressions. The same bounded numerical search can still fail or require physically checked alternatives.

## 2026-11-24.29 — Batch exact motion traces and bead envelopes

- **Previous behavior.** The generic machine path evaluated the same tool and bed transform graph separately for each sample of each checked joint chord. The trace copied rows into Python lists, computed the same deposition mask twice for affine motions, and expanded index arrays even when each sampled bead interval needed just one occupancy sphere. Recovery of the accepted Stress 01 prefix repeated this work for every deposition command.
- **Mathematics and decisions.** For each sampled joint coordinate, use the same declared transform expressions. If the IEEE-754 coordinates of one axis agree throughout the sample batch, evaluate that axis product once. Multiply the ordered homogeneous products in a NumPy batch and compute `R_bᵀ (R_t TCP + t_t − t_b)` and `R_bᵀ R_t n_tool` for each sample. The tool and bed are found through the configured ancestors. Full collision FK still includes every configured component and attachment. Sample locations, path-length and fidelity tolerances, quality order and physical checks retain their existing definitions. The deposition trace uses one nondegeneracy mask. With sphere count one for every retained trace piece, use center `start + (end − start)/2` and retain the original radius formula with `ds = length`. Use the existing expanded center/radius construction when any piece needs more than one sphere.
- **Files and validation.** `generic_ik.py`, `planner.py`, `collision.py` and `algorithm.py`. A benchmark of 3,500 five-sample chords from the recovered Stress 01 journal measured 3.24–3.28 s for the previous FK and 2.48–2.61 s for batch FK. Envelope construction measured 0.38 s before and 0.20–0.23 s after. TCPs, normals, sphere centers and radii matched bit for bit. The 35 selected general IK, material-index, golden alignment and terminal recovery tests passed with native dependencies.
- **Timed result.** With the same saved prefix and prepared archives, verification finished at 64.44 s versus 78.11 s. The common contour 455 checkpoint (41,722 commands and identical source-path digest) arrived at 559.08 s versus 595.73 s. The optimized trial continued to command 42,543 at the 600 s cutoff.
- **Limits.** Batched transforms still evaluate the original expressions for varying coordinates. The benefit depends on the machine, the amount of unchanged joint motion and the trace length. The benchmark verified saved partial paths. Whole-job certification needs a complete export and independent verification.

The [v28 change history](CORE_ALGORITHM_CHANGES_v28.md) covers golden geometric ordering and short-edge recovery.

## 2026-11-23.22 — Conserve sub-resolution mapped extrusion on each side of a height transition

- The connected-interval guard could still reject a short cluster around a real one-sided field height jump. It treated both sides as one interval, including expanded chart mappings for which the physical arc exceeded the transfer threshold even though each edge was too short to execute. Preparation also omitted the collapsed-path code from its geometry status event.
- The additional certificate only considers a cluster with two retained neighboring moves and exactly one zero-source, zero-motion, zero-filament step recording a height change. No other edge may have a zero source length with positive physical length or vice versa. For each side independently, both arcs must be at most `min(2 * old_bound, chord_tolerance / 4, position_tolerance / 4)`. Their measured arc minus chord must be at most one thousandth of that limit. Each side's heights must agree with its receiving edge at the seam within the same underside tolerance used in inverse mapping. The transfer on each side is capped by the same arc bound times the maximum of the nominal rate and the two surrounding extrusion densities. Both original physical-height values remain in the prepared paths, and each receiving move runs the existing motion, support, volume and collision checks independently.
- Affected files are `path_roundoff.py`, `planner.py` and `algorithm.py`. Prepared archives keep their original geometry and recovery digests. The ordinary transfer and all-path collapse guards keep their earlier bounds. This narrow fallback only applies to locally straight, explicitly marked interior transitions. The focused test and saved-archive preflight are recorded under the Stress 01 investigation.

## 2026-11-23.21 — Account for verified local chart contraction in roundoff handling

- The path roundoff guard used the same 10 pm ceiling in the deformed source chart and in physical part space. Stress 01 layer 96 stopped with `MAPPED_PATH_COLLAPSE` on a 13.56 pm source interval that maps to 9.32 pm next to a one-sided height change. The local stretch is approximately 0.6875. The underlying mapped path was prepared successfully.
- Physical mapped arc and filament-equivalent length keep the original bound. For an interior field interval with two retained neighbors, let `s` be the smaller of their positive mapped/source length ratios. If each suppressed edge satisfies `mapped_length >= s * source_length`, a contracting interval can use a source-chart bound of `min(physical_bound / s, chord_tolerance / 4, position_tolerance / 4)`. This still rejects zero-motion collapse of positive source length, missing neighbors, oversized mapped arcs and excess filament. The geometry and original one-sided height markers stay in the prepared paths. Transferred filament still uses fully checked receiving moves.
- Affected files are `path_roundoff.py`, `planner.py` and `algorithm.py`. A regression checks both conservative flow transfer and rejection when the contracted edge actually collapses. This changes execution bookkeeping only, so verified path archives keep their original geometry.

## 2026-11-23.20 — Make unique affine TCP solutions reproducible across recovery

- The affine continuation computed translation increments from the current translation coordinates, allowing accumulated floating-point rounding to change otherwise identical endpoints on recovery. It now fixes the certified affine coordinates at their configured home values when building the position response matrix. Each column measures `d(TCP − bedOrigin)/dq_i`. Bed rotation remains constant in those axes. A single SVD provides the pseudoinverse and numerical rank at threshold `1e-12` times the largest singular value. When the columns are independent, the planner solves the unique endpoint from the cached reference and the requested part point. Redundant or rank-deficient translation solutions retain least-change increments from the current joints.
- Affected files are `generic_ik.py` and `algorithm.py`. An interleaved recovery test had eleven commands differing by at most `8.89e-16` in joint and TCP coordinates despite equal command counts and exact path hashes. It now passes exact command equality. The fixed reference applies only to certified translations and keeps the existing limits, fidelity, sweep and support requirements.

## 2026-11-23.19 — Start tangent reacquisition from the last accepted posture

- After a curved contour had fallen back, each large enough tangent change used the ordinary arrival ranking. On a general machine that proceeded from upright proposals to broad numerical search even when the previous checked posture was a useful near seed. The contour retry now also tries the local declared-axis normal and tangent solve. The endpoint, contour winding lookahead and complete collision-checked arrival must all pass before this candidate takes precedence. All previous broad and free-heading alternatives remain in the search.
- Affected files are `planner.py` and `algorithm.py`. This addresses the largest arrival-search stack sample during later Stress 01 layers. The event now records the actual approach mode, which can still use free heading. Deposition must separately establish whether rotary tracking succeeds.

## 2026-11-23.18 — Reduce spatial index overhead in deposition checks

- Material contact now asks the existing R-tree for 16–64 identical query boxes per call when the installed index supports bulk intersections. Each result is still filtered against the frozen material prefix and actual parent bead ranges. The same capsule, plane and bridge calculations retain final authority. A scalar iterator handles small batches and installations without the bulk method.
- Collision forest candidate unions remain sorted once, with no sort on each individual ball query. The radii, block contents, pending-bead scan, modeled shapes, collision samples and final solid checks are unchanged. A trial that filtered individual query balls against each block was reverted after a saved-material benchmark showed extra overhead.
- Affected files are `support.py`, `collision.py` and `algorithm.py`. The exact candidate sets matched for all benchmark queries against 176,203 saved Stress 01 occupancy entries. Bulk R-tree lookup improved the 16- and 64-query cases and lost time at five queries. The benefit depends on the number, density and distribution of local bead candidates and the installed spatial library.

## 2026-11-23.17 — Differentiate proven axis transforms analytically

- Generic IK used finite differences around each varying axis value on every Jacobian evaluation. Expression analysis now identifies affine translation components and fixed rotation axes with affine angles. Translation derivatives are the component slopes. For a fixed axis `w` through `p` and angle slope `a` in radians per joint unit, the rotation derivative is `a [w]× R` and the translation derivative is `−a [w]× R p`. The ordered operation product uses the product rule. Component ancestry, axis order and forward-pose evaluation remain unchanged, and other expressions retain the bounded finite-difference derivative.
- Affected files are `generic_ik.py` and `algorithm.py`. An arbitrary coupled translation–rotation–translation fixture compares the exact derivative and original forward product with independent finite differences. The optimizer can follow a different numerical path with a more accurate Jacobian. Final joint, pose, swept collision and deposition checks continue to govern acceptance.

## 2026-11-23.16 — Propose direct field moves with the cheaper seeded orientation solve

- A failed local field move previously went directly to the general nonlinear seed pool. When the configured machine has independently certified affine translation axes, the planner now also tries the existing deterministic joint seeds with the declared transform graph's orientation Jacobian, followed by affine placement of the TCP. The endpoint position error must be at most `1e-7` mm, the ordinary angular limits apply, and requested rotary moves must actuate a rotary joint. The proposal pass has a one-second optional budget. Only directly interpolatable proposals reach the normal motion, collision, flow and material checks. The original nonlinear search remains for other topologies or failed proposals.
- Affected files are `kinematics.py`, `planner.py` and `algorithm.py`. Five recorded Stress 01 source edges each yielded four or five nominal endpoints in about 0.07–0.08 seconds for the seeded orientation solve alone. Actual accepted machine motion is measured by the rerun. Local orientation optimization can miss feasible pose families, and an endpoint does not establish a printable route.
- Recovery now avoids spawning the asynchronous shortcut discovery process that it would otherwise immediately shut down. The synchronous certificate reconstruction and recorded adoption order still drive recovery.

## 2026-11-23.15 — Remove hidden broad search from the local field pass

- The field planner called the ordinary IK wrapper for its local pass. A local miss silently ran the multistart solver before the planner could try nearby normal-only or already checked posture continuation. For general field deposition the local request now stays local. The same broad families still run afterward if the intervening local proposals fail their normal, interpolation, collision and deposited-material checks. Other IK callers keep their default expansion.
- Affected files are `planner.py` and `algorithm.py`. Sampling on Stress 01's 30th layer attributed more than four fifths of several ten-second windows to this automatic expansion. The later multistart step still has its original search budget, and a checked early proposal can use a different posture from the one the expanded search would have selected.

## 2026-11-23.14 — Keep one checked field adjustment across negligible normal drift

- Each scalar-height piece could repeat both eight-seed searches when the requested normal drifted upward slightly, even when the same affine pose was then accepted. The planner now remembers the last checked adjusted field posture and source normal within the current contour. It may try the same non-affine joint coordinates early when both source endpoints remain within one configured orientation tolerance of the anchor and the held error stays within the anchor's checked error plus that tolerance. The anchor changes only after an accepted motion changes the non-affine joints, enters a new normal cone, or starts a new contour. The existing one-third projection screen still applies. Direct tangent-following proposals are tested first and every selected move still needs ordinary collision, interpolation, normal, flow and material checks.
- Affected files are `planner.py` and `algorithm.py`. At Stress 01 contour 201, 14 successive sub-moves held identical rotary coordinates after generating 16 numerical candidates each. The actual normal-error change over those moves was less than 0.3°. This is a bounded local ordering change and can favor continuity over a remote pose within that cone.

## 2026-11-23.13 — Try nearby approach normals before exhaustive pose refinement

- Once nominal generic arrival candidates have failed, fast slicing can now try up to four near-normal endpoint groups from the existing tilt rings, within a two-second optional proposal budget. This applies to arrivals for deposition paths. The candidates keep the applicable tangent constraint and must pass endpoint and full route collision checks. The unrestricted pose search and longer numeric refinement remain available if these routes fail. Deposition still needs its own full physical evaluation.
- Affected files are `deposition_routes.py`, `planner.py` and `algorithm.py`. Stress 01 sampling showed repeated complete constrained and free-heading numerical fallback during arrival. Near-normal proposals can miss physical clearance or be bounded by the search budget.

## 2026-11-23.12 — Authenticate the worker's actual section inputs

- Geometry cache keys now include the selected field versus conventional classification and each sampled homogeneous region's ordered polygon bytes and layer certificate. The coordinator captures a copy of the representatives and computes the cache key when assigning the job. Later shortcut discovery on the owner thread therefore cannot change the key for geometry that the worker has already generated.
- Affected files are `prepared_cache.py`, `preparation.py` and `algorithm.py`. Existing keys are conservatively invalidated once. Motion and material checks continue to use the original planner rules.

## 2026-11-23.11 — Recover normal alignment progressively on short field edges

- An adjusted field path could hold the near-sideways posture from its previous segment because an exact replacement orientation could not follow the short interpolation path. If the held normal's forward projection falls below one third, the general field planner now defers that held pose and tests steps at 1/2, 1/4, 1/8 and 1/16 of the joint change toward a locally solved nominal endpoint. The certified affine translation re-places the tool tip with the current bounded source offset. The candidate must improve end-normal alignment, meet the nominal TCP tolerance and pass direct interpolation. The executed trace still undergoes the normal envelope, swept collision, volume and chronological material checks. A tangent-constrained path can use normal-only recovery only when the profile allows free-heading fallback.
- Affected files are `planner.py` and `algorithm.py`. The previous held posture and remote IK remain available if the progressive changes fail. Improving the end normal cannot undo already deposited material, and exported coverage still requires independent reconstruction.

## 2026-11-23.10 — Check arrival endpoints before winding lookahead

- Arrival search used to test upcoming rotary poses and could generate routes before rejecting collision at the destination. The planner now checks the configured machine and real deposited material at the arrival joint state with the same contact exception as travel sweeps. The exception applies to the nearest annotated endpoint only when the actual tool tip is within the machine's contact allowance. Sweeps use the exact commanded joint arrays at both ends and keep every interior sample. Survivors still require the original winding and route checks.
- Affected files are `collision.py`, `planner.py` and `algorithm.py`. A rejected destination cannot serve as the last pose of any of the sampled travel routes. A clear endpoint provides no evidence that the route or subsequent deposition is clear.

## 2026-11-23.09 — Prefer lower-deviation field fallback proposals

- Generic deposition fallback previously tried exactly sideways sampled orientations before the smaller angles in its full-sphere sequence. The sampled proposals now run in ascending angle from the mapped bead normal, with four azimuths at one, two and four orientation tolerances, clipped to 90°. Both exact side directions and the original full sphere remain in the search, alongside the existing earlier-bead contact and exact-normal roll proposals.
- The planner only prioritizes an already adjusted held posture when its alignment error has not increased and its forward projection satisfies `cos(error) >= 1/3`. At larger errors the existing 3× height ceiling cannot preserve nominal projected thickness. Such poses remain eligible through ordinary fallback and require the same collision, support and flow checks. No user limit changes.
- Affected files are `deposition_routes.py`, `planner.py` and `algorithm.py`. Stress 01's earlier partial journal recorded actual adjustments above 90°, including candidates selected immediately after the exact side directions were offered. Searching smaller tilts first can add work if only extreme poses have contact or collision clearance. Coverage still requires independent verification of the exported job.

## 2026-11-23.08 — Recover complete worker-prepared geometry

- Parallel worker archives were regenerated on every recovery. After a worker closes its complete path archive, the coordinator now records the geometry cache key and a SHA-256 file digest. Geometry-only recovery copies the archive only if both match and reads it through the existing path stream interface. The cache key covers mesh, attachment, skin context, settings and geometry source and dependency versions. It excludes the isolated machine motion code, which runs after geometry preparation.
- Affected files are `prepared_cache.py`, `preparation.py`, `planner.py` and `algorithm.py`. A separate parallel manifest prevents concurrent updates interfering with serial preflight. Ordinary path verification still compares the cumulative checkpoint digest, and new motion still goes through the full physical checks. Old archives without a manifest, incomplete archives and archives with changed keys are regenerated. Machine instruction speculation retains its independent validation.

## 2026-11-23.07 — Stop redundant IK refinement after the geometric target converges

- Generic numerical IK could reach the requested pose in 5–19 residual evaluations and still use all 80 evaluations on a redundant seed. With fast slicing enabled, a seed now proposes its first iterate whose maximum absolute weighted geometric residual is at most `4e-8`. This implies each position component differs by at most `4e-9` mm and each normal or tangent component by at most `4e-9` or `1e-8`, respectively. The final forward-pose fidelity, ranking, interpolation, collision and chronological material gates still apply. The forced numerical solver retains its complete optimization. Both rotary and free-heading searches can use that fallback if the first proposals are rejected and time remains.
- Generic arrivals can reuse an already tangent-aligned held affine endpoint if it reaches the geometric objective floor and passes the existing contour lookahead and travel sweep. Otherwise the original upright, multistart and routing candidates remain eligible.
- Affected files are `kinematics.py`, `planner.py` and `algorithm.py`. The recorded Stress 01 contour 34 residual trace contains seeds that first met `1e-8` component magnitude on evaluations 5–19 but spent the full budget. A fast endpoint can differ along a redundant joint family from the fully optimized endpoint. This shortcut can change machine motion, and the fully optimized fallback remains bounded.

## 2026-11-23.06 — Local field fallback and single-threaded forward-cone solves

- After local tangent-following proposals failed, field deposition generated broad tangent-constrained and free-heading endpoint sets before trying a nearby free-heading pose. With planar fallback enabled, it now checks a same-posture affine move or a local normal-only IK proposal after the direct rotary proposals. If the previous bead in this path already used an adjusted normal, the planner also tries holding that pose only when the endpoint normal error does not exceed the error at the current source-edge start. These proposals must pass the existing interpolation, joint-limit, geometric envelope, collision and chronological material checks. Broad search remains available if the local proposals fail. Successful normal-only fallback can give up tangent tracking sooner, and rotates naturally if the local solution requires joint motion.
- Each incident-normal linear program still maximizes the same strict hemisphere margin with the same constraints and solver. The four-variable problem requests one HiGHS thread so separate geometry workers do not each initialize a machine-wide scheduler. An internal solver error retries the default configuration. The normal cone and layer-order acceptance tests are unchanged.
- Affected files are `field_normals.py`, `planner.py` and `algorithm.py`. Benchmarks and the Stress 01 rerun are recorded under `artifacts/stress01-branch-investigation-20261123`. A local solution can still be physically obstructed or have an unsuitable normal envelope. The threading change relies on SciPy forwarding HiGHS options.

## 2026-11-23.05 — Stream branch layers and try shorter checked rotary moves

- The ordered planner waited for the entire parallel geometry archive before checking if an isolated motion candidate already existed. It now uses already published motion archives when available at entry and otherwise consumes finalized layer archives in order. The worker receives a per-chunk signal to skip or exit redundant speculative IK at its next checkpoint. Geometry preparation continues, explicit geometry preflight still waits, and worker candidates retain their existing material and collision revalidation.
- A local rotary IK solution on short mapped field edges can meet endpoint tolerances yet fail the joint-space interpolation check. Before broad searches, the general field planner now tries joint states at 75%, 50%, and 25% of the difference from the current posture to that local solution. It solves only independently certified affine translation coordinates to re-place the TCP, verifies the normal and tangent against the configured tolerance using full forward kinematics, rejects proposals without rotary motion, and requires the same part-space interpolation, swept collision and material support checks as any other deposition. Existing broader and degraded searches remain eligible.
- The lossless journal used to recompress and hash a repeated evaluation context on every solver residual. It now keys the in-memory lookup on the exact encoded context bytes and compresses only on a cache miss. The stored context payload and hash retain their original representation.
- Affected files are `planner.py`, `preparation.py`, `snapshot.py` and `algorithm.py`. Stress 01 profiling and targeted validation are recorded under `artifacts/stress01-branch-investigation-20261123`. The extra rotary proposals require a certified affine translation and may offer no solution near tight limits or obstructions. Layer streaming can still wait for the next unprepared layer.

## 2026-11-23.04 — Recover asynchronous section geometry and reduce journal latency

- Recovery used to install every recomputed constant-section certificate before the first path, even when the original planner discovered it partway through a layer. The representative polygon can change ordered path coordinates and the SHA-256 path digest. Recovery now starts those chunks without the certificate and installs the re-proved, layer-clipped certificate after fetching the same contour ordinal as the original run. New events store that ordinal. Legacy adoption events derive it from the preceding completed path in the same chunk. Saved block checks, the exact cumulative digest, real material reconstruction and all subsequent physical checks remain mandatory.
- The live writer used zlib-9 and tried LZMA-9 Extreme for every large event block and twice for large scientific arrays. It now writes the same lossless schema-4 event block with zlib-3 and picks the smaller zlib-3 array form with or without byte shuffling. Explicit archived snapshot compaction can still try LZMA for arrays. Readers continue to decode all previous codecs, and commit boundaries and solver detail are preserved.
- Affected files are `recovery.py`, `planner.py`, `snapshot.py` and `algorithm.py`. The Stress 01 investigation confirmed that the first 26 regenerated branch paths matched exactly while the cumulative digest failed at the recovery boundary. The reproduced run and targeted tests are recorded under `artifacts/stress01-branch-investigation-20261123`.
- Legacy adoption inference requires an adoption event and an ordered checkpoint stream. The cumulative digest still refuses changed or ambiguously reconstructed geometry. Live journals can occupy more disk space and still incur lossless encoding and SQLite commit time.

## 2026-11-22.97 — Shortcut control, committed preview and parallel insertion

- **Previous behavior.** The two overhanging-block runs `20261122T054838-b24d9ce8` and `20261122T054945-8232c3df` recorded `fast_slicing=true` and `false`, respectively. Both committed two affine instruction blocks on the root. The geometry layer-template cache honored the switch, while the homogeneous instruction eligibility predicate did not. Both branches produced `.snpaths` and `.snmotion` files. During insertion of chunk-002, `_shadow_support` passed an already-sectioned Shapely polygon to the mesh section routine, causing `AttributeError` after the arrival route was found. The affine shortcut's commit event also lacked the visual blocks expected by the display, and live updates waited for chunk completion to rebuild toolpaths.
- **Shortcut decision.** `InstructionShortcuts.eligible` requires `fast_slicing` before either proof can propose an instruction copy. Section version 3 prepares each requested section independently when the switch is off, leaving the ordinary per-run exact-height section cache in use. Versions 1 and 2 retain their recorded section representatives and path order for checkpoint hashes. Chunks with accepted saved shortcut intervals keep their original skippable path stream so recovery can reproduce the hash and restore the accepted commands. Geometry-only workers can take other eligible chunks when shortcut slicing is disabled.
- **Parallel decision.** The validation shadow shares the immutable section `section(bed_mesh, -10^-5 mm)` already computed by the live support model. It copies the accepted bead list and substrate references and builds its own three-dimensional index. The existing candidate arrival, joint-limit, TCP/normal, swept collision and chronological support checks govern insertion. A declined candidate continues through ordered machine planning using its prepared geometry. A Thick hook reproduction also exposed a spawn failure from serializing a cached native R-tree. Worker snapshots preserve the mesh vertex and face arrays and source metadata, and each process computes its local native indexes.
- **Filament balance.** The previously unconditional positive-flow rejection discarded any candidate containing unretraction. With configured retraction `r > 0`, validation starts at debt zero and accepts stationary `-r` only at zero debt and stationary `+r` only at debt `r`. Both change filament state without adding bead material. Deposition requires positive filament and bead height at zero debt. Travel and transforms must have zero filament flow.
- **Display.** The viewport indexes a committed recipe at its event position, marking extrusions as **Interpolated** when their recipe advances the layer index. Literal parallel and recovery blocks use their ordinary motion colors. The part and joint coordinates still come from the same translated recipe used for the printer program. A chunk completion marker no longer reindexes its last command. Live playback, portable replay and full-state replay use the commit position, and older block events can derive their displayed endpoint from the recipe.
- **Files.** `config.py`, `planner.py`, `preparation.py`, `instruction_shortcuts.py`, `affine_shortcut.py`, `isolated_motion.py`, `instruction_blocks.py`, `replay_view.py`, `rendering.py`, `snapshot.py`, `ui_data.py`, `gui.py`, and `algorithm.py` under `sn_slicer/`.
- **Validation.** Recovered the 3,291-command checkpoint from `20261122T054945-8232c3df` and exported the complete overhanging-block job. Fresh hollow and parallel runs on the recorded eight-axis profile inserted both worker programs with shortcut slicing on and off. The on run finished at 7,380 commands, including 4,080 validated worker commands. The off run finished at 9,538 commands with zero layer-template reuses and zero shortcut instructions. Independent saved-command support verification and a 0.16 mm volumetric reconstruction passed for both fresh runs, including both overhang cavities. The original cube replay displays 224 interpolated deposition segments at the shortcut commit. The 34 passing targeted regressions cover the same-model GUI checkbox workflow, live and saved replay indexing, shadow support, retraction balance and native cache transfer.
- **Model matrix.** The 32 example trials produced 24 complete jobs and eight Thick hook segment-time stops on the same target. The 15 numbered stress trials produced four geometry-preparation stops and eleven benchmark cutoffs. Stress 01 recovered its original checkpoint and advanced to a verified 22,867-command boundary. Per-case profiles, journals and results are under `artifacts/shortcut-parallel-validation-20261122`.
- **Scope.** Parallel insertion remains conditional on a ready isolated candidate and real-material validation. A geometry, support, collision, IK or bounded search failure retains its own diagnostic. The display retains the configured segment cap.

## Historical change log

The latest diagnostics are sourced solely from `Five Axis Slicer(8).zip`. It contains 376 entries all under `runs/`, **no `.py` source**. The modifiable source is the prior v14 assembly (`Five Axis Slicer(7).zip` + the delivered v13 and v14 replacement ZIPs). This source provenance is explicit because a run-only diagnostic archive cannot provide executable code. `main.ipynb` and `Old/` were not modified.

## v15: 2026-11-20 two-run root cause and corrections

- **Cube run:** `runs/20261120T040759-67ba5c54`. The cube's 8 axes have XYZ carriage translation, ABC bed rotation and two downstream arm rotations. Existing homogeneous classification recognized layers 3–16 and emitted 14 `layer_reuse` events, but 0 `instruction_shortcut` / `instruction_cycle` events. The old machine shortcut accepted exactly the 6-axis Cartesian case or the specialized 9-axis wrist; this machine has neither. The new exact topology certificate `certified_xyz_carriage_equivariance` recognizes the unchanged global XYZ carriage even with extra arm joints. Both the pre-attempt gate and the **actual `affine_shortcut.prove` gate** are changed: the proof's no-wrist previously rejected all eight-axis candidates at `held_translation_is_local_optimum`. The new sufficient certificate requires zero minimum geometric score, upright tool, and exact part/build-normal alignment. This still does NOT promise the entire block will pass material-sweep and support proofs for every geometry. No success is claimed without an end-to-end full-job run.
- **Stress 01:** `runs/20261120T035230-a16d9b27`. Chunk-001 completed at elapsed 1911.61 seconds; the main planner then appeared halted waiting for a full speculative isolated machine plan for chunk-002. Geometry preparation and machine planning had shared only the old `done` barrier, so a slow 8-axis branch IK search blocked consumption of already-finished `.snpaths` geometry. The new `geometry_done` IPC message is sent after the immutable prepared geometry closes, before the worker enters its speculative machine search. The coordinator publishes `results` and marks the chunk ready at that message. The ordered planner may immediately consume it; `motion_done` remains independently optional, with speculative search bounded to 180s per chunk, and unfinished speculation does not invalidate geometry.
- **Rotary fallback:** Stress run used `allow_planar_fallback=True`, and recorded 27 `fallback` events during the root circular contours, frequently followed within a second by `rotary_retry`. That log records approved free-heading routing; it is not a mathematical proof that another collision-free, supported rotary-only motion exists. The patch leaves the user-selected fallback policy and physical constraints intact rather than mislabeling a conventional move as rotary. An all-rotary guarantee remains unverified.
- **Isolated curved parent vs actual deposit:** a mathematically exact curved parent *mesh* does not imply a unique exact deposited-material shape for earlier toolpaths, nor does it guarantee a safe machine-state transition. A parallel programme is exact only under its initial occupancy and kinematic assumptions. The already existing per-program incorporation checks remain mandatory when those assumptions cannot be proven equivalent; the patch does not bypass nozzle/material checks based on a claim of absolute mathematical perfection.
- Regression: `tests/test_v15_parallel_geometry_shortcut.py` validates exact XYZ displacement and constant bed frame with randomly rotated additional arms, rejection of a non-affine carriage, and geometry-publication/proof-gate source invariants. 6/6 tests pass in the available lightweight environment. Full process / native collision execution is not established because `manifold3d`, `rtree`, `PySide6`, and `pyvista` are unavailable here.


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
