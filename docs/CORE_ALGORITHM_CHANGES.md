# Core algorithm changes

## 2026-11-26.125 — Filter candidate triangles during large horizontal section scans

The geometry support-order scan previously asked the native section routine to examine every triangle for every sampled layer. `sn_slicer/geometry.py` and `sn_slicer/chunks.py` now retain minimum and maximum triangle Z from one finite immutable mesh with at least 16,384 faces. At height `h` a candidate triangle must have `z_min − h ≤ t` and `z_max − h ≥ −t`, where `t` is the same native merge tolerance. The native section receives the corresponding vertex signed distances and ascending face IDs. Its coplanar and intersection cases, edge coordinates, contour reconstruction, open-contour failures and exact CAD branch are retained. The same overhang and parent-contact predicates still evaluate the result.

For 31 identical planes of the recorded 25,708-triangle source, median wall time changed from 210.07 ms to 158.95 ms including bound construction, or 147.6 to 195.0 sections/s. The 1,156- and 11,552-face experiments were slower, so the native scan remains in use at those sizes. The native section WKB fingerprints matched for all three domains. These are matched section times from five alternating repeats, independent of the journal and full-run profiles.

## 2026-11-26.124 — Reuse the accepted forward-normal solution

`sn_slicer/field.py` previously computed the constrained vertex normals for a candidate's section and parent checks, then repeated the same constrained solve to initialize inverse mapping. The accepted candidate now retains its cell-normal bytes, constrained vertex normals and statistics. The final mapping still performs its normal cell and unconstrained vertex checks. If the final cell normals have identical bytes, mapping uses the accepted solution. A missing or different input retains the original constrained solve.

Ten alternating paired repeats on each of two recorded accepted tetrahedral domains matched both the logged forward normals and the numerical statistics. The 1,983-cell case took 10.434 ms for the two solves and 5.526 ms after reuse, or 95.8 and 181.0 accepted setups/s. The 409-cell case took approximately 0.91 ms and 0.47 ms, or 1,100 and 2,120 setups/s. These are isolated accepted-candidate operations. Per-decline work, chart search extent and actual physical checks retain their prior behavior.

## 2026-11-26.123 — Separate later protrusions from a joined support core

Previous shared-continuation searches tried horizontal rejoins, complementary cells seeded from the lower attachment and whole fields. After the recorded four roots meet, their connected hub narrows normally. A separate 227.0189 mm² section then appears in a single 0.4 mm layer outside the true previous section and its overhang allowance. The new protrusion is connected to the source higher up. Its fitted region can consequently dominate a field built from the lower roots.

`sn_slicer/attachment_partition.py` now samples existing layer planes above the retained attachment. When one previous polygon precedes multiple polygons, a new proposal requires a component larger than the line-width-squared section allowance and disjoint from the previous polygon buffered by the layer interval times the configured overhang tangent plus 10 nm. The existing zero-skin lower slab and previous-footprint extrusion divide the closed solid. The proposed core retains all original support vertices within the existing stricter shared-face tolerance and requires real outward-opposing parent faces. Cut the deferred complement around its actual attachment centres on that core, using the same complementary halfspaces. Every retained piece must be a positive-volume solid with a physical interface. The combined sum is checked at the existing strict partition tolerance. Only numerical surface fragments below the established zero-volume threshold are omitted.

`sn_slicer/preparation.py` tries this candidate in a solid shared continuation, inside the established depth limit. Every protrusion carries a dependency on the core. All paths are still prepared before publication, and geometric, IK, swept collision, material, volume and protected golden-priority checks continue to apply. All previous candidates remain available after a bounded decline.

The recorded regression identifies the separated section and accepts an exact five-piece candidate. The attached core is 1,091.979464 mm³ and its four real-attachment protrusions conserve the remainder of the 3,936.242069 mm³ crown. Two focused tests passed on the recorded layout and the preserved complementary fallback. Chart preparation and actual model routing remain native trial gates.

## 2026-11-26.122 — Reuse native tetrahedral surface incidence

`sn_slicer/field.py` previously constructed another VTK volume grid and extracted and triangulated its boundary for every finite, nonfolding candidate that reached section-order checks. Within one chart and tessellation the linear tetrahedra have fixed connectivity. The candidate changes their vertex coordinates.

The first candidate still takes the native path. It records the native boundary triangle order, the original volume-vertex IDs and the native coordinate dtype only when gathering those IDs from the candidate reproduces the extracted coordinates exactly. Later candidates in that domain gather their own coordinates with those IDs and reuse a copy of the triangle array. A missing or unsupported index map retains the native path. Mesh processing, signed orientation correction, fold and normal checks, support order, real parent contact and all physical motion checks are unchanged.

An alternating paired benchmark used two recorded native Stress 03 tetrahedral domains. Twelve matched boundaries per sample produced identical processed vertex arrays, face arrays and volume values on both implementations. Median times for the 1,983-cell domain were 57.68 ms and 19.21 ms, or 208 and 625 boundaries/s. For 6,091 cells the medians were 119.47 ms and 64.57 ms, or 100 and 186 boundaries/s. This times the boundary operation after its first native extraction, independent of end-to-end loop and worker time. Two prechecked ray shortcuts and the sparse repair experiments were discarded after their matched measurements.

## 2026-11-26.121 — Try complementary charts within a shared attachment

The higher rejoin proposal for the recorded shared continuation still encountered a native meshing limit. Its deeper geometry search had only another rejoin and an undivided field available, even when the connected crown could be cut into complementary pieces that each touch the previously certified lower branches.

`sn_slicer/preparation.py` now tries the first volume-preserving complementary layout inside an eligible solid shared continuation, after its available rejoin proposals and before its whole-field search. The new candidate uses the same exact solid partition, real parent face attachments and volume thresholds as existing complementary layouts. Descendants of this candidate get their normal single-chart search. Every piece must pass geometry before physical paths become available, and the roots remain prerequisites for its chronological material and motion checks. The prior whole-field fallback remains reachable after a recoverable rejection.

`sn_slicer/path_arrival.py` additionally requires two coordinates in every closure array and caps the scale-relative roundoff allowance at the existing 10 nm path resolution. This prevents an empty inverse map or a large-coordinate gap from being treated as a closed wall. The conservative first-edge retry and original geometric ranking remain in place.

Validation uses the exact recorded multi-root source, its higher dependent crown, and a dispatch test with the recorded native failure type. The native chart and physical routing outcomes remain separate from these regressions. Neither a native resource limit nor the absence of a certified layout determines machine printability.

## 2026-11-26.120 — Higher shared attachment cuts

The first certified rejoining cut previously determined where a multi-root region handed off to its common continuation. A large continuation could exhaust its charts after the roots had already consumed several minutes of preparation. The recorded nested continuation declined on section support and substrate order, and the following partition ran for hours without a new instruction.

`sn_slicer/attachment_partition.py` now proposes a higher cut above that first certified height. The upper bracket is the source maximum Z minus two layer heights. The search tests each midpoint with the original double-precision solid and accepts it into the bracket only when it preserves at least the current root count, a smaller nonzero continuation count, the minimum piece volume, the exact partition volume tolerance, and positive-area attachments for every root. It terminates when the bracket is at most one layer thick. This bracket is a bounded search heuristic because root connectivity can vary nonmonotonically. The first certified cut remains available.

`sn_slicer/preparation.py` evaluates the higher layout's dependent geometry first, using the certified lower solid as its parent. It retains archives in physical dependency order and publishes them only after all geometry passes. The lower cut, whole-domain field and legacy layouts remain available after advisory decline. Deposition, reach, collision and actual chronological support continue through the existing planner. The kinematic and golden ranking math is retained.

Validation uses the recorded multi-root solid, the native volume and attachment witnesses, and existing partition fallback tests. Full native run outcomes and timings are tracked in the investigation artifacts. The higher cut can still fail geometric or physical checks.

## 2026-11-26.119 — Retain checked seam options after a first-edge routing failure

- **Previous behavior.** The `.116` Stress 04 continuation generated geometry for `chunk-003`, accepted additional deposition, and then stopped at layer 3, contour 18, point 1 after command 27,217. Endpoint attempts collided with earlier deposited material. The new contour had committed travel but no extrusion. The existing alternate-seam dispatcher ran only for an arrival error with no appended instructions. It also compared closing vertices by exact equality and treated this loop, whose mapped closure residual was 4.44 × 10⁻¹⁶ mm, as open.
- **Decisions.** Treat positional components of a generated wall loop as closed within eight floating-point epsilons at their coordinate scale. Require the existing exact equality of closing normals, volume scales and physical layer scales. Try alternate existing seams after a bounded first-edge route or supported-motion failure only while the contour has emitted no material. Keep already-checked travel in the journal and reapproach from the actual joint pose. Continue to apply all support, collision, limits and interpolation predicates. Preserve the nested failure context without classifying a declined speculative seam as fatal. A partially deposited contour retains its current source order.
- **Files and validation.** `audit.py`, `path_arrival.py` and `algorithm.py`. Permanent example checks use the actual nearly closed loop, with recorded travel and blocked-edge evidence. Targeted native replays use the verified whole-contour boundary at command 27,212 and exact recorded material pages. This distinguishes seam dispatch from actual continuation.
- **Limits.** The alternate search remains finite and only uses the existing reversible paths and eligible seams. Some failures can require a different certified geometry or earlier deposition order.

## 2026-11-26.118 — Schedule field preparation beside the resumed owner

- **Previous behavior.** A constant source section reserved the live cursor even for a field domain that cannot use the conventional instruction shortcut. In the `.116` Stress 03 trial the owner alone prepared the main branch because its undeformed mesh contains a 3.705 mm constant-section band. The only assigned worker prepared the conventional cap.
- **Decision.** Reserve the live cursor for section reuse only when that exact path stream supports it under the active built-in conventional strategy and format. A field domain can use certified read-only preparation workers even when its original mesh has constant sections. Preserve the live cursor for saved block and adoption replay, along with all existing dependencies, digests and physical checks.
- **Files and validation.** `preparation.py` and `algorithm.py`. Replay the recorded field-domain eligibility and verify that the actual conventional block case still reserves its live stream. Owner and worker wall times remain separate.

## 2026-11-26.117 — Reverted experiment in local field posture order

- The trial attempted to prioritize a free-heading endpoint with a strictly better local golden tuple than all directly usable rotary candidates. Across the same 645 chronological extrusion endpoints, `.116` had better golden geometry at 316 points, the experiment at 71 points, and 258 tied. Retractions increased from 19 to 20, and quality-fallback moves from 36 to 78. The experiment was reverted before `.118`. The two exact command sets and separate timing profiles are in `artifacts/stress03-04-investigation-20261126/matched-root-*`.
## 2026-11-26.116 — Recover the shared continuation and try separated transverse roots earlier

- **Previous behavior.** In the `.111` Stress 03 continuation all four lower branch path archives succeeded, but `chunk-002-chart-05` failed its bounded chart search at 1,406 seconds. This rejected the single staged layout. In Stress 04, the `.113` continuation completed the inexpensive chart pass but made no deposition progress during the deferred dense retry. The solid lower attachment already had independently certified smaller complementary layouts available.
- **Decisions.** Mark the shared upper continuation with its exact lower-root prerequisites. While preparing it, permit one additional certified rejoining split within the configured chunk depth. Use the immediately preceding closed lower solid as the upper substrate and keep atomic publication. Give the first certified complementary layout of a solid transverse attachment one early trial, before whole-domain search. Keep the original whole domain and other layout alternatives after a bounded early decline. Report the layout and failing piece, and key staged archives separately from nonrecursive probes.
- **Files and validation.** `attachment_partition.py`, `preparation.py` and `algorithm.py`. Native source tests check both split levels and the exact actual transverse candidates. The historical job prefix is verified before routing any new path. Candidate geometry and checked path/filament output are reported independently.
- **Limits.** A crown or attachment may still exhaust the chart search. Case-specific dimensions are witnesses in tests and do not select production branches or motion policies.

## 2026-11-26.115 — Retain layout recovery after an oblique terminal cut

- **Previous behavior.** The solid remaining below a transverse terminal prism retains the original model for conventional skin sampling. Merely retaining that context disabled the fallback layout search. With the real Stress 04 stem, the first two independently certified complementary layouts conserve its volume and keep positive-area contact to its real parent. The path dispatcher could never try them after a chart failure.
- **Decision.** Allow existing complementary-layout recovery for a solid with skin context and no staged internal first/last layer. The existing guard still applies to hollow sources and staged internal skin boundaries. Each eligible partition retains the same positive-volume, real-parent, closed-contour, material support and motion checks.
- **Files and validation.** `preparation.py` and `algorithm.py`. The regression exercises the production dispatcher on the recorded source partition, with a forced bounded chart failure to isolate handoff from geometry selection. Layout acceptance and physical routing are verified separately.
- **Limits.** Enabling a fallback candidate does not guarantee that its geometry or machine motion passes. The new path remains subject to the existing finite layout and meshing searches.

## 2026-11-26.114 — Try certified rejoining geometry earlier

- **Previous behavior.** The `.111` Stress 03 continuation spent about 429 seconds on whole-domain field alternatives before trying the four real branch roots and shared continuation. The first three branch archives were complete at about 562, 687 and 827 seconds after start. Inverse mapping also solved the same accepted cell gradient at every sampled point, although `LayerSpacing` already stored it.
- **Decisions.** For a solid, eligible attachment, try the one certified rejoining layout before whole-domain field search. Use the same exact split, volume and contact checks and require all charts to finish before publishing their path stream. A bounded layout failure records its original piece and code, then falls through to the whole chart and the remaining layout proposals. Hollow input still creates and verifies its original shell before partitioning. At a mapped point use the previously computed `J⁻ᵀ(0,0,1)` for the local positive-height check; the exact connected preceding-layer height and every mapped sample remain mandatory.
- **Files and validation.** `attachment_partition.py`, `field_layouts.py`, `preparation.py`, `field.py` and `algorithm.py`. Compare the same saved Stress 03 boundary against `.111` and report per-piece completion separately from routed deposition. The earlier layout ordering has no effect on machine scoring or the resume digest.
- **Limits.** A rejoining layout whose shared continuation cannot be prepared still needs fallback search. Successful geometry does not establish that a move will pass physical validation.

## 2026-11-26.113 — Accelerate exact parent witnesses and check cheaper charts first

- **Previous behavior.** Stress 04 field workers spent tens of seconds on repeated parent-section checks and then much longer in dense geodesic tetrahedron repair. In the `.112` continuation one worker accumulated 331 seconds in repair by 377 seconds wall. A single failed joint solve occupied about 127 seconds before the next chart could be considered. The parent-section code queried the native tessellation R-tree separately at every sample and reduced tetrahedron AABBs in Python.
- **Mathematics and decisions.** Form all native tetrahedron AABBs by array reductions and keep the same ordered R-tree construction. Query the same point boxes in groups of 16, preserving every barycentric test and the original single-query tie winner. Batch the inverse affine evaluation and retain the old sequential contact and layer-spacing checks. Within an exact ray, compute hit barycentric coordinates only for `t` in its existing admissible length interval. During the first round of an attached chart search, defer a geodesic repair if its dense Jacobian exceeds `250,000` scalar entries (`3 × displaced vertices × affected cells`). Small disconnected solves and all other chart/geometry candidates remain available. Revisit every deferred frame with the full repair if the first round finds none, retaining the shared meshing budget and all field and physical gates.
- **Files and validation.** `field_spacing.py`, `field_substrate.py`, `deformation.py`, `field.py`, `field_charts.py` and `algorithm.py`. Recorded parent-section workloads run through the production witness. Retain the sample order, connected in-solid ray interval, exact travel along the normal, actual parent triangles, and recorded failures. Compare timing and witness identities in `artifacts/stress03-04-investigation-20261126/`.
- **Limits.** The field search may choose a different valid chart when a cheaper one succeeds first. Exhausting both passes can require recomputing cheaper candidates and retains the expense of the full solves. The change provides no new claim about reach or support beyond the accepted checks.

## 2026-11-26.112 — Preserve section adoption at resumed path boundaries

- **Previous behavior.** Once the `.110` geometry proof enabled workers, the `.111` Stress 04 continuation prepared historical chunks on immutable worker copies. The recorded owner had installed a different section representative at contour 10 of `chunk-001`. The immutable archive missed that state transition, so the legitimate digest check stopped at command 26,954 with `RESUME_GEOMETRY_MISMATCH`. Stress 03 also selected only one eligible worker during replay because an unchanged cap could use a live section cursor. The old minimum of two made that remaining field run on the owner.
- **Decisions.** For any chunk with a saved instruction block or shortcut adoption, reproduce its paths on the live owner cursor and apply the saved events at their original contours. Let certified workers prepare the other chunks. A single worker is sufficient when the owner consumes geometry as a stream. Keep the old minimum when the caller waits to obtain only a completed geometry set. The same digest, prefix restoration, geometry, collision and chronological support checks remain mandatory.
- **Files and validation.** `planner.py`, `preparation.py` and `algorithm.py`. The actual Stress 04 schedule and decisions reach the original hash before restoring material. Tests and reports distinguish the `.111` safe digest rejection from physical planning and verify concurrent preparation for the remaining work.
- **Limits.** A changed mesh, schedule, or path still fails the exact saved-prefix verification. Such a change requires an earlier compatible boundary or a fresh job.

## 2026-11-26.111 — Retain branch roots and terminal geometry in coherent regions

- **Previous behavior.** A branch that left a common parent and rejoined further up could reach attachment fallback as one large field. Root-distance cuts could divide the upper junction and combine a sweeping branch with parts of the crown. Terminal piece selection only probed the six directions of the existing attachment frame. A true rectangular tip rotated slightly relative to that frame could never satisfy the constant-section proof. The section budget also counted vertex planes even when a nonvertical side already disproved those intervals.
- **Mathematics and decisions.** For a rejoining layout, use a complementary native split with normal `+Z` in the attachment frame. Probe three heights between the highest parent contact plus two layers and the top minus two layers. Require multiple individually parent-rooted lower solids, fewer upper solids, constructive volume conservation, positive-area cut interfaces, and upper attachments to the exact lower solid. Prepare all pieces atomically and use the existing source-to-part transforms and ordered physical routing. Retain the other bounded layout proposals. For terminal pieces, also try area-ranked outward face normals at extreme support planes of the source. Certify all the same section, contact, cavity, volume and faceted-contour conditions. Count active triangles on the original strict Z interval using sorted start/end arrays. Only intervals with at least one side and zero disqualifying faces need section construction. The budget counts these eligible intervals. Boundary/outline/hidden-shelf tests and tolerances are unchanged.
- **Files and validation.** `attachment_partition.py`, `field_layouts.py`, `homogeneity.py`, `core_staging.py`, `subdomain_split.py` and `algorithm.py`. Native recorded-source probes produce four parent-rooted lower branches and one common continuation in Stress 03, and four 109.2 mm³ flat-sided terminal prisms in Stress 04. Each is a geometry witness. Record native path preparation, matched section timing and full machine results separately in the investigation directory.
- **Limits.** Rejoining and tip certificates do not establish that a region can be sliced through every layer or that printer motions can reach it. The structured layout currently follows exhaustion of the whole-domain geometry search. Alternatives are bounded by proposal count. Earlier paths are checked at their saved boundaries when the geometry changes.

## 2026-11-26.110 — Certify shared chunk interfaces on the original solids

- **Previous behavior.** Independent chunk certification simplified the two inputs and their intersection. A zero-volume shared interface in the recorded Stress 04 partition (`20261126T071414-99562a51`, revision `.108`) became an inverted, closed surface reporting −0.0320337873 mm³ after simplification. The absolute-volume test declined all workers. The run routed through command 26,954 and then prepared the next field serially for about 674 seconds before cancellation. Stress 03 (`20261126T071407-5477c8e6`, `.108`) waited on the field worker for `chunk-002` after command 15,275. Its `chunk-003` preparation and isolated motion completed, but its order dependency required `chunk-002` first.
- **Mathematics and decisions.** Measure `abs(volume(A ∩ B))` using the original double-precision closed solids before simplification. Reuse each native solid within a single proof. Keep the same overlap threshold and all existing volume, attachment and ordering checks. Record the pairs responsible for an overlap rejection. In tetrahedron repair, cache edges `E = [p₁ − p₀, p₂ − p₀, p₃ − p₀]` only when the residual and Jacobian receive the same displacement vector. Their determinant margin, cofactor derivatives, solve options and validation are unchanged.
- **Files and validation.** `preparation.py`, `solid_boolean.py`, `deformation.py`, `chunks.py`, `field.py`, `field_normals.py`, `field_substrate.py` and `algorithm.py`. Measure owner waits separately from worker time, and itemize field inspection, normal, gradient-fit, untangling and parent-section costs. The exact 13-chunk partition from the recorded journal supplies a native regression, paired with a positive-volume overlap control. Trial inputs, matched timing and production profiles are filed under `artifacts/stress03-04-investigation-20261126/`.
- **Limits.** Correcting the geometry certification allows concurrent preparation. The next attachment still needs to produce a valid chart and pass IK, collision, support, source fidelity and extrusion checks against chronological material. Cancellation during field preparation does not identify a physically infeasible part.

## 2026-11-25.90 — Separate local repair solves by active tetrahedra

- **Previous behavior.** Several long Stress 04 and 05 geodesic trials used a single dense nonlinear solve when currently valid tetrahedra connected otherwise independent folded regions. The v89 experimental signed box bound found no provably impossible cell across 15 archived Stress 04 proposals and added a median 74 ms per proposal. It was removed.
- **Mathematics and decisions.** The objective `0.5*Σ‖δᵢ‖²` and coordinate bounds separate across disjoint vertex sets. In each reduced-constraint pass, connect two movable vertices only if they share a currently enforced tetrahedron. Minimize within each resulting group, give unused vertices zero displacement, then evaluate the determinant margin of every incident tetrahedron. Any violation joins the next active set and can merge the groups. Preserve the original full solve from zero if the reduced process fails. Fixed contacts and downstream field and physical checks retain their criteria.
- **Files and validation.** `deformation.py`, `algorithm.py` and the local repair regressions. A bridging-cell regression checks the previously omitted connection after the split solve. In the 15 saved Stress 04 cases, initial active groups contained at most 19 moving vertices, compared with up to 137 when using all incident cells. Two full repair comparisons on saved proposals took 105.57→75.75 ms and 69.64→62.81 ms. Both met the unchanged movement, determinant and substrate limits and kept fixed vertices bit-identical. The targeted suite passed 39 tests. No full slicing trial used this revision.
- **Limits.** Groups that share active vertices still use the dense solver. Numerically valid local minima may differ from a single dense reduced solve and are checked against all original margins.

## 2026-11-25.88 — Search another start on a closed contour

- **Previous behavior.** At Stress 02 contour 379, every tried arrival at the original wall start hit earlier material before route search. The wall's 10 source edges and all 24 sampled edges form an exactly closed cycle.
- **Decisions.** After an arrival failure with no committed instruction, try a bounded set of exact existing source vertices around the same oriented cycle. Require closure of positions, normals, scales and height. Rotate every edge and its associated flow together, retaining a single closing duplicate and skipping ambiguous height-transition vertices. Use the existing independent arrival, golden pose, support, collision and deposition checks. Never retry another seam once movement has been committed. Preserve the original prepared contour digest for checkpoint verification.
- **Files and validation.** `deposition_routes.py`, `planner.py`, `algorithm.py` and closed-contour regressions. The continuation uses the identical prepared Stress 02 path archive and its 60,084-command verified boundary.
- **Limits.** Alternate starts are finite and restricted to closed non-arc walls. A clear arrival alone does not establish a valid full revolution.

## 2026-11-25.87 — Preserve native worker exit evidence

- **Previous behavior.** A Stress 03 worker pipe ended on Windows during the first chart. `poll()` raised `BrokenPipeError`, outside the existing EOF handling, so the run recorded only a generic parallel-preparation failure.
- **Decisions.** Use the same typed `CHUNK_WORKER_EXIT` for an ended pipe during polling, receiving or final status checks. Wait briefly for the exit code to become available and report the actual chunk, PID and code. Keep incomplete worker output uncommitted. The trial harness records fatal traces in workers and removes the recurring diagnostic stack dumps after one was truncated at this stop.
- **Files and validation.** `preparation.py`, `algorithm.py` and the trial harness. Restart Stress 03 with the same source and the prepared shell recovery under frozen workers.
- **Limits.** An ended pipe does not identify the cause of the process exit. A relaunch is needed to distinguish the diagnostic sampler, native failure and transient termination.

## 2026-11-25.86 — Reject separated beads before clipping support polygons

- **Previous behavior.** A failed analytic nearest-point witness caused the support checker to clip every eligible bead in the R-tree box. The box can include material whose actual capsule cannot reach the finite support region.
- **Decisions and mathematics.** The half-width of a bead capsule along unit direction `u` is `a|u₀| + r√(u₀²+u₁²) + h|u₂|` in bead coordinates. Check interval overlap along the build normal and separation along the lateral direction from the probe to each bead center. Round the broad-phase bound outward. A separated capsule cannot contain a point in the finite slab/radius; all remaining beads use the existing clipped-box and inscribed-capsule checks. Earlier-material limits, anchors and existing analytic contacts are unchanged.
- **Files and validation.** `support.py`, `algorithm.py` and deposited-support regressions. The bounded comparison checks both centered/tilted beads and near-boundary witnesses against the original clip results.
- **Limits.** The projection is a necessary condition only. It supplies no support certificate. A crowded neighborhood that intersects both bounds still uses the original narrow phase.

## 2026-11-25.85 — Check tilted contacts on the real parent before discarding a chart

- **Previous behavior.** Stress 03 conserved its shell in two attached layouts. Both first pieces exhausted the chart search. Normal-coherent candidates frequently lacked contact along their nominal field normal, although the motion planner can try other directions. A 112-proposal first-plane phase probe and a separate core-cut probe did not recover the first piece.
- **Decisions and mathematics.** When ordinary proposals of a frame fail, revisit up to three noninverting, coherent candidates with recorded missing parent contacts. For a mapped top `P`, reference direction `n` and height `h`, intersect actual parent triangles with the planes through `P ± h n`. For an intersection point `S`, test the proposed direction `(P − S)/|P − S|` using the existing bounded physical height law `h * min(3, 1/|cos θ|)` and contact tolerance. Keep exact target positions and require every sampled layer-order witness. Both sides remain admissible. Normal, joint, motion, collision, chronological support and flow remain independently checked by the planner.
- **Files and validation.** `field.py`, `field_substrate.py`, `algorithm.py` and measured-parent witness regressions. Stress 03 reruns from its verified parent boundary with the unchanged model and shell settings.
- **Limits.** A triangle contact is a geometry proposal, not evidence of an executable posture or deposited material. The search is bounded to three field candidates and up to 64 faces per plane.

## 2026-11-25.84 — Retain a real move when a tiny interval has a resolvable chord

- **Previous behavior.** Stress 02 validated contour 310 and reached 55,648 committed commands. Contour 343 had a second height-jump interval whose right side carried more filament than the adjacent-move transfer could justify. Eight individually sub-resolution edges formed a `1.059×10⁻⁸ mm` chord on the same side of the marker.
- **Decisions and mathematics.** When the original roundoff check fails, retain a same-side chord at or above motion resolution only if both original arcs are within two steps, both polylines progress forward with bounded lateral error, and the height and underside remain within their existing bounds. Keep the explicit zero-length height jump. Sum the exact original base amounts and Jacobian-corrected filament for the receiving chord. Run the ordinary roundoff check again, then normal source, physical support, collision and extrusion validation. The archived path and its hash remain unchanged.
- **Files and validation.** `path_roundoff.py`, `planner.py`, `algorithm.py` and field roundoff regressions. Reproduce the failing contour on its recorded geometry and continue the ordinary planner from 55,648 commands.
- **Limits.** This presents a real move to validate. A zero-length chord, a retrace, an excessive deviation or a physically invalid deposition still stops planning.

## 2026-11-25.83 — Store predecessors instead of complete attached-field routes

- **Previous behavior.** Attached fields retained a separate complete route from the support set to every tetrahedron. The saved 33,065-cell Stress 03 graph held 4,780,552 route entries.
- **Decisions and mathematics.** Connect an artificial root to every support cell with a zero-cost edge, in the previous seed order. Use the first shortest-path predecessor under the same weights and tie traversal. Walk at most three links for the usual alignment target, visiting the same nearer and then earlier ancestors if needed. Reconstruct a full route only for an unresolved-direction diagnostic. The radial notebook-derived field still receives its complete path lists.
- **Files and validation.** `field_operators.py`, `field.py`, `algorithm.py` and operator tests. On the archived Stress 03 domain, all distances and predecessor choices matched. NetworkX predecessor lists held 33,867 entries, and the resulting search used 0.189 seconds versus 0.447 seconds in the archived-input measurement.
- **Limits.** This reduces route allocation only. It does not change the rotation target or make an unresolved attachment valid.

## 2026-11-25.82 — Grow the local repair constraints only when required

- **Previous behavior.** The first Stress 05 attachment piece was still preparing at the 30-minute cap. Several bounded geodesic repairs on about 3,300 tetrahedra spent 40 to 262 seconds each. Dense repair sent every incident-cell determinant to SLSQP.
- **Decisions and mathematics.** For a large incident set, start with the cells whose determinant ratio is at or below `0.051`. Minimize the same squared correction over the same box. Evaluate the resulting coordinates against every incident determinant. Add every newly violated row and repeat up to three times, falling back to the original full solve when the reduced set fails or grows large. Validate the full determinant set again before returning a repair. Whole-field geometry checks remain independent.
- **Files and validation.** `deformation.py`, `algorithm.py` and local repair regressions. Tests check that a smaller system cannot accept a newly inverted neighbor. Compare the same archived Stress 04 proposals and rerun Stress 05 from its committed root boundary.
- **Limits.** Dense, tightly coupled repairs can still require the original work. The reduced search can choose slightly different numerically feasible coordinates.

## 2026-11-25.81 — Conserve sub-resolution filament along a checked shallow bend

- **Previous behavior.** Stress 02 reached 51,625 committed instructions and then failed at contour 310. A roughly `1.8×10⁻⁸ mm` mapped interval crossed a cell face immediately before an explicit height jump. The relative arc-minus-chord test rejected it even though its measured lateral deviation was `1.51×10⁻⁹ mm`.
- **Decisions and mathematics.** Keep the existing two-resolution-step bounds on the arc and amount transferred on each side of the height marker. If the earlier straightness check fails, evaluate projection of the prepared vertices onto their source and mapped chords. Require forward progress up to numerical roundoff and a maximum lateral deviation of one quarter of the existing numerical position bound in both coordinates. Also bound the actual underside movement `P − h n` against the same-side retained boundary. Conserve all filament in the adjacent checked moves. Height markers, source-path digest, current collision, nozzle and material validation remain in force.
- **Files and validation.** `path_roundoff.py`, `planner.py`, `algorithm.py` and `tests/test_degenerate_paths.py`. The recorded wall contour retained exactly `1.417299204328978 mm` total filament in the certificate replay. The frozen-geometry continuation validated contour 310 with the ordinary motion checks and reached subsequent contours.
- **Limits.** Applies only to the existing explicit one-sided height fallback within its absolute positional and flow caps. Real collapse, backtracking, large normal/height changes and excessive flow still fail.

## 2026-11-25.80 — Reuse source-space layer-spacing geometry within a chart

- **Previous behavior.** Every parent-support candidate rebuilt the exact same source-space R-tree, original per-cell inverses and bound extents. It also inverted the new edges and solved the same build gradients a second time.
- **Decisions and mathematics.** Reuse original tetrahedron bases, inverse original edges, spatial index and diameter only within one immutable source chart. Reuse `inverse(E_new)` and the solution of `Jᵀ g = e_z` from that candidate's existing normal calculation. Give every deformation its own warped coordinate and height cache, and continue constructing its own warped-cell point query. All signed-cell, connected-ray, contact and physical checks use the same equations.
- **Files and validation.** `field_spacing.py`, `field_substrate.py`, `field.py`, `algorithm.py` and spacing tests. Fresh and shared domains preserve independent height caches. Twenty axial proposals of an archived 9,386-cell Stress 04 domain with 480 spacing queries took 2.804 versus 0.509 seconds, with bit-identical heights.
- **Limits.** A new frame or tetrahedral domain builds a new spatial index. This removes repeated preprocessing and leaves actual parent contact and machine reachability unchanged.

## 2026-11-25.79 — Try a second complete layout after a piece cannot prepare

- **Previous behavior.** Stress 03 constructed a 74.32 mm³ cavity and eight volume-preserving attached pieces. The first piece exhausted its checked chart options, which stopped the entire partition despite other physically rooted allocations.
- **Decisions.** Yield complete complementary layouts in deterministic order. If one of the first layout's pieces reaches a bounded geometry failure, try one other independently checked layout. Retain the piece, failure code and chart attempts. Give each layout its own durable piece archives. Publish no paths from either layout until every one of its pieces has completed preparation. Preserve cancellation and all downstream physical gates.
- **Files and validation.** `attachment_partition.py`, `preparation.py`, `algorithm.py` and attachment regressions. A failed first layout leaves its archive untouched and the second layout can publish only its own complete paths. Stress 03 reruns from its verified source checkpoint.
- **Limits.** At most two layouts can consume full geometry preparation in one pass. A validated layout does not establish motion, collision clearance, deposited-material contact or completion.

## 2026-11-25.78 — Avoid an occupancy copy when there is only one front

- **Previous behavior.** A single available layer still copied all deposited material and added a hypothetical layer. With no sibling witnesses, none of that data could affect its score.
- **Decisions.** Return the same zero access-loss, uncertainty, margin and relative-front components for a lone ready front. Keep its actual layer and chunk ordering. Multi-front access forecasting and all subsequent collision, material and motion checks remain unchanged. Record the start of each uncached attachment piece and retain a missing cavity witness as a typed bounded geometry error in optional lookahead.
- **Files and validation.** `layer_schedule.py`, `preparation.py`, `audit.py`, `algorithm.py` and scheduler regressions. The single-front regression gets the same score without constructing a hypothetical world.
- **Limits.** The shortcut applies only when no competing geometry is available. It does not certify access to a sibling whose geometry failed.

## 2026-11-25.77 — Preserve enclosed voids through cuts and native meshing

- **Previous behavior.** The first Stress 04 shell partition split a closed inward-facing surface out as a disconnected object, and two other cut components had no attachment to the real parent. A native probe of an enclosed 936 mm³ shell returned 1,000 mm³ of tetrahedra because the cavity had no hole witness.
- **Decisions.** Keep each inward-oriented, closed surface with the smallest enclosing outward solid. Check the resulting solid and total volume. If the primary complementary allocation has unrooted pieces, try up to eight pairs of the measured contact centers, in descending separation, and cut the entire source again for each pair. Require actual positive-area parent contact on every retained material solid. For every enclosed void, find a finite point inside its flipped shell and outside the full material, with positive boundary clearance. Transform that witness with the facets into TetGen's native normalized coordinates and mark it as a hole. Rank and enclosed-volume checks remain mandatory.
- **Files and validation.** `attachment_partition.py`, `meshing.py`, `meshing_worker.py`, `algorithm.py` and geometric/native regressions. The archived Stress 04 shell had a two-center partition with two real attachments and `2.3×10⁻¹³ mm³` volume difference. The native regression checks the 4 mm cube cavity inside the 10 mm source cube.
- **Limits.** A shape can still need a partition outside this bounded search. A void without a verified interior point does not produce a filled approximation.

## 2026-11-25.76 — Form a bounded whole-source cavity before chart allocation

- **Previous behavior.** An attachment with a genuine hollow cavity could not use chart allocation. Hollowing each piece would reinterpret artificial cut faces as exterior material. The Stress 03 geometry probe retained a continuous cavity and produced eight parent-rooted chart pieces.
- **Decisions and mathematics.** After the existing whole-chart search fails and the sampled reference has a cavity, form `cavity = source ⊖ K`, where `K` is a prism of half-height equal to the configured cap thickness. Its regular lateral polygon circumscribes the disk of the configured wall thickness and exceeds that radius by at most the chord tolerance. The material is `source − cavity`, computed on the complete original source frame before cutting the complementary regions. Require a positive cavity, watertight material, unchanged bounds and consistent source/cavity/material volumes. Keep the saved hollow width and fill and do no second shell subtraction inside the pieces. Run native erosion in an isolated process with the configured native time bound.
- **Files and validation.** `hollow_solid.py`, `preparation.py`, `algorithm.py` and hollow attachment tests. The initial eight-sided geometry probe produced a 59.76 mm³ Stress 03 cavity and 2.84 mm³ Stress 04 cavity. The production kernel selects the side count from the configured precision. Prepared geometry still has to pass parent-contact, inverse-map, motion and physical deposition checks.
- **Limits.** This recovery uses continuous wall and cap clearance in a single original source frame. It can keep more material than the three sampled planes of an ordinary chart. An invalid, empty or out-of-budget cavity does not authorize filled material, and all cut components still need an actual parent attachment.

## 2026-11-25.75 — Continue attachment variants after an individual cell limit

- **Previous behavior.** After reordering native modes, Stress 03 reported 63,716 cells in one coordinate permutation and stopped even though the next proper permutation had not been checked. A resource result from one frame could also suppress the use of other certified domains.
- **Decisions.** When preparing an attached field with an explicit shared cache, retain `FIELD_CELL_LIMIT` for that variant and continue the remaining proper cyclic permutations. Only continue the broader rigid search after this error when a certified domain is available. Every native call still shares the same allowance, and every candidate retains the 50,000 configured limit and its independent domain, layer, material and motion checks. Standalone resource errors retain their direct behavior.
- **Files and validation.** `field.py`, `field_charts.py`, `algorithm.py` and field-variant regressions. The stress harness also records a real Windows spawn that resolves algorithm, geometry, meshing and IK modules inside the frozen engine before planning.
- **Limits.** Exhausting the remaining variants still reports the appropriate bounded error. A permutation only changes the library's numeric tessellation coordinates, leaving the source boundary and machine untouched.

## 2026-11-25.74 — Reorder native trials after measured overflow

- **Previous behavior.** Stress 03 restarted optional quality refinement on repeated variants of the same shape even after it exceeded the cell limit. The repeated native work consumed its 120-second budget. Stress 02's later attached chunk also exceeded its limit after unrefined recovery.
- **Decisions.** Remember when ordinary quality refinement for an unchanged source boundary actually exceeds the configured maximum. Try unrefined meshing first on subsequent variants. If that candidate has a bounded geometry failure, run the original quality mode once if time remains. Preserve the original mesh inputs, typed process and time errors, rank and volume tests, and the same shared time and cell limits. An eligible attachment may now use the existing volume-preserving partition after cell exhaustion, under the same per-piece checks and shell restrictions.
- **Files and validation.** `meshing.py`, `field.py`, `field_charts.py`, `preparation.py`, `algorithm.py` and native/attachment regressions. Stress 03 resumes at 6,149 commands with its saved geometry settings and native limits.
- **Limits.** The preferred mode is a trial order. A source may still require full refinement or need more than the configured number of tetrahedra. No geometry status establishes machine printability.

## 2026-11-25.73 — Keep a failed lookahead sibling from stopping available geometry

- **Previous behavior.** Stress 02 completed all six geometry pieces and a verified chunk 002 archive. During serial sibling lookahead, chunk 003's unrefined domain exceeded the 50,000-cell limit with 83,651 cells. That exception stopped the run before a path from chunk 002 could receive motion validation.
- **Decisions.** Restrict advisory error handling to bounded geometry failures during lookahead. Keep the exact error on its chunk and mark its future access unknown. Evaluate ready chunks that have geometry under the existing lookahead and physical checks. A deferred chunk stays incomplete and cannot satisfy dependencies. When nothing eligible remains, raise the recorded typed failure. Normal mandatory preparation and saved-schedule replay keep their existing error behavior.
- **Files and validation.** `layer_schedule.py`, `audit.py`, `algorithm.py` and sibling-schedule regressions. The integration trial keeps v66's byte-identical geometry modules and verifies the recorded complete chunk 002 archive before resuming from the 31,735-command boundary.
- **Limits.** This cannot make the failed sibling chart valid. Known access blockage still stops a choice. An unavailable geometry probe has no access certificate and the job cannot export while any chunk remains incomplete.

## 2026-11-25.72 — Reuse the whole shell when it has no reference cavity

- **Previous behavior.** Partitioning a hollow attachment was disabled because independently hollowing cut pieces could create artificial shells. Stress 05 first exhausted the ordinary and refined charts. Its checked whole-source sections had no cavity with the saved 2.6 mm walls and 1.8 mm caps.
- **Decisions and mathematics.** After a bounded whole-chart failure, including exhausting native meshing, check the existing hollow-section subtraction on the complete reference solid at every midpoint and top sample. Only proceed if both grids retain the whole cross-section at every layer. Keep the saved hollow settings and their existing line width, perimeter and full-shell fill. Treat the complementary chart pieces as that already determined shell material, so the artificial cut faces cannot introduce new cavity calculations. Piece geometry, source paths and motion retain their ordinary checks.
- **Files and validation.** `hollow.py`, `preparation.py`, `conventional.py`, `algorithm.py` and hollow attachment regressions. Stress 05's scan had no cavity. Stress 03 and Stress 04 had nonzero removed cross-sections and are excluded from this fallback.
- **Limits.** This chooses the original source coordinate frame as the hollow reference after the whole-chart search fails. It certifies the existing sampled layer definition, not all unsampled planes or later material coverage. A genuine reference cavity still needs a shell-first geometry representation before piece allocation.

## 2026-11-25.71 — Reuse inverse-map cell boxes across nearby points

- **Previous behavior.** Every unique inverse-map point performed a native R-tree lookup, including each of several subdivisions of the same edge. Stress 02 stack samples spent substantial time in these queries during completed piece mapping.
- **Decisions and mathematics.** Query a local window extending `max(layer_height, 4 * chord_tolerance)` on each side. While the exact point box is contained in the window, its intersecting cell boxes are a subset of the window's results. Filter the saved boxes using the exact `point ± 1e-7` query. Evaluate every resulting cell's signed barycentric weights and retain the independent strict-overlap check. Use the original point query if more than 96 cell boxes intersect the window, or if the resulting weights are tied, ambiguous or outside. This restores the original tie order and error diagnostics.
- **Files and validation.** `field.py`, `algorithm.py` and inverse-field regression tests. Compare against saved branch field/path data and keep the same chord, underside and height tolerances.
- **Limits.** Very dense or widely spaced samples may still pay for the ordinary query. The window stores no accepted motion and provides no material or collision certificate.

## 2026-11-25.70 — Apply the cover-ball intersection mask once

- **Previous behavior.** The cover-ball version checked a block against the union AABB and then separately checked every member of the union. The first chronological measurement matched all 1,800 decisions. The extra scans gave 5.79 versus 5.65 wall seconds.
- **Decisions.** Remove the whole-union scan. The exact same outward-rounded per-ball block mask rejects a disjoint block when it has no members and supplies the existing KD query otherwise. Evaluate the mask once and retain the order of the query and returned bead IDs.
- **Files and validation.** `collision.py` and `algorithm.py`. Recheck the bounded, outlier and chronological collision comparisons against the original motion engine.
- **Limits.** This changes broad-phase work only. It does not change the resolution or coverage of the motion sweep.

## 2026-11-25.69 — Screen each cover ball against its occupied block

- **Previous behavior.** When any part of a shape's cover overlapped a material block, the KD tree searched all the cover balls. Cylinder and cone slab constants were assembled at each pose.
- **Decisions and mathematics.** An occupied block AABB encloses each deposited center expanded by at least its own radius, and by at least the shared KD padding. A cover ball whose outward-rounded AABB is disjoint from that block cannot hit it. Query the surviving balls in their original order. Keep the same exceptional-radius tests, pending tail, pose checks and exact collision narrow phase. Memoize the unchanged primitive slab constants by kind and dimensions, independently of the moving component and bed transforms.
- **Files and validation.** `collision.py`, `algorithm.py` and `tests/test_local_collision_radii.py`. The regression tests an indexed bead and an exceptional radius across distant and nearby cover balls. Chronological benchmarking replays checked Stress 01 poses with material as it existed at each query.
- **Limits.** Blocks whose AABBs overlap all the cover balls still use the ordinary KD queries. Sweeps remain resolution-bounded.

## 2026-11-25.68 — Try closer contact-aligned whole-shape charts

- **Previous behavior.** Stress 03 and 05 finished the cached-domain search in hollow mode and reached `FIELD_CHART_SEARCH`. Stress 05 had a real shared-face direction about 8.2 degrees from an existing axis, with zero source extent below the attachment. The 12-degree duplicate threshold still discarded it. Every smoothing strength rebuilt the same tetrahedron edge graph and shortest paths.
- **Decisions and mathematics.** Keep the ordinary frames and the first two existing contact-frame proposals. Add up to two genuinely distinct directions from checked shared-face normals, their area-weighted mean, or the mean blended with the direction toward the solid's center. Rank extras by `max(0, min(dot(support, n)) - min(dot(vertices, n)))`. Use this distance to order deforming proposals even when the undeformed solid extends below the attachment. If permitted, check each added frame for real-parent planar layer order first. Compute the same edge Dijkstra distances once per chart and reuse its `1/length²` weighted Laplacian across smoothing strengths, solving the same system for each strength. No change to the shell or chronological material checks.
- **Files and validation.** `field_charts.py`, `deformation.py`, `field.py`, `algorithm.py`, `test_field_charts.py` and `test_benchy_preparation.py`. The affected chart and geometry tests exercise an actual shared-face tilt, the unchanged source, and the reused geodesic coordinates. The resumed Stress 03 and 05 trials retain their recorded hollow settings.
- **Limits.** A contact-aligned direction is a proposal. A positive-area shared boundary and a noninverting chart alone cannot establish layer support or machine motion.

## 2026-11-25.67 — Split independent local tetrahedron repairs

- **Previous behavior.** Every eligible folded group entered one dense SLSQP problem, even when its constraints shared no movable vertices. Gradient repairs repeated the full tetrahedron determinant pass. A repaired candidate could still be below the substrate by more than the solver could move it.
- **Decisions and mathematics.** Reuse the determinant ratios of the same inspected gradient coordinates. With the existing coordinate correction bound `m`, skip an optimizer call if `z + m` is still below `substrate_min - chord_tolerance` (rounding the upper bound outward), or if a vertex below that plane is fixed by the local problem. A folded cell whose vertices all remain fixed also prevents acceptance. Connect movable vertices precisely when they share an incident determinant constraint. Each connected component has independent box constraints and objective `0.5 * sum(delta_k^2)`, so solve and join their displacements. Fall back to the joint solve if a component fails numerically. Retain the existing signed ratio targets, finite/coordinate checks and independent whole-field validation.
- **Files and validation.** `deformation.py`, `field.py`, `algorithm.py` and `tests/test_benchy_preparation.py`. Tests cover identical coordinates to separate repairs, unchanged fixed vertices, and two infeasibility screens. On two archived Stress 04 geodesic proposals, 8 and 17 independent regions reduced wall time from 2.264 to 0.364 seconds and 1.443 to 0.174 seconds. Both retained the fixed vertices and passed the signed-volume and substrate checks. The largest point difference from the joint solve was below the mesh tolerance.
- **Limits.** A connected repair still uses the original dense solver. Independent numerical solves can choose slightly different feasible coordinates. They do not establish layer, material or machine motion acceptance.

## 2026-11-25.66 — Recover finished chart pieces after a timed stop

- **Previous behavior.** Attachment-piece paths lived in a temporary directory. Stress 02 had prepared five pieces by its time limit but the next run needed to prepare them again.
- **Decisions.** Finalize each closed archive in the run's prepared directory, then record its complete SHA-256 and normal preparation key in an atomic per-chunk manifest. Pass the explicit recovery source to either the ordered planner or its geometry worker. Reuse an archive only when its input, settings, geometry code and bytes match. A partial archive has no reusable manifest entry. The ordered planner still receives no partition paths until every piece has prepared, and all later physical motion checks run normally.
- **Files and validation.** `preparation.py`, `planner.py`, `algorithm.py` and `tests/test_attachment_partition.py`. A regression fails the last piece, starts a distinct recovery run, and proves that it reuses the finished piece while preparing the remaining one.
- **Limits.** Changing the geometry fingerprint requires preparation again. A saved piece archive proves geometry preparation and has no accepted printer motion.

## 2026-11-25.65 — Continue the chart search on already available domains

- **Previous behavior.** Stress 03 reached the native meshing time limit after caching usable tetrahedral meshes. Exhausting the native allowance terminated the wider geometry search even when other frames could use those meshes without a native call.
- **Decisions.** Skip permutations that require another native mesh after the allowance expires. Attempt cached domains in their original order and recheck their rank, deformation, normal coherence and parent support in the proposed rigid frame. A typed native time-limit remains the result when no chart succeeds and the allowance left some variants untested.
- **Files and validation.** `field.py`, `field_charts.py`, `algorithm.py`, `test_field_mesh_variants.py` and `test_field_charts.py`. The regressions exercise expiry before a cached permutation and expiry before the rigid-frame search. A 25-minute Stress 03 restart uses its original verified root boundary.
- **Limits.** Reuse cannot replace missing or singular tetrahedral geometry. It spends no more time on native meshing after the configured limit.

## 2026-11-25.64 — Identify incompatible path recovery precisely

- **Previous behavior.** A failed path digest said the geometry had changed without recording the two digests. The full current engine's Stress 01 recovery correctly rejected the historical 98,056-command boundary after geometry regeneration.
- **Decisions.** Report the saved and regenerated SHA-256 digests, contour, chunk, and accepted instruction count as a geometry-recovery error. A matching digest is still required before restoring accepted deposition. The current-engine comparison restarts at the original conventional boundary, before the changing field geometry.
- **Files and validation.** `planner.py` and `algorithm.py`. Recovery tests cover the existing verification behavior. Timing manifests identify the engine and earlier boundary for the new comparison.
- **Limits.** Older field paths can need their compatible historical geometry engine. A changed geometry prefix cannot be treated as an accepted prior plan.

## 2026-11-25.63 — Preserve hollow shell geometry in partition recovery

- **Previous behavior.** Running the whole-piece hollowing operation on each partition piece could treat internal cut faces as exterior shells.
- **Decisions.** Keep hollow attachments on their existing whole-shape geometry search. The partition fallback stays available for the built-in non-hollow paths it can reconstruct with the existing source lengths, skin handling and flow scales.
- **Files and validation.** `preparation.py` and `algorithm.py`. The saved Stress workloads use non-hollow geometry. Partition and ordinary preparation regressions exercise both sides of the eligibility check.
- **Limits.** A hollow attachment requiring multiple coordinate charts would need shell generation over the original unsplit source before assigning its material to pieces.

## 2026-11-25.62 — Partition an attachment when no single source chart passes

- **Previous behavior.** Each attached chunk needed one chart for its entire source volume. Rigid frames and parent-contact checks still failed the first branch of Stress 02.
- **Decisions and mathematics.** When an eligible attached built-in chunk exhausts its whole-chart geometry search, identify positive-area shared faces using the actual prior parent solid. Cluster connected faces by inward normal at 45 degrees and take each patch's area-weighted centroid. Intersect the original source solid with the complementary nearest-centroid half-spaces and retain every nonempty connected piece. Require valid solids, volume preservation and real parent contact on every piece. Prepare and close all piece archives before yielding any of their paths. Transform mapped points and normals back to the original chunk, retain source lengths and flow scales, and assign successive layer ranges. The chronological planner retains full joint, material, collision, fidelity and volume checks.
- **Files and validation.** `attachment_partition.py`, `preparation.py`, `algorithm.py` and `tests/test_attachment_partition.py`. The geometry-only Stress 02 probe produced six connected pieces from five attachment patches. Five prepared before the probe's 15-minute cutoff. All six contributed to the signed volume difference of about `1.14×10⁻¹³ mm³`. Tests check volume, real parent contact, coordinate restoration and all-or-nothing path publication. The timed recovery starts from the original root boundary and tests the partition through the ordinary planner.
- **Limits.** The fallback is bounded to 16 pieces in one partition and applies to built-in paths on attached chunks without staged internal skin metadata. It can add substantial preparation time. Geometry success alone establishes neither collision clearance nor support from actual printer instructions.

## 2026-11-25.61 — Record what a rejected source section was missing

- **Previous behavior.** A chart named its first unsupported height but did not retain the whole-section deficit or the failed parent-surface witness.
- **Decisions.** Preserve the existing layer-order decision and record the two chart coordinates, total section area, unsupported area and allowed lateral growth. When the parent-surface test exhausts its witness candidates, also retain the mapped underside, physical height, actual orientation and the axial and lateral distances and limits. Keep the parent geometry results distinct from motion and deposited-material outcomes.
- **Files and validation.** `chunks.py`, `field.py`, `field_substrate.py` and `algorithm.py`. Field regressions require the same accepted and rejected geometry and the next recorded trial captures the new evidence.
- **Limits.** The record explains the first failed section and does not cover every later would-be layer.

## 2026-11-25.60 — Screen a whole wall stroke before solving more endpoint poses

- **Previous behavior.** The v58 start-offset experiment produced no supported first stroke on the exact Stress 01 retry. Many endpoint poses passed geometric tests and then failed support earlier along the stroke.
- **Decisions.** Retire the unsuccessful start-offset experiment. After a commanded contact failure on a straight field wall, sample a fixed-normal source chord against actual earlier material. Interleave bounded normal witnesses at its start and end, using the layer height for a close orientation and the ordinary projected height for a larger discrepancy. Solve IK for directions with a full nominal contact witness. Insert the resulting poses in golden order, while retaining the other search alternatives. Recheck their actual joint interpolation, material, collision, reach and flow before moving.
- **Files and validation.** `planner.py` and `algorithm.py`. Another compatible timed continuation records how many new contact-guided proposals were available at contour 471.
- **Limits.** This is a bounded proposal family. A geometrically supported source chord can still lack a reachable, physically valid motion, and the original route and deadline checks remain authoritative.

## 2026-11-25.59 — Reuse nearest faces across rigid chart frames

- **Previous behavior.** Each rotated variant reused tetrahedral connectivity but asked the mesh library for the nearest face to every cell center again.
- **Decisions.** Store nearest-face IDs with the validated source domain and its preserved face order. In a proper rigid copy, the norm of each point-to-triangle displacement and the nearest-face relation are invariant. Read the face's normal in the new chart. A replacement domain recomputes the nearest IDs. All field, fold, support and chronological planning checks use the new chart normally.
- **Files and validation.** `field.py` and `algorithm.py`. Field tests cover the unchanged domain and chart acceptance gates. The timed geometry trials record each reuse explicitly.
- **Limits.** A mathematical nearest-face tie can differ from the face a fresh floating-point search would return. The selected normal remains a proposal and the full chart still needs its independent validations.

## 2026-11-25.58 — Consider a bounded start correction before the first bead

- **Previous behavior.** Subdivision and end-TCP correction still timed out on Stress 01's first stroke at contour 471. The aligned proposals all began at the same physical arrival point.
- **Decisions.** Before any bead of the contour is committed, an aligned contact failure permits a bounded search of start TCPs at half and full positional tolerance along signed local axial and transverse directions. Project the endpoint posture to each start through the actual joint chain. Sort their physical geometry against the original start, followed by normal fit and motion costs. Prove source fidelity, the actual bead trace, collision and the air route before committing a start adjustment. Once a bead exists, preserve the physical start.
- **Files and validation.** `planner.py` and `algorithm.py`. Another compatible Stress 01 trial reuses the exact verified 162,822-command boundary and checks this search.
- **Limits.** The start search shares the original alignment time and work allowance. A corrected seam still needs support over its complete first stroke.

## 2026-11-25.57 — Find nearby preceding layers without querying a full-diameter ray

- **Previous behavior.** Every new mapped point searched the full source diameter for a prior isosurface intersection, even when the first connected hit was a fraction of a millimetre away.
- **Decisions and mathematics.** Query an initial ray of length `max(4h, 2g, 0.001 mm)` when it is materially shorter than the full ray. Widen its box by `10⁻⁷ mm + 4×10⁻⁷·extent` for the existing signed barycentric band, and intersect those bounds with the original full query. Return early only for a connected valid hit strictly inside this prefix. Any earlier qualifying hit and its connecting tetrahedra must lie within that same bounded search. Without the proof, use the full ray and the original local spacing, gap and bed rules.
- **Files and validation.** `field_spacing.py` and `algorithm.py`. Existing tests cover cell crossings, disconnected solids, finite bed correction and the tolerated gap. A recorded field benchmark compares the physical heights and ray-query timings.
- **Limits.** An unresolved short ray costs an additional query before the full fallback. Narrow gains depend on the field and the incident-cell distribution.

## 2026-11-25.56 — Reuse sparse factors in repeated original-chart solves

- **Previous behavior.** The certified sparse solver was restricted to rotated fallback charts. Stress 04 repeatedly solved the original chart's 2,050 free coordinates even though the later strengths used the same matrix.
- **Decisions.** Keep the original chart's first configured proposal on its established solve. If it fails, try v51's same size, density, pivot and residual checks for the remaining strengths. Reuse the existing gradient operator and set up its factor only once. An ineligible or failed factor leaves the existing LSQR solve in place. Each chart still needs the full fold, normal, layer order and mapping checks.
- **Files and validation.** `field.py` and `algorithm.py`. The later Stress 04 trial measures the cost of repeated candidates from the original chart. Existing field and factorization fixtures validate solution and rejection behavior.
- **Limits.** A successful later proposal can differ numerically from an older iterative result. Historical path digest checks continue to govern recovery.

## 2026-11-25.55 — Check a failed subdivision child's local contact before broad search

- **Previous behavior.** Stress 01's first child of contour 471 exhausted the segment timer inside the pose generator even though local offsets were available afterward.
- **Decisions.** After the first confirmed support failure of an actual joint trace in a subdivision child, enqueue that child's bounded, golden-ranked position alternatives in the current attempt queue. Keep every remaining ordinary proposal available if the offset group fails. Preserve the same shared limit on distinct source and joint states, swept collision, material checks and source tolerance.
- **Files and validation.** `planner.py` and `algorithm.py`. A compatible replay starts at the verified 162,822-command boundary after contour 470, with the newer motion search and the unchanged archived geometry.
- **Limits.** A long edge whose actual earlier-material support cannot be established can still hit its bounded segment deadline.

## 2026-11-25.54 — Search parent-surface triangles inside the support region

- **Previous behavior.** The v53 parent witness could still reject a valid lateral contact if the nearest Euclidean parent point lay just outside the narrow axial slab.
- **Decisions.** For an unresolved mapped underside, query parent triangles inside the conservative box with half-extent `τ |Nᵢ| + R sqrt(1 − Nᵢ²)`, where `R = h tan(α) + τ`. Clip each triangle to the two axial planes and project the remaining convex polygon onto the transverse plane. A contained origin or a boundary segment within `R` supplies a real parent point within the same support envelope. Actual prior printed beads, joint motion, collision and flow still undergo ordinary validation.
- **Files and validation.** `field_substrate.py`, `algorithm.py` and `tests/test_v36_chart_and_local_motion.py`. An inclined triangle fixture catches the nearest-point miss and checks the axial and lateral rejection boundaries.
- **Limits.** Dense parent geometry can require more triangle queries. Geometry witnesses remain separate from deposited-material acceptance.

## 2026-11-25.53 — Use the bead support envelope for curved-parent geometry

- **Previous behavior.** The curved-parent witness only accepted a mesh point within the axial tolerance in Euclidean distance, even when the configured overhang allowance permitted a small lateral gap at the same build height.
- **Decisions and mathematics.** For a mapped underside `P`, normal `N`, physical height `h` and actual nearest parent surface point `S`, also accept a geometry witness when `|(S − P)·N| ≤ τ` and `||(S − P) − N((S − P)·N)|| ≤ h tan(α) + τ`. The axial tolerance `τ` and maximum overhang `α` are the existing material support values. This proves a real parent geometry point lies in the allowed region. The ordered planner still tests the actual preceding printed beads over the commanded trace and checks collision independently.
- **Files and validation.** `field_substrate.py`, `algorithm.py` and `tests/test_v36_chart_and_local_motion.py`. The mapped-height fixture includes a lateral contact inside the allowance and a parent lacking axial support. Another Stress 02 replay tests this on the first unresolved branch.
- **Limits.** The nearest Euclidean point may miss another qualifying surface point. A valid geometry witness still does not guarantee that the actual deposition at that site is reachable or supported.

## 2026-11-25.52 — Keep bounded parallel geometry failures scoped to their chunk

- **Previous behavior.** A background geometry error in a later chunk stopped the entire worker pool immediately. Stress 05 reported a failure from chunk 003 while the ordered planner was still consuming chunk 002. This interrupted earlier preparation and threw away the chance to save more checked progress.
- **Decisions.** A normal planning error from the assigned geometry task records a per-chunk terminal error and frees that worker for another task. The ordered consumer can finish any available earlier paths. It raises the original error when that failed chunk is required and its already published layers are exhausted. Whole-archive consumers also raise for the requested failed chunk. Cancellation, worker process loss and protocol failures still terminate the pool. Dependency order and every physical motion gate retain their existing authority.
- **Files and validation.** `preparation.py`, `algorithm.py` and `tests/test_persistent_parallel_preparation.py`. The regression publishes a later failure first, reads and completes the earlier chunk, and verifies that the later chunk reports its original error on request.
- **Limits.** The change improves isolation and recoverable progress. A job with a required failed chunk still cannot export.

## 2026-11-25.51 — Extend factorization to larger sparse field systems

- **Previous behavior.** The first factorization change skipped systems with more than 12,000 free vertices. The 33,065-cell Stress 03 chart still used the same slow iterative solves in the extended trial.
- **Decisions.** Offer factorization up to 20,000 free vertices when the normal matrix has at most 24 stored entries per row on average. Recover to LSQR on resource, factorization or certificate failure. Preserve v43's pivot and residual bounds. Log the free vertex count and whether the compatibility factor is eligible before testing chart candidates.
- **Files and validation.** `field_operators.py`, `field.py` and `algorithm.py`. The expanded timed trial records whether the previously excluded system uses the direct implementation and how many candidates pass each gate.
- **Limits.** Density bounds restrict inputs to the sparse factorization. A sparse matrix can still develop fill during factorization, and a faster solve does not make a rejected geometry pass.

## 2026-11-25.50 — Retain rejected traces and search contact after subdivision

- **Previous behavior.** Stress 01 passed the earlier failing edge and then exhausted the segment timer at contour 471. The first split child had a different feasible TCP neighborhood, but spatial proposals were confined to the original edge. Re-entering the same source edge with forced options also repeated remembered command-trace and endpoint-equivalence failures.
- **Decisions.** Retain exact joint-pair contact failures and equivalent collision endpoint failures when the same source edge re-enters with no physical movement. A real joint or material change still starts a new proof. Permit a spatial search on a depth-one or depth-two child which actually failed the commanded support test. At most four distinct starting-point, endpoint and starting-joint triples share the original edge's existing work and time limits.
- **Files and validation.** `planner.py` and `algorithm.py`. The exact compatible continuation starts at the verified boundary immediately before contour 471. It retains the original machine, source mapping, support and joint validations.
- **Limits.** A locally unsupported first stroke or a long sequence of expensive candidate failures can still exhaust the segment timer.

## 2026-11-25.49 — Reuse fixed geometry within a deposition-edge search

- **Previous behavior.** Every endpoint proposal recomputed the same source chord or arc length, its three quarter-point references and the actual starting TCP.
- **Decisions.** Compute the unchanged source length and quarter points once. Resolve the starting TCP on the first viable endpoint in each invocation and reuse it until that invocation ends. A committed reorientation or a source subdivision enters a new invocation and computes its own references. Joint interpolation samples, position and length tests, golden costs, material contact and collision checks use their existing rules.
- **Files and validation.** `planner.py` and `algorithm.py`. Geometric-priority and source-fidelity regressions exercise the same accepted moves. The Stress 01 continuation retains the compatible archived chart geometry to compare motion decisions at a verified boundary.
- **Limits.** This removes repeated per-candidate arithmetic. A segment with one candidate sees little change.

## 2026-11-25.48 — Offer additional chart directions from parent-facing geometry

- **Previous behavior.** The rigid candidates came from cardinal directions, principal axes and the direction toward the center of mass. Curved attachment faces could supply a different local build direction. Each rigid chart also factored its cell smoothing operator separately for each component.
- **Decisions.** Consider positive-area source faces whose vertices lie on the recorded attachment and whose centroids touch the actual parent within the existing numerical contact tolerance. Cluster their inward normals at 12 degrees, in descending face-area order. Append up to two directions distinct from the original charts whose source extent beneath the attachment fits the chord tolerance. They use the same deformed geometry and parent support checks. Solve the three rotation-smoothing right-hand sides as one sparse solve on rigid fallback charts.
- **Files and validation.** `field_charts.py`, `field.py` and `algorithm.py`. The timed Stress 02 trial uses the same geometry and successful root checkpoint. Earlier chart priorities remain intact.
- **Limits.** The additional proposals are local directions within a single chart. A source can need multiple ordered charts and still reach a bounded preparation failure.

## 2026-11-25.47 — Search lateral contact inside the existing TCP bound

- **Previous behavior.** The v40 compatible Stress 01 replay found a candidate with one unsupported endpoint sample out of eight at the original wall edge. Its generic TCP corrections only moved along the mapped or physical nozzle normal.
- **Decisions.** Form an orthonormal basis from the current physical nozzle direction and source tangent. Include signed tangent, transverse and pairwise diagonal directions together with the axial proposals, testing smaller magnitudes first during candidate discovery. Keep the same position and motion-length bounds. The golden comparator scores each actual endpoint against the nominal source. The checks for reach, source interpolation, material, collision and flow decide acceptance.
- **Files and validation.** `planner.py`, `algorithm.py` and `tests/test_v36_chart_and_local_motion.py`. The arbitrary-machine fixture now checks transverse coverage as well as endpoint cost and fidelity. The timed comparison uses the same archived geometry to test the exact edge.
- **Limits.** This remains a bounded contact search. A source wall still needs real earlier material over its entire commanded trace.

## 2026-11-25.46 — Stream the existing replay projection

- **Previous behavior.** Replay generation selected event IDs, re-queried each event, and decoded all diagnostic arrays before discarding mathematics that the replay settings excluded. This added noticeable cleanup after a timed stop or failure.
- **Decisions.** Read complete event rows in one ordered cursor. Drop optional mathematics from the payload before resolving arrays, according to the existing full and instruction mathematics settings. Retain the same events, order, display fields, and compact-instruction reconstruction. Complete state journal readers still load requested stored mathematics.
- **Files and validation.** `snapshot.py`, `export.py` and `algorithm.py`. Existing native replay, instruction block and recovery tests cover compatibility. The recorded-run benchmark compares the projected JSON byte for byte.
- **Limits.** Replays requesting full mathematics still decode all included arrays. This reduces export and cleanup work.

## 2026-11-25.45 — Reduce numerical IK worker transfers

- **Previous behavior.** Worker requests serialized the entire settings object for each seed. Workers sent every in-memory residual sample to the owner even though it retains only the last 40 for failure diagnostics. Waiting for numerical seed workers dominated many Stress 04 and 05 samples.
- **Decisions.** Copy only the six solver and trace parameters a worker uses. Retain the last 40 failure-history residuals per seed and keep all explicitly requested per-iteration journal events. Replay the retained events in their original order and within the original seed and planner scopes. Calculate the squared residual once per evaluation. Worker cancellation, joint calculations, candidate ordering and physical acceptance are unchanged.
- **Files and validation.** `audit.py`, `parallel_ik.py`, `kinematics.py`, `algorithm.py` and `tests/test_generic_ik.py`. Tests compare serial and parallel candidate order and verify full trace retention with a bounded failure ring.
- **Limits.** Full solver tracing still transfers every requested iteration. Benefits depend on work per seed and concurrent worker load.

## 2026-11-25.44 — Remove unused attachment search and evaluate exact identity once

- **Previous behavior.** The v41 compressed-contact experiment added 32 folded or overly compressed candidates on the recorded Stress 02 branch, advanced no contours, and took 412.59 s overall versus 236.13 s on v38 under different concurrent load. The zero-rotation rigid proposal also ran multiple solvers for the same zero-displacement target.
- **Decisions.** Remove the compressed-contact family from the production search. For fraction zero with exactly unchanged boundary coordinates, the original vertex array satisfies the centered and gradient objectives with zero displacement. Submit that one candidate to every ordinary geometry gate. Other strengths and contact coordinates keep their existing displacement solves.
- **Files and validation.** `field.py` and `algorithm.py`. The Stress 02 comparison and full branch attempts remain in the investigation artifacts. The next timed recovery rechecks the same root boundary.
- **Limits.** Removing failed proposals reduces repeated work. It does not resolve a branch for which no single supported chart is found.

## 2026-11-25.43 — Factor repeated large field systems once per chart

- **Previous behavior.** Each deformation solved three independent sparse least-squares problems iteratively. Stress 03's 33,065-cell chart spent roughly 17–30 seconds between individual linear and gradient proposals, repeatedly using the same sparse operators.
- **Decisions.** Rigid fallback charts with 1,024–12,000 free vertices can factor `AᵀA` once and apply it to all three columns of `Aᵀb`. A factor is eligible only with finite pivots and minimum-to-maximum pivot ratio greater than `10⁻⁹`. Each solution must satisfy the scaled normal-equation residual bound `||AᵀA x − Aᵀb||∞ ≤ 10⁻¹⁰ max(1, ||Aᵀb||∞)`. Other systems and failed certificates use LSQR. Geodesic candidates with the same contact coordinates reuse their gradient operator. All deformation, normal, material-order and inverse-mapping gates still inspect each candidate.
- **Files and validation.** `field_operators.py`, `deformation.py`, `field.py`, `algorithm.py` and `tests/test_field_operators.py`. A bounded sparse fixture compares all three coordinates to converged LSQR and confirms that a deficient system takes the fallback. A timed Stress 03 replay compares chart throughput.
- **Limits.** Factorization can consume more memory than LSQR within its size bound. A geometrically accepted fallback can differ numerically from an older chart. Recovery still requires the saved contour digest.

## 2026-11-25.42 — Reuse chronological collision and material queries

- **Previous behavior.** A repeated sweep sample rescanned the same deposited material and adjacent support sample intervals often checked the same endpoint twice.
- **Decisions.** Retain up to 32 immutable FK pose/contact keys whose full sphere-proxy tests cleared. For the same pose and exact contact, with a verified append-only sphere prefix and at most 128 additions, only new proxies need checking. A new proxy hit always returns to the ordinary proof, including exact bead-solid refinement. A prior decision that used solid refinement, a different occupancy history or an assumed prior solid is ineligible. For support sampling of at least 16 rows, batch identical `(P, N, h)` bit patterns, then scatter the verdicts to their original order before any bridge or failure analysis.
- **Files and validation.** `collision.py`, `support.py`, `algorithm.py` and `tests/test_cached_sweep.py`. The sweep test checks that a newly appended sphere can invalidate the same pose. A 1,800-query Stress 01 chronological probe matched all decisions at 3.42 s versus 4.95 s with the v39 radius logic alone.
- **Limits.** Pose reuse requires the same FK pose and exact contact and mainly helps adjacent or repeated sweeps. A changed support probe stays independent.

## 2026-11-25.41 — Search compressed build coordinates on a curved attachment

- **Previous behavior.** Flattening the entire attachment could collapse fixed tetrahedra. Rigid candidates retaining the full spread of the attachment heights could start with too little contact for the first layer. Each centered compatibility solve also repeated its sparse fixed/free slicing.
- **Decisions.** If a retained-curvature frame has a nonfolding in-order domain but every ordinary deformation fails, try attachment build heights `z_min + s(z − z_min)` for scales one half and one quarter. Solve the free coordinates with the existing geodesic construction and bounded local untangling. Only the candidate build coordinates change. The original positions still define the inverse map, contact and volume. These candidates must pass determinants, coherent normals, earlier-layer ordering and the mapped-parent witness. Reuse the same free sparse operator and fixed right-hand-side correction across centered solves. An exactly zero right-hand side retains the exact zero displacement.
- **Files and validation.** `field.py` and `algorithm.py`. Existing deformation, normal and chart tests cover the acceptance gates. Another bounded restart measures the effect on the recorded Stress 02 branch.
- **Limits.** The new coordinate family still uses one chart for the source chunk. It can fail for an attachment needing distinct ordered subdomains. Machine validation follows successful preparation.

## 2026-11-25.40 — Try bounded TCP corrections on declared joint chains

- **Previous behavior.** The position-clearance search only ran on a recognized wrist layout. General machines exhausted exact nominal endpoint proposals even if a local physical correction fit the source fidelity bound. Stress 01's actual joint trace reached the wall's final 0.13 mm without support after the v37 alignment fix exposed that gap.
- **Decisions.** For a straight edge that exhausted its ordinary candidates, propose signed offsets of one quarter, one half and one positional tolerance along the mapped end normal and the current physical nozzle normal. Bound each proposal by the existing TCP position tolerance and 105% continuous-length condition. Derive the joints using the declared affine columns when possible and the bounded local numerical TCP projection otherwise. Compute all three golden costs against the original endpoint and rank proposals with the existing comparator. The regular planner rechecks actual FK length and source fidelity, swept collision, material contact, joint limits and commanded volume before committing a move.
- **Files and validation.** `planner.py`, `algorithm.py` and `tests/test_v36_chart_and_local_motion.py`. An arbitrary nested machine test verifies that offset poses are generated inside the original tolerance and ranked against the original source. The matching Stress 01 replay checks the failing edge.
- **Limits.** Only a bounded local neighborhood is proposed. Geometrically admissible offsets can still be inaccessible or lack earlier material.

## 2026-11-25.39 — Keep large bead radii local to collision queries

- **Previous behavior.** Every material tree and pending bead used the largest radius anywhere in the print to pad every component cover. A few large spheres made thousands of ordinary beads candidates on each pose.
- **Decisions and mathematics.** A sphere of radius `r` can contact a component covered by a ball of radius `R` only within center distance `R + r`. Use a block's own maximum padding for ordinary tree entries. For blocks of at least 256 entries, if at most 128 entries and at most one eighth of the block exceed half its maximum radius, use the remaining entries' maximum as tree padding and also test each exceptional radius individually. The small pending tail uses its exact individual radii. Block bounds retain the full original radius. Every candidate still goes through the established shape, contact exception and swept collision checks for its actual machine component.
- **Files and validation.** `collision.py`, `algorithm.py` and `tests/test_local_collision_radii.py`. A saved Stress 01 world with 347,313 collision spheres retained all 472 checked-pose decisions with a median 1.50 s versus 8.44 s in the preceding implementation. A separate 640-query chronological proxy retained all decisions at 2.97 s versus 17.41 s. A test explicitly covers a large sphere in an indexed block and material still in the unindexed tail. Timed Stress 04 and 05 trials measure the end-to-end effect.
- **Limits.** Benefit depends on the size distribution of the deposited beads and the share of time spent in collision queries. Dense blocks with similar radii use the ordinary block maximum.

## 2026-11-25.38 — Use mapped layer geometry for curved-parent witnesses

- **Previous behavior.** A failed native recovery switched immediately to the rigid chart family, which retains the attachment heights. Curved-parent geometry witnesses then tested `P − hN_cell`, where `h` was the nominal chart increment even when the field changed physical layer spacing or the inverse map used a different interpolated normal.
- **Decisions.** Try other existing proper axis permutations on the same original boundary after a recoverable native failure while sharing its meshing budget. For excess material, locate the unique strict tetrahedral interior or the valid shared boundary, compute the mapped point and the normalized barycentric blend of coherent vertex normals, and test `P − tN`. The value `t` comes from the existing physical layer-spacing calculation for the actual layer thickness, with its in-solid ray and gap bounds. Build spatial indices only if a layer needs an extra witness. Stop at the first failed batch. The existing parent containment/distance tests and chronological material checks are required.
- **Files and validation.** `chunks.py`, `field.py`, `field_substrate.py`, `algorithm.py` and `tests/test_v36_chart_and_local_motion.py`. A tetrahedral fixture with half-height chart scaling must find the touching parent at the mapped underside and reject a floating parent. Stress 02 tests this change on its exact first branch.
- **Limits.** The bounded chart search can still fail on a curved attachment. Geometry does not certify machine reach, collision clearance or support from actual deposited material.

## 2026-11-25.37 — Check alignment on the actual proposed joint trace

- **Previous behavior.** The planner screened a constant-orientation Cartesian chord before solving the reorientation. Finding any affine translation axes does not certify that the aligned joint interpolation has fixed rotations or follows that chord. The two checks also sampled differently and proposed different heights within the configured normal tolerance. The early rejection could become the terminal support error even though that joint trace had never been checked. Re-entering a source edge with independent clearance or offset proposals also lost a deferred split from its primary search.
- **Decisions.** Obtain the aligned starting joints and sample the full proposed joint chord using actual FK and the original source endpoint for fidelity. For a normal discrepancy within tolerance use the nominal layer thickness. Otherwise use the same projected height as commanded deposition. Check that trace against frozen earlier material before testing the swept route or committing an air move. A failed aligned hypothesis can still justify reconsidering an independently supported nominal edge at a resolvable subdivision scale. Only failed commanded-trace support is reported as a terminal material rejection. Clearance and spatial proposal retries carry the deferred split and commanded-trace rejection on the same unchanged edge. Golden ordering and all acceptance checks remain in force.
- **Files and validation.** `planner.py`, `algorithm.py` and `tests/test_geometric_priorities.py`. Two focused tests verify that a hypothetical unsupported stroke triggers neither travel nor a speculative subdivision of an unsupported nominal edge, and that the proof uses the actual offset TCP. A timed Stress 01 recovery rechecks the exact failing contour from the confirmed original boundary.
- **Limits.** Projection, route search and source subdivision are bounded. An unsupported commanded trace or a failed search can still block the contour.

## 2026-11-24.36

See [the v36 addendum](CORE_ALGORITHM_CHANGES_v36.md) for rigid chart domain reuse, parent-supported undeformed charts and local projection on declared joint chains.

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
