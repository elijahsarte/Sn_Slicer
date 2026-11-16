# Core slicing algorithm change log

## 2026-11-16.70 — accurately report mixed chart-search exhaustion

Actual Stress02 native68 exhausted14source-chart proposals. Some failed native
domain recovery, others produced domains but failed layer ordering. Returning
only the LAST FIELD_DOMAIN_RECOVERY incorrectly made the overall failure look
like every proposal failed meshing. With multiple distinct underlying geometry
codes, raise FIELD_CHART_SEARCH, explicitly a bounded geometry search with
machine printability undetermined and kinematics_evaluated=false. Preserve every
attempted code and the last underlying exception. If all codes are identical,
retain that specific geometry code. No acceptance, candidate, time/cell bound,
machine check or source geometry changes.

Files:field_charts.py,algorithm.py,tests/test_field_charts.py. Validation: mixed
native-domain/attachment-order failures retain both causes and never claim
machine infeasibility; homogeneous failure classification stays specific.

## 2026-11-16.69 — stop evaluating already rejected normal charts

Previously inspect() computed forward-normal coherence, then extracted the
deformed surface and scanned every layer/parent witness even when that normal
test had already rejected the candidate. These expensive ordering scans could
not make an incoherent chart acceptable, and repeated across geometry searches.

After finite/determinant/attachment-order and normal-cone checks, extract the
surface and test layer support ONLY when normal_coherent is true. Acceptance
still requires ALL old gates; no accepted chart skips layer support. A rejected
normal chart records supported_order=null and layer_order_evaluated=false,
rather than claiming support was proved. If search exhausts with these normal
failures, report FIELD_NORMAL_CHART explicitly stating that their layer ordering
was not evaluated and no candidate passed all checks. This identifies a real
failed geometry gate, not machine unprintability or proof about untested gates.
All finite/native-resource limits and subsequent physical checks remain.

Files:field.py,algorithm.py,tests/test_field_candidate_gates.py. Validation:
force incompatible normal cones on real library tetrahedra and assert layer
ordering is never called; conversely coherent normals with unsupported layers
still fail FIELD_REQUIRES_SUPPORT. Retest actual captured geometry and continue
native models. No total-model timing gain or completion claim until measured.

## 2026-11-16.68 — real curved-parent coordinates and rigid source-chart search

The old curved-attachment boundary choice depended on tetrahedral connectivity:
if ANY cell had all4vertices in the attachment, preserve original curved contact
coordinates; otherwise flatten all contact z values to0. A different library
tessellation could therefore change boundary conditions. A failed215.1297mm3
Stress02 tree-root research domain now prepares in21.06seconds after retaining
curved contact coordinates, selecting local+X as its rigid slicing axis and
including the zero-rotation-strength candidate. Every ordinary geometry,
forward-normal, layer-order, parent-witness, spacing and mapping gate passes.
This is geometry evidence, not complete physical-model verification.

Preserve the original automatic field search FIRST, so previously accepted
geometry remains unchanged. On specified geometry failure with a real substrate
and at least3contact points, propose local +/-coordinate axes, +/-covariance
eigenvectors and contact-centre-to-volume-centre direction. Deduplicate unit
directions within1e-8 and order by max(0,min(support dot n)-min(source dot n)).
There are at most13proposals. Build a proper rigid frame T at the attachment
point AABB-independent mean and transform BOTH source and real substrate by
T^-1, as well as attachment points. These are slicing coordinates, not added
hardware axes or source deformations.

For each proposed frame, the explicit preserve-contact mode fixes the ORIGINAL
curved contact coordinates regardless of cell connectivity. Include strength0
before the normal field strength list; this removes rotational forcing only,
and still solves exact fixed boundary constraints and all old acceptance gates.
Existing parent_witness is mandatory when retaining a curved contact; no fake
deposited material is installed. All rank/volume/determinant/hemisphere/order/
mapping checks remain, then every actual IK/collision/bead support/flow/fidelity
check remains in Planner. Failed candidates are rejected, never blessed by
the source-frame proposal.

After inverse mapping, return source points p=T p_chart and normals n=R n_chart,
where R=T[:3,:3]. Proper rigidity preserves distances, angles, scalar volume
Jacobians and physical heights. Keep warped path coordinates for their existing
source-volume integration. The adapter changes only the inverse-mapped points
and normals, and records T explicitly in diagnostics. Source mesh, chunk graph,
machine and shared original120second native-meshing allowance stay unchanged.
Resource/process/cell-limit/cancellation failures propagate. Exhaustion retains
the final geometry code and attempted frames; machine feasibility is undetermined.

Files:field.py,field_charts.py,preparation.py,algorithm.py,tests/test_field_charts.py.
Validation: exact frame restoration for source/substrate/support/normals/flow,
source immutability, bounded attempts/shared allowance, resource classification,
existing mesher/field/scheduling checks, unmodified captured root preparation,
and subsequent native model tests. Limits: chart ranking is a bounded geometry
proposal heuristic, not a proof of globally optimal machine paths; no full slice
claim until native completion plus independent physical/source verification.

## 2026-11-16.67 — compare physical sibling section progress

Previously shared-front eligibility and lead scoring compared PathSegment.height
in the DEFORMED domain. Geodesic candidate search explicitly scales that build
coordinate by1,1.25,1.5 or2, and general deformation also changes local spacing.
Equal chart heights therefore need not represent equal physical branch progress.
This could favour a physically more advanced branch before advisory future
clearance scores were even compared.

For each complete mapped source section/layer k, collect ALL mapped wall/infill
points in the chunk's original local coordinates. Define its AABB centre
c_k=(min(points)+max(points))/2. Set c_-1 to the declared attachment-point AABB
centre when present, otherwise initialise at the first section. Accumulate
s_k=s_(k-1)+||c_k-c_(k-1)||_2 in source millimetres. This centreline-travel
estimate is invariant under rigid chart frames and under repeated point samples,
ignores artificial field-coordinate scaling, and remains nondecreasing when a
branch bends BACK along its primary axis. A pure axial projection would have
lost that property. This metric estimates progress; it is not an exact medial
axis or a proof of future access. Existing side-section spread/tilt/drift
continues to extend lookahead, and all sibling access/collision scoring stays.

Replace both chart-height comparisons with s_k. Keep the existing half nominal
layer fairness window (0.51*configured physical layer height), candidate scores,
parent dependencies and physical validators unchanged. Buffered progress is
computed deterministically from immutable prepared geometry; saved scheduling
choices are still replayed verbatim before making new choices. Retired front
entries are freed. Diagnostics expose the metric and each physical front.

Files:layer_schedule.py,algorithm.py,tests/test_sibling_scheduling.py. Validation:
identical chart heights but4x different physical advancement, preference for
the lagging sibling despite a competing score, saved-choice replay, returning
curves, rigid frame changes and repeated samples, plus existing future-access/
support/deposition tests. Full Stress01 native run66 is already in progress
under its loaded66 scheduler; this scheduling correction needs subsequent
actual native continuation/reproduction and independent verification. No full
model claim. Limitations: section-centre movement estimates front progression
and can respond to asymmetrical section growth; future probing remains finite
and advisory rather than globally optimal collision-route proof.

## 2026-11-16.66 — alternative library tessellations for rejected field charts

Previously a numerically valid TetGen mesh could exhaust all deformation
candidates and immediately stop the model. In the actual Stress01 continuation,
working-precision rank recovery replaced a161-cell mesh containing one planar
boundary tetrahedron; the resulting field failed attachment ordering. An exact
proper coordinate permutation produced a fully prepared chart in42.32seconds.
This is geometry evidence, not a completed physical slice.

RotationField now tries the original library coordinates followed, only after
specified geometry failures, by the cyclic permutations(x,y,z)->(y,z,x) and
(z,x,y). For permutation matrix P, TetGen receives v'=P v; every returned
point is restored with v=P^T v' BEFORE deformation, substrate, normals, mapping,
or machine calculations. These are proper rigid permutations, with no new
hardware axes, source displacement, source-specific branches, or cell removal.
Different library tessellations may therefore provide different valid finite
element charts on the identical conditioned boundary. All original rank,
volume, determinant, hemisphere, support-order and subsequent physical checks
are mandatory on every attempt. Only FIELD_DOMAIN_CONDITIONING, FIELD_FOLD,
FIELD_NORMAL_CHART, FIELD_SUBSTRATE_ORDER, FIELD_SUBSTRATE_CHART and
FIELD_CELL_NORMAL trigger this search. Process, time, cell-limit, cancellation
and other errors retain their original classification and are not retried.

The three attempts share the original native-meshing time allowance:
remaining := remaining - elapsed_native_call, including its internal recovery
and I/O. FE solve time is not charged to the native-mesher allowance. Exhaustion
keeps the final geometry failure with all attempted variant codes; it proves
no machine infeasibility. The existing path-prefix hash is NOT bypassed:
changed prepared geometry requires a fresh run rather than silently accepting
instructions produced for another chart.

Files:field.py,meshing.py,algorithm.py,tests/test_field_mesh_variants.py,
tests/test_meshing_process.py. Validation: exact coordinate round trips and
source immutability, shared allowance, bounded attempts, preserved resource
errors, existing native-mesher checks, captured actual chunk and fresh full
Stress01 run. Limitations: a finite tessellation search may still fail; it
does not repair every partition, guarantee global pose optimality, or certify
an entire model. Full source-fidelity/material/motion verification is required.

Every core change must receive a dated entry here: the cause, previous behavior,
new equations or decisions, validation, and limitations. Runs record the
algorithm revision in `session.snlog` and the first `events.jsonl` record;
completed programs retain it in their statistics. Help opens this document.
Source attributions remain in code and in the provenance document.

## 2026-11-15.65 — reduce repeated actual-material collision arithmetic

Fresh62 Stress01 passed the earlier47-49 failures but stopped in chunk004/
layer46/path352/point51,111637commands. Faithful pending-segment reproduction
uses225338actual prior beads, frozen225089-bead foundation; it finds a valid
bed rotation/upright head route in29.81seconds, just below30seconds. Profiling
attributes25.38seconds to868 actual-material certificates, including18333
256-bead batches (~4.7million repeated bead array conversions),20.34seconds
in batch projections,5.81seconds constructing arrays. No IK impossibility found.

MaterialSupport now packs its existing append-only (centre,axes,half-dimensions)
tuples into contiguous arrays once, extending only new rows. Power-of-two
capacity gives amortized linear packing and capacity below twice the bead count
(minimum64). Frozen views share that cache but every query checks its original
bead-id prefix; advanced indexing returns copies. Bulk restoration, translated
material and newly appended beads fill the same exact values. The append-only
storage assumption is the existing frozen-support contract; replacing/truncating
the list resets its cache. No arrays are persisted and no future bead can become
support through this storage change.

Before full separating-axis projection, test the component's existing local-Z
axis in part coordinates. Both primitive and capsule projections use the SAME
support functions, including the unchanged24-cylinder cone enclosure and the
same clearance+1e-8mm guard. Beads already separated on this axis need no other
plane; unresolved beads retain the full existing seven-direction search. This
is hierarchical evaluation of an existing disjunction, not a new clearance
rule, larger tolerance, reused collision acceptance or removed validator.

Files:support.py,material_collision.py,algorithm.py,tests/test_material_collision.py,
tests/test_deposition_support.py. Validate cached values/order/append/copy/bulk/
frozen-prefix isolation, actual rotated primitive overlaps and proxy false hits,
independent deposition checks, captured segment profiling and native continuation.
Limitations: cache adds RAM proportional to actual beads; all prior sampled
collision/support and bounded machine-search limitations remain. Full model
completion and independent source-fidelity validation are still required.

## 2026-11-15.64 — recover numerically rank-deficient tetrahedral domains

An actual37.059mm3/268-face Stress02 research partition produced a generic
Singular matrix exception in the build covector solve. Capturing the failing
cell300 showed ORIGINAL edge-matrix condition1.923e16, despite its nonzero
floating determinant; explicit inverse-J condition2.588e16. Solving the
original matrix directly instead of the inverse-J does NOT repair this: it
returns gradients~1e14 with residual~0.012mm. Do not hide the numerical domain
failure with an algebraically equivalent solve or by dropping the cell.

After existing finite/index/volume checks, compute singular values of each
original tetra edge matrix E. Require sigma_min > 3*eps_float64*sigma_max,
the standard working-precision rank criterion for a3x3matrix. This is invariant
under unit scale and translation; it is a numerical geometry requirement,
not a machine/posture/feature-size cap. Preserve rejected domain/singular values
and retry the IDENTICAL boundary with the existing normalized-quality worker
mode. All original cell/Steiner limits, domain volume/orientation checks and
the ORIGINAL shared meshing deadline remain. Never discard the bad cells.
Track attempted modes (quality,unrefined,normalized-quality) to prevent cycles
when quality refinement hits a cap and unrefined recovery is already rejected.
An exhausted cycle raises FIELD_DOMAIN_CONDITIONING, geometry preparation,
machine printability undetermined. Other native failure classifications remain.

Files:meshing.py,algorithm.py,tests/test_meshing_process.py. Validation: injected
nonzero-volume rank-deficient cell amid a valid cube, identical-boundary
recovery without increased limits, repeated bad outputs terminate after bounded
modes, native cancellation/timeout and existing mesher tests; repeat the actual
captured268-face chart. Remaining limitations: passing the numerical-rank test
does not guarantee a well-conditioned FE solve; all field/motion/support/fidelity
checks still apply. No complete model claim follows from domain recovery.

## 2026-11-15.63 — classify exactly cancelled normal proposals geometrically

Opposing equal-weight incident normals can sum to exactly zero. Previously
strict unit-vector normalization raised a generic ValueError before the
forward-cone search could classify this geometry. Retain a zero initial
proposal when the weighted average magnitude<=1e-12; otherwise normalize
as before. The existing LP and maximin proposals still try to find a shared
forward direction, and ALL incident cell dots are rechecked against the
unchanged1e-6 forward threshold. A genuinely opposing cone remains rejected
as FIELD_NORMAL_CHART, never accepted using its zero proposal. This does not
prove anything about machine reachability or change the permitted nozzle domain.

Files:field_normals.py,algorithm.py,tests/test_normal_conditioning.py. Regression:
both biased and exactly cancelling opposing normals remain unresolved without
a normalization exception; existing conditioning/spacing/underside checks.
All revision62 limitations remain, including incomplete global chart search.

## 2026-11-15.62 — condition weak shared normal interpolants

Actual Stress01 source60/path497 had1860points and prepared height25.6973mm
for nominal0.4mm. In cell137 the build-coordinate gradient has magnitude1.2304,
but its dot with the volume-averaged normal is0.015566: the averaged normal is
almost perpendicular to the layer advance. h=delta_z/(gradient.normal) therefore
inflates the bead height by almost80 times relative to the cell-gradient normal.
This is a field-normal interpolation problem, not evidence of insufficient axes.

Keep the existing coherent-hemisphere construction. At vertices whose minimum
incident cosine is below0.5, propose the spherical maximin centre: maximize t
subject to n_c.v>=t for every incident unit cell normal and ||v||^2<=1. Solve
the four-variable convex problem with SLSQP, analytic derivatives, at most100
iterations. Normalize only a successful nonzero solution and retain it ONLY if
its recomputed minimum cosine improves the old value and exceeds the existing
1e-6 forward-chart threshold. Otherwise retain the original proposal. Recheck
all incident cosines afterward; empty forward hemispheres remain failures.
The0.5 value triggers a conditioning attempt; it is NOT an acceptance threshold
or a nozzle-angle cap. No admissible machine posture is removed. All fold,
substrate/layer ordering, spacing/underside/chord and physical motion checks
remain active. Vertex incidence uses a sorted index rather than scanning the
entire mesh for every conditioning attempt. Source mesh and inverse position
map remain unchanged for a given accepted deformation; candidate selection
can change when improved normal interpolation makes a previously invalid
candidate coherent. Prepared-path hashes therefore change and old branch
prefixes must not be silently accepted as regenerated identical geometry.

Files:normal_conditioning.py,field_normals.py,algorithm.py,tests/test_normal_conditioning.py.
Actual staged-domain experiment source60/path497 passes ALL existing field/
mapping gates in4.42seconds, reduces maxheight25.6973->0.68228mm and1860->377
points. This is geometry-only, not a completed model. Regression checks cover
strong volume bias, order invariance, already well-conditioned normals and
an impossible opposing cone. Fresh native model testing and independent full
job verification remain required. Limitations: local interpolation conditioning
cannot repair a genuinely folded chart or empty forward cone; sampled mapping
and SLSQP numerical limitations remain. There is no global optimum claim for
the complete machine route.

## 2026-11-15.61 — identical cone envelope with smaller projection arrays

Actual source49/path373 recovery profiling attributes7.62/12.92seconds to
actual-bead separating certificates, including4.58seconds in batch projection.
The cone certificate formed arrays with24 entries per candidate direction to
project its SAME existing24-cylinder enclosing union. Slice j has midpoint
z_j=-H+(j+.5)H/24, radius R_j=(j+1)R/24 and halfheight H/48. For direction n,
the interval endpoints offset.n+n_z*z_j +/- (|n_xy|R_j+|n_z|H/48) are AFFINE
in j. Their min/max over j=0..23 equal min/max of j=0 and23 exactly. Evaluate
those endpoints directly, eliminating the24-fold arrays. All query bounds,
primitives, clearances, candidate directions, registrations and fallback
collision decisions are identical. This does not replace the enclosing union
with a smaller ideal cone or skip any candidate bead.

Files:material_collision.py,algorithm.py,tests/test_material_collision.py.
Validation: independent all24 scalar cylinder projections across1799 random/
axial directions and three extreme aspect ratios; existing rotated overlap,
foreign-material and recovery checks; repeat actual captured segment profile.
Limitations: floating arithmetic remains guarded by the existing1e-8mm margin;
all previous sampled collision/sweep limitations remain. No full-model claim.

## 2026-11-15.60 — physical boundary densities for roundoff flow bounds

The real revision59 continuation PASSED source58/path471 and reached source60/
path497. A connected numerical interval had source arc 5.778e-10mm, mapped arc
6.606e-9mm and E=8.478e-10mm; its bound incorrectly assumed the unwarped
nominal filament/mm despite a nonunit field Jacobian. Keep the source/mapped
arc bound b and exact flow transfer. Replace only the flow bound with
E_run <= b*max(nominal_density,E_left/L_left,E_right/L_right), using the nearest
retained edge on each available side. Nonfinite densities fail. A high-flow
spike unsupported by its boundary densities still fails; real collapsed source
spans and long connected mapped arcs still fail. All receiving moves undergo
ordinary physical checks. The bound applies to omitted PATH geometry; filament
is redistributed uniformly over its receiving move, so its spatial movement
can span that receiving edge. No claim that material relocation is <=b is made.

Files:path_roundoff.py,algorithm.py,tests/test_degenerate_paths.py. Validation:
nonunit-density inverse-map counterexample, isolated versus connected intervals,
excess-flow spike, actual source60/path497 preparation and native continuation.
Remaining limitations: scalar density approximation at field boundaries,
floating arithmetic, and sampled physical validators; full quality verification
is still required. This is not a full-model completion claim.

## 2026-11-15.59 — conservative flow across isolated roundoff intervals

The actual from-zero revision53 Stress01 run reached source58/path471, then
mistook the SUM of eight isolated numerical inverse-map interval clusters for
one collapsed path. Their total mapped arc was 1.194095e-8mm, but each cluster
was below 5.259e-9mm and the complete wall is 17.715mm. Previously the aggregate
guard rejected this; paths below that aggregate guard silently lost their tiny E.

Define b=min(1e-8mm,chord_tolerance/4,position_tolerance/4). For EACH connected
sub-resolution interval require source arc <=b, mapped arc <=b, and filament
<=b*nominal_filament_per_mm. The arc bound also bounds the omitted interval's
distance from its retained boundary. Nonlocal clusters cannot accumulate into
a false whole-path collapse. Transfer their original Jacobian-weighted E to
the immediately following usable edge, or preceding edge at the tail; zero the
omitted E so total assigned E is conserved to floating arithmetic. Record every
transfer. All actual IK/interpolation, flow-width, collision and frozen-foundation
support validators still run on the receiving moves. No geometric source edge
is moved, no normal/height marker is compacted, and no field tolerances change.
Source edges collapsed over a meaningful distance, long connected chains of
tiny edges, or excessive E still fail. Entire paths below b keep the existing
roundoff-only omission policy; this is not a general geometry repair.

Files:path_roundoff.py,planner.py,algorithm.py,tests/test_degenerate_paths.py.
Validation: adversarial isolated versus connected collapsed intervals, high
Jacobian flow, duplicate/whole collapsed paths, actual saved 683-point wall
and native continuation. Limitation: transferred flow is spatially displaced
by at most the connected interval bound; ordinary sampled motion/support and
floating-point arithmetic limitations remain. No complete model claim follows.

## 2026-11-15.58 — preserve varying physical height during instruction generation

The repeatable source48/path363 failure is NOT an IK impossibility. Actual
held and normal-aligned poses pass collision and length checks. Prepared field
heights increase0.216955->0.235179mm, but execution substitutes one0.226067mm
average for the entire edge. That scalar fails2/5 contact samples although the
linear prepared profile passes5/5. Four subintervals with upper endpoint height
pass every contact sample; approximation error<=0.004556mm. Contact tolerances
and source-path foundation were unchanged throughout this experiment.

For a prepared variable-height edge h(u)=(1-u)h0+u*h1, choose
N=ceil(|h1-h0|/tau), tau=.25*min(.03,nominal_layer_height*.05), minimum1.
Each interval uses H=max(h(u0),h(u1)), so0<=H-h(u)<=tau relative to the
prepared linear profile. Position and original reference normal interpolate
the SAME prepared edge; final endpoint/reference are retained exactly. All
pieces call ordinary print_segment and its full physical validators; no support
or collision result is assumed. Frozen support still precedes the ENTIRE
original path. Regular constant-height/analytic paths remain on their ordinary
route. More than4096pieces is a geometry preparation/search failure, not proof
that the machine cannot print the model.

Conserve original per-edge extrusion exactly within floating-point arithmetic.
Allocate by F(u)=[2*J0*u+(J1-J0)*u^2]/(J0+J1), Epiece=Eedge*(F(u1)-F(u0));
assign the final floating residual to the final piece. Each command still
computes physical width from its actual arc length, height and E. This replaces
an unbounded scalar-height bias with a bounded piecewise-constant approximation;
it does not claim exact continuous bead shapes. Original field preparation
approximation and sampled machine checks remain limitations. Height-profile
context is journaled for terminal reproduction, outside Instruction context.

Files:height_profile.py,planner.py,algorithm.py,tests/test_height_profile.py.
Validate real sloped/overhang prior material where mean height fails but the
bounded pieces pass without self-support; total E, source endpoints and height
error bounds; actual captured full source path and native model continuation.

## 2026-11-15.57 — deterministic contact witnesses across recovery index layouts

Contact-witness seeds were sorted only by Euclidean distance. Rtree traversal
order is unspecified and changes between incremental insertion and packed bulk
recovery. Equal-distance bead centres could therefore yield different bounded
proposal streams for identical material. This is a reproducibility defect,
not evidence that any particular physical model is unprintable.

Sort by (distance, append-only bead id). Retain the same128-bead bounded seed
collection, lazy witnesses, actual contact/volume/collision checks and quality
objectives; no tolerance or permitted pose change. Files:support.py,algorithm.py,
tests/test_deposition_support.py. Validate equal-distance opposite-side material
with reversed spatial-index iteration; proposal sequence must be identical.
Continue actual native runs; this tie fix alone is no full-model success claim.

## 2026-11-15.56 — journal full pending-segment search context

Historical edge probes reconstructed real material and frozen source-path
foundation, but assumed no nominal SupportedPath and no contour fallback.
The actual source47 wall HAD a nominal supported-path assessment: restoring
that changes witness proposal ordering and takes8.03sec rather than3.03sec.
Neither alone explains every native timing difference. Native55 is now past
the failed47point; retain real-run validation, never call a probe full success.

Add pending_segment.search_state: field/fallback/retraction flags, physical
edge thickness, original start-normal reference, analytic curve, complete
SupportedPath assessment, actual frozen support-prefix bead count, live bead
count, sphere count and exact-geometry registration/count. Diagnostic tools
can restore the actual search context and assert matching frozen foundation;
older logs retain explicit reconstruction fallback. No geometry, proposal,
acceptance, deadline, physical tolerance or recovery-boundary decision changes.
Files:planner.py,algorithm.py,diagnostic probe_failed_segment.py. Validation:
normal production print_segment writes these through the existing typed state
serializer; subsequent native replay/probes remain authoritative. This adds
forensic state, not a stored exemption from current physical validation.

## 2026-11-15.55 — retain actual-solid checks after bulk recovery

Native54 stops at a NEW source47/chunk003/contour356/point27 search deadline,
68369commands. Exact saved-material/current-source-path probe passes3.03sec.
While54 was running, the implementation gained streaming256-bead certificate
batches and a guard disabling incomplete bulk-loaded indices. That guard also
made incremental registration unavailable DURING recovery: without an explicit
registration after finish_bulk_load, subsequent commands could permanently
fall back to enclosing spheres. Retain the initial completeness flag before
bulk recovery; re-register only after rebuilding the entire known prefix's
bead index. Foreign occupancy never becomes registered accidentally. Frozen
support prefixes cannot register as complete collision geometry.

Certificate batches preserve EXACT interval mathematics/clearance; stream the
Rtree iterator in256-bead groups, audit checkpoint each batch, stop on the first
unresolved bead. This bounds memory and avoids evaluating every bead after a
collision remains unresolved. No geometric tolerance, physical rejection,
posture objective or permitted motion changes. Files:planner.py,collision.py,
material_collision.py,algorithm.py,tests/test_material_collision.py. Validation:
9 material tests pass6.14sec incl complete/foreign bulk restore;11 material+
real saved-log recovery checks pass14.94sec. Cached sphere-only/unbatched
comparisons isolate effects; full native continuation remains authoritative.
Neither a successful edge nor recovery is a full-model claim.

## 2026-11-15.54 — certify actual bead separation before sphere rejection

Actual source59 branch-arrival493 diagnosis: upright withdrawal1.5mm yields
512 sphere/nozzle hits with radii~2.34mm, yet ALL1409 nearby actual flattened
bead prisms have separating planes; smallest certified gap1.207mm. Arm has
zero nearby beads. Sphere-only occupancy falsely traps the departure. An
artifact-only actual-solid certificate makes the ENTIRE failed original path
pass6.67sec with existing support/fidelity checks, versus60sec arrival timeout.

Keep existing sphere indices/envelopes and ordinary collision rejections. ONLY
when an enclosing sphere would reject, permit a positive disjointness proof
against ALL actual live beads whose exact AABBs touch the component box expanded
by clearance. Test bead axes, component axes and centre difference as candidate
separating planes. Capsule-prism projection radius is L|a.n|+r*hypot(a.n,b.n)
+H|c.n|. Tool projections are exact sphere/cylinder, union of the EXISTING24
enclosing cone cylinders, or enclosing box for box/custom mesh. A bead passes
ONLY if some normalized plane has interval gap>configured clearance+1e-8mm.
EVERY nearby bead must pass, in256-bead batches with audit checkpoints; unresolved cases retain the old rejection. Missing
separating axes cause false rejection, never certified acceptance. No contact
exception or physical clearance is enlarged. No continuous sweep claim.

Registration is explicit and tracks total sphere count. Planner registers
initial empty geometry and updates only after adding corresponding actual
normal/height/width beads. Bulk recovery disables geometry queries while the
index is incomplete and re-registers only after restoring the entire known
prefix and rebuilding its index. Frozen support prefixes cannot be registered.
Extra sphere-only/hypothetical/foreign occupancy
invalidates registration; assumed-solid worlds use the original conservative
checker. No source-mesh outline is substituted for deposited material. A
sphere-only axial rejection becomes unknown when actual geometry is registered;
full component checks still decide. Advisory sphere clearance remains a lower
estimate. Existing sphere coverage/normal sampling limitations are unchanged;
this refines false rejections, not a claim of complete collision detection.

Files:material_collision.py,collision.py,planner.py,algorithm.py. Validate
wide/flat false-positive example, real intersections, foreign-sphere fallback,
tilted bed/components and saved actual arrival; run full model and independent
command/material replay. Final verifier must rebuild actual bead solids from
commands independently, not trust planner flags. No full Stress success yet.

## 2026-11-15.53 — fair routing attempts across rigid arrival families

Actual cached52 arrival493 trace proves every attempted goal has the SAME
canonical bed/head orientation, differing only in Euler windings. Repeated
bounded RRT consumes the60sec arrival deadline before any new geometric pose
gets tried. Start pose is clear; no self-collision diagnosis applies.

In travel_to, retain equivalent wrist windings in a deferred queue keyed by
EXACT detector-proven nominal Rbed/Rhead and XYZ bytes. First route one representative
from each newly encountered rigid endpoint family. Unknown/generic endpoints
retain their ordinary order. Do not discard aliases or reuse a route rejection:
after distinct-family proposals, try every retained winding; flush deferred
ideal-pose attempts before trying a nonideal golden-cost posture. No rounding,
new acceptance, tolerance, normal-angle limit or unreachable-machine claim.
This changes finite search allocation, not feasible space or global proof.
Files:planner.py,algorithm.py,tests/test_routing.py. Validate second-family
access before aliases, eventual alias retry, existing geometric preference
regressions, and actual cached failed arrival plus native Stress01.

## 2026-11-15.52 — compose compensated rotary motion and branch translation

After49 passes the original source58/contour471/point550, native Stress01
reaches a NEW sibling arrival at chunk004/source59/contour493. Its real-state
probe spends50.5/60sec in12 generic9D RRT calls;2199 rejected sweeps hit nozzle
and printed material. Existing fixed-TCP compensation only applies when the
whole arrival has coincident TCP endpoints. For different endpoints, unchecked
XYZ/rotation mixing can still cut into a branch.

For the proven wrist propose two additional checked sequences: rotate at P0
then translate to P1 with destination rotations; or translate at start rotations
then rotate at P1. Compute intermediate XYZ exactly from Rbed*P-Rhead*TCP,
check limits/endpoint collision, and reject the translation leg first if its
ordinary full sweep fails. Project/check the rotary portion using49's finite
recipes and unchanged joint-linear sweep. Only return a wholly checked route;
do not append commands during search. Ordinary offsets/parks/RRT remain if
these recipes fail. No global completeness claim, no posture/tolerance changes.
Files:planner.py,algorithm.py,tests/test_routing.py. Validate real machine and
material regression, blocked route fallback, and failed saved arrival probe.

## 2026-11-15.51 — contact depends on the material solid, not bead centres

Fresh Stress01 prefix74308 independently failed two samples on wall69184-69304.
Every raw commanded sample passed against the planner's frozen material.
Reconstructing verifier material confirmed that the SAME query passed planner
material and failed verifier material, even with minimum5 FK samples. A local
6213-command witness experiment found contact when only the centre-side filter
was omitted. The centre filter is not invariant under splitting/coalescing:
an elongated bead may cross a support plane while its centre lies above it.

Replace centre-side rejection with a necessary whole-solid bound. For capsule
prism centre C, axes (a,b,c), half length L, radius r, half height H, query
underside P and unit normal n, extent E=L|a.n|+r*hypot(a.n,b.n)+H|c.n|.
Reject for being above only when (C-P).n-E>contact_tolerance. This is its exact
minimum projection; a centre above the plane alone proves nothing. The SAME
analytic closest-point and inscribed slab-witness tests must still establish
axial/lateral contact. No physical/contact tolerance, material scope, bridge
permission, collision rule, or quality objective changes. Frozen paths remain.
Files:support.py,algorithm.py,tests/test_deposition_support.py. Validate actual
saved query, splitting/coalescing and rotated solid counterexamples, outside
slab rejection, existing material tests, then independently recheck full prefix.
This fixes a representation-dependent rejection, not a proof of full slicing.

## 2026-11-15.50 — resolve steep continuous inverse charts without relaxing fidelity

An exact experimental partition of the user's Stress03 geometry failed at
depth24 over a 0.399 micrometre mapped interval. Chord error was only
1.46e-15mm, but normals changed enough to leave 0.02264mm bead-height error.
The chart is continuous and further subdivision resolves it: the SAME domain
prepares successfully with depth40 in22.48sec. Previously the fixed depth24
bound mislabeled this resolvable steep chart as MAPPING_TOLERANCE.

Increase the inverse-path bisection bound to40 and explicitly stop if floating
point midpoint equals either endpoint. All existing midpoint chord, height
and underside inequalities, one-sided height discontinuity safeguards,
support/fold checks, and audit/deadline checks remain unchanged. No tolerance
or normal-angle cap changes. This is bounded search, not a convergence proof;
unresolved charts still fail geometry preparation with machine printability
undetermined. Files:field.py,algorithm.py,tests/test_field_underside.py.
Validate narrow continuous normal/spacing transitions requiring >24 splits,
existing inverse/spacing regressions, and real saved partition preparation.
The partition remains experimental: this does not establish whole-model
Stress03 printability or install partitioning in production.

Revision49 validation:57 routing/geometric/deposition checks pass38.59sec.
Real latest Stress01 failed-edge probe passes2.85sec with all checks intact.
Fresh-origin saved-state full native continuation running; no full success yet.

## 2026-11-15.49 — compensate carriage position during fixed-TCP reorientation

Latest point550 route traces show EVERY attempted start pose is clear, while
most rejected sweeps collide nozzle/printed material. A fixed-TCP endpoint
does not imply a fixed-TCP joint interpolation: linearly interpolated carriage
coordinates bow away from P as Rbed/Rhead change. Generic9D travel search has
little guidance toward this constrained rotary motion.

For the detector-proven rigid wrist ONLY, when both endpoints have the same
actual part TCP within1e-8mm, first propose direct rotary interpolation and all
6bed-axis orders with head-before/head-after variants. At each <=min(2deg,
collision_step_deg) rotary knot solve EXACT carriage coordinates
q_xyz=Rbed(q_rot)*P-Rhead(q_rot)*TCP. Check configured limits. Recursively
project midpoints until actual FK quarter/mid/three-quarter part-TCP errors
are <=min(position_tolerance,chord_tolerance), with depth12/4096-waypoint
bounds and the existing parent deadline. Return the original destination
joint coordinates exactly. Order this finite recipe set by configured travel
time score; every connecting firmware joint-linear segment still passes the
UNCHANGED full machine/material sweep. This is sampled fidelity/clearance,
not a mathematical continuous/global route-completeness certificate. Generic
machines and differing-TCP travels retain ordinary withdrawal/park/RRT search.
No material is deposited during reorientation; original source normals, flow,
frozen support and pose-quality objectives remain untouched. Files:planner.py,
algorithm.py. Validate a real-FK/material counterexample where a joint-linear
endpoint reorientation hits a bead despite clear endpoints, rejection of
blocked paths/limits, retained independent-side parking tests, and actual
latest saved-state/native Stress. No angle/height/inversion cap is introduced.

## 2026-11-15.48 — compose withdrawal, parking and independent approach

The newest source58/contour471/point550 still times out after47's99 regressions
pass: actual source-edge profiling spends most time in repeated generic travel
searches. Existing local routes require the SAME part-space withdrawal vector
on both sides and rotate near the part. Existing remote park routes require
lifting along tool-up first. They never combine a lateral-only escape with
remote parking, nor allow different clear withdrawal/approach directions.

Retain existing direct/short routes first. Before generic joint-space RRT,
independently find checked start->withdrawal->park_start and
park_end->approach->destination paths among the existing sampled offsets/lifts,
including direct-to-park legs. At each existing remote station, test direct
rotation and all6bed-axis permutations with head-before/head-after variants;
use actual destination joint values (arbitrary partial angles). Choose lowest
time-score route in this bounded composed candidate collection. No claim of
global path completeness/optimality. Exact ordered-endpoint sweep results are
memoized ONLY inside this read-only routing call with unchanged contact data,
world and collision settings; no reverse/rounded/cross-material reuse. Repeated
legs therefore share the same already-evaluated strict sweep, not an acceptance
assumption. Collision occupancy remains live across calls. All return legs,
head/bed intermediates and machine limits retain ordinary full checks. No-op
waypoints are omitted. Files:planner.py,algorithm.py. Validate distinct-sided
withdrawal/park graph, blocked-leg rejection and actual latest saved-state
foundation/material, then full native model. Golden pose costs and unrestricted
posture domain, frozen source-path support, flow and source fidelity remain.

## 2026-11-15.47 — shape-aware primitive material broad phase

Latest exact point550 profiling still spends27.9/30.1sec in14 withdrawal
routes,13.4sec collecting nearby material. Its active primitives do not meet
44's slender-box threshold: a cone's enclosing-box sphere gathers much material
below/beside its narrow tip before exact shape testing discards it.

Sphere primitives use their exact centre/radius. A cylinder is covered by
n=min(8,ceil(h/(2r))) axial slab balls (at least1), each radius sqrt(r^2+(h/2n)^2).
The existing cone distance is the union of24 enclosing axial cylinder steps.
Group those into8 consecutive slabs; each ball uses the group's largest step
radius and its half-height, so it encloses ALL three cylinders. Include the
primitive offset and actual full component-to-part rigid frame. Inflate all
balls by maximum bead radius+machine clearance+optional advisory margin+1e-8mm
broad-phase roundoff. Query their exact union in the same KD forest, with
per-ball radii and unindexed tail. Other shapes retain44's box cover. The
triangle inequality proves every potentially intersecting bead sphere is
retained. Exact signed-shape distances, local bounds, contact exemptions,
component-pair collision and swept-motion samples remain unchanged.
Files:collision.py,algorithm.py. Validate variable-radius KD union, rotated
sphere/cylinder/cone coverage against the actual distance predicate, full pose
decisions vs original single-ball query and actual saved-state/native runs.
This changes computational candidate selection only, with no physical safety
or fidelity relaxation. It is geometry-type based, never model based.

## 2026-11-15.46 — canonical soft preferences for equivalent Euler windings

Native45 re-plans beyond the independent support failure and its61110-command
prefix PASSES the unchanged actual-FK support verifier, then later times out
at source58/contour471/point550. Route profiling exposes expensive winding
attempts. The fourth SOFT source-normal preference was recomputed from each
Euler alias's FK; last-bit sin/cos differences at nonzero source angles could
outrank travel time even for the SAME intended rigid endpoint family.

Candidate retains actual orientation_error and actual three golden costs.
For detector-proven wrist keys containing exact nominal Rbed/Rhead bytes, add
a separate orientation_preference=angle(Rhead*ez,Rbed*n_source). Equivalent
windings of that same family therefore have identical soft preference; travel
time/transform counts can break their ties. Different geometric orientations
retain their true distinct preferences, with no angular bins/caps. Unsupported
keys use actual errors. Apply when preferred contact or spatial-contact
families are re-labelled against original source normals. Actual FK reach,
orientation/tangent eligibility, aligned-support, full motion/support, volume,
source fidelity and collision checks are UNCHANGED. Golden three costs are
still actual FK values with their existing numerical-zero policy. This is not
a canonical-pose collision acceptance cache. Files:kinematics.py,quality.py,
planner.py,algorithm.py. Validate real equivalent-winding ordering vs time,
distinct source-normal preference, existing geometric priorities and exact
latest saved foundation/material followed by native continuation. Fresh45 full
original-model run remains independent evidence and is not silently patched.

## 2026-11-15.45 — support cannot be created by subdividing the same wall

Independent actual-FK verification of native40's76947-command completed-path
prefix fails instructions57037–57177:168/830 wall samples across0.079mm lack
earlier-contour substrate. Exact cached material with instruction-owner
provenance confirms42 commands have raw FK samples unsupported before that
contiguous path, while every command passes after adding its own path's earlier
subdivisions. This is not an IK/axis finding and not a verifier interpolation
artefact. Do NOT reuse the later prefix as a validated print. Original runs
remain preserved; continue from a completed boundary before57037.

At entry to each original prepared path, freeze support material B0 as the
prefix of previously deposited beads. All proposed contact normals, aligned
support screens, commanded check_path and check_motion queries use B0 for the
whole path, including all recursive subdivisions and intervening air routes.
Actual deposition still updates live beads/collision occupancy immediately;
the NEXT source path receives those beads. Straight-fill bridges still require
their existing two anchors, span/straightness and role gates; wall bridges
remain forbidden. The source path's geometric definition, not its instruction
sampling, now determines substrate eligibility. Full-sphere posture search,
golden objectives, physical dimensions, flow and positional fidelity remain.

Implement a read-only view sharing append-only R-tree/bead storage, filtering
all queries by the captured bead-count prefix. Its optional planar STR-tree
queries filter by captured per-layer counts (including cache invalidation and
eviction); diagnostics use that same prefix. No full bead/index copy per path.
Nested analytic-path adaptation retains its enclosing support view. Standalone
single-source-edge checks retain live earlier material unless a source-path
view is supplied. Files:support.py,planner.py,algorithm.py. Validate frozen
planar/general queries, new-cache keys/eviction, contact witnesses, subdivision
invariance and real failed contour. Independent verifier is UNCHANGED. Whole
model completion remains blocked until both actual planning and independent
support/fidelity validation pass; this tightens support rather than relaxing it.

## 2026-11-15.44 — conservative slender-component broad phase

Native43 passes the old stop and later times out at source58/contour471/point550.
Profiling the old exact point220 spends17.1/30.2sec in13 withdrawal-route calls,
including7.5sec collecting material neighbours. A single sphere enclosing a
long thin arm includes much unrelated material before its exact box/shape test.

For box half-extents a>=others and c=sqrt(sum(other_half^2)), if a>2c and c>1e-12,
partition its long interval into n=min(8,ceil(a/c)) equal slabs. Each slab lies
in a ball of radius sqrt(c^2+(a/n)^2). Transform their centres through the actual
component-to-part rotation; enlarge each by maximum deposited-bead radius,
machine clearance, optional advisory margin and1e-8mm broad-phase roundoff.
Any bead sphere intersecting the component box must intersect at least one
such inflated ball (triangle inequality). Query the EXISTING KD forest in one
batch and union indices per block; handle its unindexed tail too. Degenerate/
non-slender boxes retain the previous query. Exact component bounds, signed
shape distances, contact exemptions, machine pairs and sweep samples are
UNCHANGED. This narrows candidate sets, never final collision acceptance.
Apply to actual poses, axial-tool rejection and advisory future margins. Files:
collision.py,algorithm.py. Validate exact KD union with/without pending tails,
rotated-box/bead coverage, complete pose decisions against original single-ball
queries and exact saved failed-edge route/native continuation. No model IDs or
relaxed physical clearances. The1e-8 guard only adds broad-phase candidates.

## 2026-11-15.43 — try coherent continuation at the geometric lower bound

Native40 continues valid source58 instructions but some adjacent field samples
take14sec while producing only one extrusion each. If nominal contour contact
failed,38 searches new material-contact postures before even proposing a held
upright wrist. Yet a held-rotation translation may already attain(0,0,0) for
negative body height, world body angle, and TCP distance — the attained lower
bound of the user's three geometric objectives.

For detector-proven wrist, nonanalytic straight field edges, permitted free
heading and an ALREADY adjusted start posture (actual normal differs from the
original start reference beyond ordinary orientation tolerance), construct
q_xyz=Rbed*P-Rhead*TCP with unchanged rotary coordinates. Initial normal-aligned
bed poses retain their existing preference over a new degraded pose.
Only if limits pass and actual FK gives EXACT existing ideal_geometry score
(the established numerical-zero floors only), try it before optional posture
discovery. This is a continuation search-order tie among geometric minima,
not a proof of globally minimum travel time or all continuous IK solutions.
Do not elevate a tilted/wrong-position held posture. Source-normal deviation
remains permitted over the full sphere; final actual trajectory, original
source normals, bead envelope/flow, collision, material support and fidelity
must all pass. No acceptance is cached. Failed continuation falls through to
all existing families, including contact-first discovery. Analytic arcs and
mandatory tangent constraints retain their existing search. Files:planner.py,
algorithm.py. Validate nonideal-held counterexamples, no-search physically
supported upright continuation with adjusted source normals, unsupported held
continuation fallback, exact saved material and full native run.

## 2026-11-15.42 — avoid identical aligned-support screens for Euler aliases

Native40 passes the collapsed wall and continues source58 sibling branches,
but very short field moves spend seconds gathering many equivalent upright
wrist allocations. The preferred family's preliminary aligned-support screen
depends on the actual start, fixed proposed end, source-reference normals,
height/role/material state, and n=Rbed.T*tool_up. Within ONE read-only family
search every input except n is invariant. Memoize its Boolean result keyed by
the bit-identical float64 bytes of n. No rounding, endpoint quantization,
cross-call cache or material-history reuse. Different normals are tested
separately; every legal winding remains available to real routing. This screen
is NOT motion/support acceptance; final actual joint trace, bead volume,
collision and support checks remain unchanged. Files:planner.py,algorithm.py.
Validate true/false identical-normal screens, changed-normal isolation and
fresh material on a second search, plus exact saved-state/native continuation.
This is general repeated-input elimination, with no model-specific parameters.

## 2026-11-15.41 — distinguish chart ordering from tetrahedral folding

The recovered actual02 collar has positive-volume candidates, e.g. minimum
determinant ratio0.455 at0.125 strength, but its minimum build coordinate
-7.310mm is below the attachment minimum-4.045mm. Previous combined validity
report incorrectly called this FIELD_FOLD because no candidate passed BOTH
orientation and attachment-order gates. If some finite candidate has every
det(E_new)/det(E_old)>.05, but none reaches the layer-order test, report
FIELD_SUBSTRATE_ORDER and request a different partition/attachment chart.
FIELD_FOLD now specifically means all tested candidates fail the determinant
gate. Support-order and normal-chart diagnoses keep their existing priority.
This is diagnostic classification only: every acceptance threshold and machine
check is unchanged. Files:field.py,planner.py,algorithm.py. Validate the actual
saved candidate records, a reentrant planar-attachment domain, and existing
field regressions. No machine-axis or printability conclusion follows from
either geometry-preparation failure. Cylindrical/sector experiments remain
artifact-only until they pass physical preparation; no such fallback is installed.

## 2026-11-15.40 — retain field-height markers while coalescing tiny edges

Native39 passes the previous contact timeout, then stops on source57/contour458:
two redundant finite edges around a duplicate one-sided height marker total
1.91e-8mm, exceeding the existing aggregate skipped-length guard. The full wall
is17.28mm long; it is NOT a collapsed tiny wall. Previous compaction required
three heights to be constant within1e-10mm, rejecting even a linear height slope.

Instead require |h_b-((1-u)h_a+u*h_c)|<=1e-10mm with strict0<u<1 in source
space. Retain existing1e-12mm source/mapped collinearity and normal interpolation
checks, identical volume scales, and64epsilon relative source-volume residual.
Inverse-field preparation still verifies quarter samples against the actual
inverse map. At execution apply the same polyline certificate to already
prepared paths, so recovered archives need no mutation; the prepared polyline
is the reference there. Duplicate source nodes with one-sided height changes
cannot be merged. Compaction conserves the extrusion integral; the existing
aggregate roundoff-skipping guard stays unchanged. Collapsed real geometry still
fails, and original path signatures remain unchanged. Machine/support/volume
and motion checks remain mandatory. Files:field.py,planner.py,algorithm.py.
Validate the saved wall, linear-height/height-jump and noncollinearity cases,
volume conservation, degenerate-path failures and native continuation. This
handles roundoff subdivisions generally, without a model-specific tolerance.

## 2026-11-15.39 — batch the same exact material-contact geometry

Profiling the actual source56/point100 failed prefix assigns22.55/30.03sec to
material contacts, including28163 scalar inscribed-capsule slab constructions
(15.42sec) and28214 box slab constructions(5.95sec). This is repeated geometric
work, not evidence of a machine or material impossibility.

Batch64 candidate beads at a time. Generate the SAME eight box vertices/twelve
edges or132 inscribed capsule-prism vertices/198 edges, clip each against the
same two axial slab planes, project into the same orthonormal2D basis, then use
Shapely's vectorized multipoints/convex_hull/distance for each bead. Original
scalar routines remain as independent regression references. Return the same
union-of-qualifying-beads Boolean; no support footprint, capsule resolution,
height/lateral tolerance, below-centre rule, bridge allowance or physical
acceptance is relaxed. Batches bound temporary memory. Files:support.py,
algorithm.py. Validate random rotated box/capsule distances against scalar
geometry, supported/unsupported round-cap regressions, actual failed prefix,
then native model. This is a general library batching approach, no model IDs.

## 2026-11-15.38 — known contact first and preserve the approached endpoint

The source56/point100 exact-state scan finds a full-line-supported clear exact
endpoint among early contact witnesses, while ordinary nominal support tests
and the preferred family's unproven nominal-first query consume its allowance.
If the contour's nominal substrate proposal failed, visit the contact-witness
family before ordinary nominal candidates; within it defer the unproven nominal
normal until after the interleaved real-material witness/geometric streams.
Do not discard the nominal or general posture families. This is constraint-aware
search order, not a material acceptance waiver or a model-specific case.

When a checked air approach reaches a candidate's rotations at the actual start,
retain that SAME proposed endpoint and mode for ordinary revalidation from the
new pose. Previously it restarted all endpoint families and could abandon the
supported endpoint it just approached. All actual source-normal references,
target annotations, chord/fidelity, sweep, support and volume checks repeat;
no route or deposition acceptance is reused. Shared work/deadline limits stay.
Files:planner.py,algorithm.py. Validate witness-first search on failed nominal
substrate, single original-edge visitation, retained arrival goal, exact failed
edge and full native run. General geometry preparation remains separately tested.

## 2026-11-15.37 — cheap necessary feasibility before detailed material contact

Native35 passes source56 point97 but times out at point100 of the same contour.
An exact saved-material scan finds a supported/clear exact-target normal at
index5. The preferred family returns no candidate in its allowance: it evaluates
detailed contact for many normals whose ideal upright poses cannot reach or
whose nozzle/bed-arm is already obstructed. Reorder necessary filters before
the expensive contact query, including inside lazy witness generation via an
optional predicate. The compatibility contact-only API retains its old output.

For detector-proven rigid upright family Rbed*n=ez, Rhead*ez=ez, carriage
Z=P.n-TCPz; reject outside the configured Z interval (same1e-7mm analytic IK
roundoff guard). Apply the existing bed-arm obstruction proof and axial-tool
material rejection before detailed contact/IK. These exclude only the ideal
upright family; general nonideal/inverted postures remain in later search.
Final full-machine motion/contact/fidelity checks are mandatory, resource and
geometry tolerances unchanged. Files:planner.py,support.py,algorithm.py.
Validate predicate laziness/equivalent unfiltered witnesses, reach identity,
source56 real failed edge and native Stress, alongside general meshing fixes.

## 2026-11-15.36 — boundary-preserving recovery for resource and volume failures

The user's latest03 run20261115T071502-54f0083a fails chunk002 with63147
tetrahedra versus the unchanged50000-cell limit; its conditioned surface has
25526 triangles. The user's02 run20261115T071437-f713e5fc fails chunk002 after
native facet recovery:1132 tetrahedra total693.86942246mm3 versus source
693.87170900mm3, violating the existing1ppm/1e-6mm3 volume check. These are
geometry-preparation failures, not machine-printability findings. Isolated
library-policy trials on the EXACT saved/conditioned boundaries show normalized
unrefined TetGen with nomergefacet=True yields33231 cells for03 and1959 for02,
with relative volume errors around1.7e-16 for both. Ordinary unrefined recovery
either errors(03) or merges facets and changes enclosed volume(02).

After a quality mesh exceeds the configured cell budget, retry ONCE on the same
input surface without optional quality refinement, using normalized coordinates,
epsilon1e-12 and preserved input facets. Use the same facet-preserving policy
for existing normalized native-error recovery. Invalid volume/degenerate output
from the first attempt also gets this single alternative before final failure.
Reuse the original total native deadline and Steiner/cell settings. Preserve
rejected-domain and cell-limit diagnostics. Do not change source vertices/faces,
raise budgets, loosen volume tolerances or bypass subsequent FEM/deformation/
inverse-map/topology/contact checks. A second failure remains a classified
geometry failure. Files:meshing.py,meshing_worker.py,algorithm.py.
Validate process/cancellation/final-limit behavior, exact failed domains, varied
synthetic solids and all field-required chunks of02/03. A valid tetrahedral
domain alone is not a sliced or printable model. General policy has no model
identifiers, dimensions or geometry-specific constants.

## 2026-11-15.35 — subdivision must not starve an unvisited pose family

The34 lazy-witness change passes66 regressions but the exact source56 edge
still times out. Instrumentation shows preferred contact search is NEVER called:
ordinary endpoint candidates record a possible subdivision, then the1sec reserve
break exits their generator before reaching its later contact-pose family.
Every child repeats the same ordinary families and the original supported
negative-part-Z witness is never tested. No axis or material impossibility is
established by this search scheduling failure.

Track whether the ordinary generator actually visits preferred contact search.
Before root-level subdivision or positional compensation, try an unvisited
preferred family once at the ORIGINAL source edge under its existing optional
deadline. Returned candidates go through the same ordinary motion checks via
forced proposals; no acceptance is reused. Preserve all original source normals,
target, extrusion, shared work/time limits and strict support/collision/fidelity.
Do not repeat the extra family pass in children or after it was already visited.
Files:planner.py,algorithm.py. Validate family visitation on a provisional split,
no duplicate pass after normal visitation, exact failed-edge full-motion replay
and native Stress continuation. Geometry meshing failures remain separate.

## 2026-11-15.34 — do not discard useful later contact witnesses

Actual33 passes the old source54 stop and next layer, then times out at source56/
contour448/point97,71728 commands. An exact earlier-material scan finds a
whole-line-supported, start/end-clear orientation at the EXACT source target as
contact witness index12 (the thirteenth). Preferred search requested only12 per
original-reference plane, discarding this later witness before checking its
physical viability. It requires n=(.34795,.92901,-.12599), including a negative
part-Z component, and a permitted bed A around97.7deg. No angle cap is added.

Extract the existing unchanged witness mathematics/contact test into a lazy
iter_normal_proposals generator. The list API remains a bounded compatibility
view for callers that explicitly request a count. Preferred upright search now
consumes lazy witnesses under its existing deadline, interleaving end-reference,
start-reference and existing geometric-angle streams so none waits behind all
of another stream. Retain the existing finite128-nearby-bead geometric scope;
this does not claim exhaustive global posture coverage. Apply the33 necessary
nozzle-material ENDPOINT rejection before IK. Start pose, full route, actual
deposition contact/length/flow/fidelity and all other checks remain unchanged.
Files:support.py,planner.py,algorithm.py. Validate lazy/list equivalence, late
witness exposure without eager material checks, source-reference isolation,
then exact saved source56 full-motion test and native Stress continuation.
Clear endpoints in the diagnostic scan alone are not proof of a valid route.

## 2026-11-15.33 — axial nozzle obstruction before redundant contact IK

Actual32 passes source50 stop then reaches source54/contour424/point42,
69020 commands, where subdivision times out. The EXACT earlier-material scan
finds all28 ordinary-goal contact normals and77 minus.02mm-goal normals have
nozzle/printed-material obstruction at either start or end. Minus.04mm has a
whole-line-supported, start/end-clear normal as its FIRST witness, but ordinary
search spends its6sec contact allowance allocating yaw/Euler alternatives at
the smaller obstructed goals before reaching it. This is not an axis failure.

For on-axis TCP/offset and +Z tool-up, a cone/cylinder/sphere tool's part-frame
solid at TCP P and direction n is independent of twist/bed/head yaw allocation.
Choose any orthonormal Q with Qez=n; material points map to local
u=Q^T(S-P)+TCP. Query the same actual earlier-material sphere forest around
the transformed tool bound, then use the same signed primitive distance and
local immediate-contact rule as check_pose. Return definite obstruction only
with1e-8mm numerical separation from the strict collision boundary; broaden
the preliminary contact exception by that roundoff margin, since ONLY rejection
is reused and final checks keep their original strict rules. Unsupported tool
shapes, lateral offsets/TCPs, disabled tools and other up definitions return
unknown. No cone/box approximation is changed, no material is removed and no
clearance/support/physical acceptance is cached.

Spatial contact search applies this necessary nozzle-only rejection to proposed
end and fixed-normal aligned start BEFORE expensive IK/yaw expansion. Every
surviving candidate still requires full-machine endpoints, actual reorientation
route, deposition sweep/contact, flow and source fidelity checks. This speeds a
measured failed-case search rather than raising its deadline. Files:collision.py,
planner.py,algorithm.py. Validate axial-shape equivalence against real FK poses
over varied twists, contact exceptions and unsupported shape/TCP fallback;
then exact saved-source54 physical edge and full native Stress rerun. A scan
with clear endpoints alone is not a swept-route or complete-model pass.
Validation: full exact earlier-material source54 probe now passes in5.1914sec,
including retraction, fully swept parked reorientation and extrusion with strict
support/fidelity checks.96 obstructed contact normals rejected before IK.
56 axial-shape/FK equivalence, unsupported-fallback, support, sibling and routing
checks pass32.85sec. One initial sphere test had only clear cases (all FK/filter
comparisons agreed); place its sphere bottom at TCP to test contact rejection
as well, then all tests pass. Native33 resumes the complete preserved model;
the isolated edge is not a full Stress pass.

## 2026-11-15.32 — propose contact endpoints within all existing bounds

Actual31 passes former source45 stop and reaches source50/contour383/point14,
63209 commands. Spatial contact search returns first supported/clear endpoints
but they violate the existing length bound: actual chord.0869402/.0846496mm
versus source.0772766mm (allowed.0811405). It stops searching before proposing
supported goals inside that bound;31 correctly rejects those endpoints.

For current actual X0, source target P and source chord L, project each sampled
contact goal G into the ball B(X0,1.05L): G'=X0+(G-X0)min(1,1.05L/|G-X0|),
reserving1e-12mm at a clipped boundary. Check G' remains inside B(P,existing
position_tolerance); reject if not. Derive actual earlier-material contact
normals at G' and recheck actual FK chord before retaining a candidate. Apply
the same projection/positional checks to optional nozzle-axis refinement.
If P is inside the length ball, its convex projection cannot increase distance
to P; otherwise the explicit position check remains essential. These are
finite proposals, not a claim that the full feasible lens was searched.

Pre-air-alignment support screening now uses the actual FK candidate endpoint,
matching final commanded movement; previously it screened the nominal target
even for a deliberately compensated endpoint. ORIGINAL source normals and
annotations remain unchanged. All final interpolation, length, source fidelity,
collision, volume and material support checks still run. Files:planner.py,
algorithm.py. Validate short-edge contact-goal chord bounds, actual-endpoint
screening, earlier regressions and real saved-prefix/source50 investigation,
then resume the complete native model. No complete Stress result yet.
Validation:70 geometric/scheduling/recovery/material checks pass49.22sec,
including a.02mm physical supported move whose proposed contact goals must fit
both bounds, plus an actual-endpoint alignment-screen regression. Replaying the
EXACT real source50 failed edge against cached earlier material changes from
NO_DEPOSITION_ROUTE under31 to a fully checked reorientation+extrusion under32
in2.2858sec. Native32 then resumes the full saved model; this single-edge result
is not a full-model clearance or fidelity pass.

## 2026-11-15.31 — endpoint chord lower bound prevents futile air reorientation

Actual native30 reaches source45/contour342/point31, after the former fresh18
point30 stop, then repeatedly air-reorients at the same deposition location
until SEGMENT_TIME_LIMIT. Exact failed-prefix math: source edge .0638949796mm,
actual-start-to-nominal-end chord .0752778038mm, ratio1.17814896. The existing
maximum executed/source length ratio is1.05. Triangle inequality proves EVERY
continuous motion between those actual endpoints is too long; changing the
rotations at fixed actual TCP cannot help. Earlier accepted bounded positional
compensation accounts for the .0133mm start offset (within existing .08mm).

For each proposed endpoint X1, compute actual FK X0 and L_source (analytic arc
length for circle paths, source chord otherwise). If norm(X1-X0)>1.05 L_source
+1e-10mm, reject that ENDPOINT before interpolation/alignment/subdivision.
Other endpoints, including the already implemented checked coherent offset,
remain available and undergo full collision, source-fidelity, material support,
flow and actual interpolation checks. No length/position/posture cap changes.
Record rejected endpoint count and chord/source lengths. Files:planner.py,
algorithm.py. Validate a real supported short source edge with bounded initial
offset: impossible nominal endpoint triggers no air rotation; a feasible coherent
endpoint executes with unchanged source annotation and correct extrusion.
Repeat native Stress from preserved30 path boundary; no complete-job claim.
Validation:68 targeted geometric/sibling/recovery/material checks pass99.36sec.
Real failed-prefix diagnostic caches ALL earlier accepted material through57512
commands, retains actual source normals and prepared physical thickness, and
executes the former point31 as ONE fully checked extrusion in.3435sec. It rejects
24 impossible nominal endpoints, emits no air reorientation and retains the
original source annotation/filament. Actual native31 also passes that stop and
subsequent layers, reaching61536 commands/source48(display49). Full model still
in progress; isolated segment/prefix evidence is not completion validation.

## 2026-11-14.30 — distribute bounded lookahead across siblings

The actual29 journal shows21–35 unresolved witnesses per choice within the
user's2sec total advisory choice allowance. The old nested loop visits all
buffered witnesses of the first other sibling before visiting any witness of
the next, so a bounded choice can neglect later siblings entirely. Interleave
work by witness number then sibling: probe each sibling's first side witness
before any sibling's second, continuing through the horizon in rounds. The
same shared deadline applies; no deadline or collision fidelity is relaxed.
Record checked/unresolved witness counts per sibling per prospective choice.
A probe interrupted before finding an access option is unresolved rather than
counted as blocked. Known endpoint/corridor failures still influence measured
access-loss scores. Cache only point-specific IK options, never acceptance.
Files:layer_schedule.py,algorithm.py. Validate fair first-front coverage,
incomplete-probe classification, endangered-branch ordering and nativeStress.
All actual route/deposition/support checks remain unchanged and mandatory.
This is bounded advisory sampling, not exhaustive future-path verification.
Validation:27 sibling/recovery checks pass in19.28sec; after the final timeout
regression,4 focused fairness/unknown/endangered-order/real-job-recovery checks
pass in15.36sec. Native30 continues the preserved accepted39999-command prefix;
full Stress completion and independent replay/reconstruction remain required.

## 2026-11-14.29 — inspect actual mathematical sections and distinct corridors

The20 bend warning measured only field normals against the common-base primary
axis a; it could miss bending section positions when nominal normals stayed
axial. Retain sqrt(1-(n.a)^2) and add two positional terms per buffered layer:
for transformed section points X, r=range(X.a), s=norm(range(X-(X.a)a)),
warning_section=r/hypot(r,s). For successive section bounding-box centres C,
warning_drift=norm(d-a(d.a))/norm(d), d=C_next-C. Ignore only <=1e-8mm roundoff.
The maximum warning extends the same bounded advisory horizon. It imposes no
angle cap or machine-printability conclusion and changes no support dependency.

Previously several legal Euler windings of one rigid endpoint could count as
separate access choices. Advisory candidate options now retain one per EXACT
detector-proven endpoint_key (desired bed/head matrices and actual XYZ bytes).
Generic candidates without this certificate stay distinct. Every retained
endpoint and withdrawal corridor is still collision checked against actual
and private hypothetical material. Production routing retains all windings;
no physical acceptance or printed material is reused/added by this deduplication.
Files:layer_schedule.py,algorithm.py. Validate axial, tilted and displaced
mathematical sections even with unchanged normals; certified endpoint aliases,
generic alternatives, endangered-branch ordering and real native Stress01.
The active27 run retains its loaded code. Finite lookahead remains advisory,
not a guarantee of global future accessibility or an impossibility proof.

## 2026-11-14.28 — reuse exact Euler arithmetic, never physical acceptance

The27 profile still spends1.252sec/100 source segments in Euler generation;
home/current/seed head orientations repeat across distinct source points and
normal proposals. Cache decomposition and legal winding arrays in bounded2048
entry LRUs. Keys retain EXACT float64 matrix bytes, sequence and joint limits.
Only the singular family depends on reference[2]; include that exact value
when abs(abs(base_middle)-90)<1e-7, and omit unused reference data otherwise.
Cached arrays are read-only. No pose/collision, route, support, material or
source-position acceptance is cached. Other normal/limit/matrix states remain
distinct. Files:wrist.py,algorithm.py. Validate all six sequences/singular
references/changed bounds and exact ordered candidate+score agreement on a
fixed200-case real Stress endpoint corpus (17240 candidates under27). This
finite endpoint benchmark is not a complete slicing or clearance test.
Validation: the fixed200-target corpus retains exactly all17240 ordered joint
vectors and quality scores (bitwise array equality),2.374sec vs2.780sec under27.
77 existing analytic/geometric/scheduling/performance checks pass in19.92sec;
additional singular-reference/cache-limit isolation checks cover all6 sequences.

## 2026-11-14.27 — batch exact orientation construction, retain physical checks

A bounded cProfile of100 actual Stress branch source segments takes7.196sec;
5.485sec is candidate generation, including2.042sec Euler winding verification
and1.451sec full forward/frame construction. Previously each legal Euler
winding invoked a separate SciPy rotation and each branch built full frames.
Verify the same branch/winding arrays in one SciPy call per branch, retaining
order, nine-decimal representation deduplication, limits and absolute1e-8
matrix reconstruction tolerance. For the detector-proven rigid wrist only,
batch Rbed=Rx(A)Ry(B)Rz(C) using forward()'s identical element formulas and
Rhead=Rotation.from_euler(detected_sequence,H). World-target mode retains I
for its target frame. No candidates are pruned or collision/contact results
reused. Custom chains remain generic. Final actual FK, interpolation, collision,
support, flow and source-fidelity checks remain mandatory. Files:wrist.py,
algorithm.py. Validate all six wrist permutations, singular branches, winding
limits, matrix identity against scalar FK, numerical quality and native Stress.
Original fresh26 run is preserved and continues with its loaded revision.
This improves a measured cost; it does not establish a full Stress pass.
Validation:77 analytic-wrist/geometric/sibling/performance tests pass,15.39sec.
All six detected wrist permutations agree exactly with scalar forward matrices,
including singular current wrist states and world-target mode. The second
100-source-segment production profile takes5.490sec versus7.196sec, with
candidate generation3.633sec versus5.485sec. Scheduling is time-bounded and
selected a different first sibling in these samples, so these timings are
diagnostic observations rather than a controlled end-to-end speedup claim.

## 2026-11-14.26 — source-edge reference cannot come from another contour

The last accepted extrusion's intended normal survived nonprinting arrival at
another contour/chunk. Its first source edge could therefore compute deviation
and physical-height adjustment against an unrelated previous contour normal.
With interleaved differently oriented branches this makes deposition shape depend
on scheduling history, even though its prepared geometry is independent.
Before planning each ORIGINAL prepared edge, set the start reference to its
prepared normals[i-1] in part coordinates. Child subdivision still interpolates
these original references; it never replaces them with the executed/degraded
nozzle normal. This also respects one-sided zero-length field markers. No
geometry, contact, collision or tolerance is waived. Files: planner.py,
algorithm.py. Validate previous-contour independence, source subdivision and
full fresh Stress 01 branches from the validated conventional base. Prior
partial field runs remain diagnostic evidence, not final fidelity validation.

## 2026-11-14.25 — actual motion is not nominal-to-actual bookkeeping jumps

Native24 passes the former point42 and point43 with checked positional access,
then fails on a shorter following edge. The coarse length trace used nominal
P0/P1 as its endpoints while its interior samples were actual FK X(u). With a
valid small offset, this invents unexecuted P0-to-X0 and X1-to-P1 jumps and can
inflate the motion/source length ratio enormously for short source edges.
Use actual FK X0 and X1 for arc length; retain ORIGINAL source endpoints for
all positional deviations, including explicit start/end error. No fidelity
limit changes. Actual traces/support/flow already use FK and continue doing so.

If delta=X0-P0 is inside existing positional fidelity, propose the held-rotation
continuation X1=P1+delta after nominal ideal proposals. It is not an acceptance
shortcut: endpoint, actual interpolation, collision, volume, physical bead
height and contact checks remain. This avoids unnecessarily snapping back to a
nominal point inside already deposited material. A checked air reorientation
holds actual X0, while its final annotation stays P0 (the bounded error is
explicit), preserving source/reference bookkeeping and recovery semantics.
Do not perform a no-op alignment. Files: planner.py, algorithm.py. Validate
microscopic source edges with a coherent bounded offset, real executed length/
filament, unchanged source annotations, position bounds and native Stress 01.
Full source fidelity reconstruction remains required; no complete-job claim.

## 2026-11-14.24 — use already-permitted TCP positional fidelity for access

Actual failed-prefix investigation finds a supported, endpoint/start-clear,
swept reorientation and extrusion with a .02mm target adjustment, inside the
EXISTING .08mm position tolerance. Exact-target analytic families never proposed
this positional freedom. After those fail, propose offsets +/-{.25,.5,1} times
position_tolerance along the original source normal, derive actual-material
contact normals, solve upright poses, and screen original-annotation position
error, endpoint/start collision and aligned contact. Refine a feasible offset
by projecting its error onto the actual tool axis; this preserves its axial
contact coordinate while potentially improving both body angle and distance.
Recheck the projected proposal rather than assuming its lateral contact.

The golden geometric triple measures each proposal against the ORIGINAL target;
source annotations and reference normals remain unchanged. No position tolerance
is increased. Candidate acceptance still executes ordinary joint interpolation,
full sweeps, physical flow/volume and chronological support. Only a checked
reorientation may precede the forced candidate; preserve it through that
reorientation. Contact-precheck failures no longer mark an air alignment as
already attempted. All new searches are finite/bounded; exact-target routes
retain priority. Files: planner.py, algorithm.py. Validate positional bounds,
source-reference recovery, material/collision rejection and real Stress 01.
This is a bounded geometric adjustment, not a claim of zero shape error or
complete model success. Independent reconstruction remains required.

## 2026-11-14.23 — identical rigid endpoints do not need repeated rejections

The recognized wrist enumerates legal Euler branches and windings for each
ideal bed/head rotation pair. Many equivalent endpoints can consume the search
budget before another normal family or recorded subdivision is reached. Attach
an endpoint key from the EXACT desired bed/head matrix bytes and actual clipped
XYZ bytes used by the analytic constructor. The proven stock rigid topology
makes all component ideal endpoint frames identical for that key; no rounding
or proximity buckets define the key. Within one source-node search, material and
contact target stay fixed. After an endpoint collision is checked, reject other
Euler aliases of that same ideal endpoint without repeating its material query.
Only collision REJECTIONS are reused; no clear endpoint/sweep/support acceptance
is cached. Different winding routes remain available when the endpoint is clear.
Custom chains have no key. Every accepted state still undergoes real FK,
collision, interpolation, contact and timing checks. Files: kinematics.py,
wrist.py, planner.py, algorithm.py. Validate endpoint identity and rejection
counts, existing geometric/support/routing regressions and native Stress 01.
Numerical FK aliases differ only by floating trigonometric roundoff; ideal rigid
geometry is the equivalence model. No complete-job success claimed yet.

## 2026-11-14.22 — try a recorded varying-normal subdivision before timeout

Exact failed-prefix investigation finds contact-supported upright endpoint
poses, but their aligned START poses collide with printed material. A fixed-
normal reapproach is insufficient; normal may need to vary while the TCP moves.
When a fixed-normal aligned line lacks support, retain the original-source
midpoint/normal subdivision as an alternative. Existing geometric interpolation
failures already record splits. After one second of direct alternatives with a
split available, stop generating more families and actually try the children,
within the unchanged shared work/time/depth budgets. Previously the parent
could time out before trying its recorded split. Both children retain original
reference normals and every actual positional fidelity, material contact,
collision, timing and volume check. No collided air move or unsupported
extrusion is committed to obtain a complete job. Files: planner.py, algorithm.py.
Validate contact rejection before movement, original-normal subdivision,
existing routing/support/recovery and actual failed-segment continuation.
Finite subdivision can still fail; no full-model success is implied.

## 2026-11-14.21 — both source-normal endpoints define contact proposals

The actual continuation passes source layers46–53, then source layer54/path424
point42 exhausts its search. The aligned-motion height depends on the ORIGINAL
start and end normals, but contact planes were proposed only from the end
normal. When the start reference governs the height, end-only witnesses need
not match the executed underside. Construct planes/witnesses from BOTH source
references (twelve local normals each) and keep the actual whole-line/trace
contact checks. Preferred search gets up to six seconds, still bounded by one
quarter of remaining parent time; other feasible candidates retain time.
No angle, support or collision tolerance is relaxed. Files: planner.py,
algorithm.py. Validate source-reference preservation/contact regressions and
actual native continuation. Finite witnesses still do not prove feasibility;
full Stress 01 remains incomplete pending native/independent verification.

## 2026-11-14.20 — turning side fronts and incremental future-access losses

Extend the user's common-base section-front approach with configuration-space
clearance and path-part ordering principles described by Prusa sequential
printing (https://help.prusa3d.com/article/sequential-printing_124589) and CuraEngine
path generation (https://github.com/Ultimaker/CuraEngine/wiki/Generating-Paths).
This is an original multi-axis adaptation of the principles, not copied code.
Measure max sqrt(1-(n.axis)^2) over upcoming mathematical sections in each chunk's
base frame. A transverse component above 1e-6 indicates a turning side front;
double the bounded advisory horizon while preserving the shared-front lead
bound and actual parent dependencies. No angle/printability cap is introduced.
Compare each future endpoint/withdrawal corridor against both current real
material and the privately simulated chosen layer. Rank newly sealed witnesses
and lost access alternatives before existing obstructions, uncertainty, clearance
and front lead. This distinguishes a new branch-caused obstruction from an
already blocked nominal IK family. Sweeps still use the full configured machine
and deposited material, not only a nozzle-radius disk. The section horizon is
finite and witness based; it does not guarantee clearance for every future path.
Files: layer_schedule.py, algorithm.py. Validate endangered-branch ordering,
turning/straight section detection, no real-material mutation and exact recovery.

The contact-directed upright search first rejects targets without endpoint
material contact before spending its bounded budget on many equivalent yaw
representations. Keep at most eight material-derived normals per preferred
search; general orientation search and every executed support check remain.
Files: planner.py. Actual Stress completion remains pending in artifacts.

## 2026-11-14.19 — support-directed normals from real bead-section witnesses

A source-layer46 target still exhausts its search while sampling normal cones
that miss material contact. Derive orientation proposals from ACTUAL earlier
beads instead of only uniform angular samples. For the nonsaturated height law
h'=h/abs(n.ref), an underside witness S obeys (P-S).ref=+/-h. Intersect inscribed
bead boxes with both planes. Use Shapely convex sections and closest points,
section means and vertices to construct n=unit(P-S), with distance<=3h. Recheck
each proposed normal/height through the authoritative capsule/box contact query;
no source/future solid is assumed. Bound local witnesses/nearby beads and retain
all existing general pose families, including grazing orientations. Both planes
allow inversion; this proposal is not an angular exclusion or exhaustive search.

Try contact-directed normals in the direct upright family. Before retaining a
preferred upright deposition proposal, screen its aligned line against actual
material; otherwise the first endpoint-clear but unsupported normal could consume
the preferred search budget and hide a supported normal. Final actual FK,
interpolation, collision, flow, timing and support are still mandatory. Arrival
search does not require deposition support. Files: support.py, planner.py,
algorithm.py. Validate unsupported nominal versus supported section-derived
normal, inverted witness, no material mutation, actual checked continuation and
full native Stress 01. Saturated grazing proposals remain in the general search;
this local witness search makes no full-model or physical-quality claim.

## 2026-11-14.18 — removing caps must not discard normal-alignment preference

The pooled-family rerun exposed a bad tie: flat-bed upright deposition with a
90-degree part-normal deviation received the same world geometric triple as
normal-aligned upright deposition after bed rotation, then won on time. This
is not the intended meaning of permitting worst postures. Preserve the three
world geometric costs unconditionally, and use intended-normal deviation as a
SOFT quality tie-break before speed/count. Key is (negative_height,body_angle,
TCP_distance,normal_error,time,count). At most 1e-5 degrees is numerical zero
for acos/FK roundoff; no printable-angle bins or rejection cap. A nonordinary
held proposal stays available, but ordinary zero-geometric candidates and the
direct upright improvement family are examined before it. Normal alignment
remains preferred; unsupported/colliding preferred poses still cannot block
all feasible worse orientations. Files: quality.py, planner.py, algorithm.py.
Validate normal-aligned bed rotation before fast perpendicular held poses,
continued admissibility of worse poses after preferred routes fail, and actual
Stress 01 reruns. The preferred search is finite, so global optimality is not
proved. This corrects the early pooled-family experiment; its runs are preserved.

## 2026-11-14.17 — reject unsupported aligned deposition before reorientation

The actual continuation passes the former layer45 support stop and reaches
71,594 commands, then exhausts a source-segment search while reorienting to
postures whose subsequent deposition lacks contact. Before air alignment for a
straight source segment, construct the proposed fixed-rotation TCP line and its
actual bed-relative normal. Sample original reference normals, compute the same
bounded physical-height proposal and check chronological path/motion contact.
Reject an unsupported aligned proposal before changing joints. This never
certifies acceptance: actual FK interpolation, collision, volume, timing and
contact are still checked after a real route. Curved proposals retain their
existing executed-curve checks instead of this straight-line screen.

Replace the one global clearance_aligned flag by a set of attempted
(start_point,rotation_vector) keys rounded to 1e-8. Distinct supported alignments
may be attempted within the existing work/time budget; repeated alignments
cannot recurse indefinitely. All committed air moves remain swept and journaled.
Files: planner.py, algorithm.py. Validate rejection before movement, retained
actual-contact rejection, source-normal subdivision, routing, and native Stress
01. It is a finite search improvement, not a proof of support or printability.

## 2026-11-14.16 — compare permitted motion families before selecting a label

The upright rerun repeatedly reorients in air while following nominal tangents.
The planner yielded constrained rotary endpoints before even constructing the
permitted free-heading/held-wrist alternatives. A mode label could therefore
win before equal geometric quality with less time/motion was compared. Pool
ordinary primary, broad, released-heading (only when allowed), and held upright
poses, then rank the union by the golden geometric tuple. A permitted held
candidate is considered for nominally rotary paths too, with no normal-error
cutoff: a held posture outside ordinary tolerance is a checked adjusted-normal
proposal, not omitted merely because it is absent from a sampled cone. For deposition, the
time cost is max(joint_time, endpoint_chord/print_speed): joint times below the
feed floor cannot shorten the command, so actual ties compare changed-axis
count. This floor is only a lower bound for curved/nonaffine motion; actual
trace length, timing, fidelity and sweeps are still verified. Nonideal poses
follow the bounded upright-clearance improvement family. Explicitly forbidden
free heading remains constrained. No normal-angle cap is restored.
Files: planner.py, algorithm.py. Validate geometric/mode ordering, feed-floor
transform ties, actual contact/collision and full Stress 01 reruns. No exhaustive
trajectory or global optimum proof is claimed. Real source-layer46/point41
bounded-search failure of the preceding continuation remains an investigation.

## 2026-11-14.15 — nominal-normal support cannot veto supported actual postures

Latest Stress 01 fails before pose search at source layer44/path334 of chunk004:
88/472 nominal bead samples lack contact. The nominal mapped layer normal and
height are only proposals under the unrestricted orientation policy. Previously
this speculative full-path support check raised immediately, even if an actual
nozzle posture could give an underside with verified earlier-material contact.
Run nominal assessment read-only. If it fails with UNSUPPORTED_DEPOSITION,
retain no bridge/support certificate and continue actual posture search. Each
candidate must then pass fresh check_path AND check_motion at its EXECUTED
normal and physical height, as well as all collision, reach, positional fidelity
and volume checks. No unsupported instruction is accepted, no wall bridge is
introduced, and no material is assumed. Other nominal errors still propagate.
Files: planner.py, algorithm.py. Validate failed nominal/failed actual rejection,
actual-supported alternative, existing support regressions and native Stress 01.
This does not establish that a supported alternative exists at the real stop;
actual complete native and independent replay outcomes remain authoritative.

## 2026-11-14.14 — direct upright yaw families and adjusted-mode replay

The latest Stress 01 native journal has six tilted-head depositions among
31,189 branch depositions, including three with a flat bed. Feasible normal-
cone families were visited sequentially; one sideways family could succeed
before another family with zero negative height/angle/TCP error was searched.
Add a direct upright endpoint family before nonideal clearance proposals,
including when the ordinary normal cone is analytically obstructed. For n,t,
G=[cross(t,n),t,n], constrained Rb=Rz(psi)G^T, Rh=Rz(psi). With free heading,
Rb=Rz(psi)A, A*n=ez, and Rh is independently a pure yaw. Enumerate legal Euler
branches/windings and partial yaw allocations; rank by the unchanged golden
geometric costs before time. Check exact FK, actual limits and endpoint
collision. All actual arrival/reorientation, interpolated TCP fidelity, material
contact and deposition sweeps remain mandatory. Search exact normals then
broader normal proposals with no angular cap. The bounded preferred search
retains feasible worse alternatives; this finite family is not a global optimum
proof. Files: wrist.py, planner.py, algorithm.py.

The GUI lacked a palette/visibility entry for the emitted quality_fallback mode,
raising KeyError on every timer redraw and leaving the dirty batch pending while
event collection continued. Register that mode, use a fallback color for future
unknown display modes, and admit quality_fallback in saved replay validation.
No instruction or layer is dropped by this display repair. Files: rendering.py,
gui.py, export.py. Validate live/seek/repeated flush/visibility for the new mode,
geometric ordering and actual Stress 01 reruns. The recorded material-support
failure at chunk-004 source layer44/path334 is a separate unresolved check;
neither a display repair nor endpoint success establishes full-model completion.

## 2026-11-14.13 — posture quantities are costs, never angular quality caps

User explicitly removed all angular/above-below/inversion posture caps. Previously
normal adjustments defaulted to 12 degrees with an explicit override; even an
allowed steep posture was rejected when h/cos(delta)>3h. New continuation search
admits the entire orientation sphere (0..180 degrees, the mathematical domain
of vector angle). Negative body height, body angle and TCP error remain the
lexicographic geometric cost in quality.py; time/transformation count break ties.
No world-space below/sideways/inverted posture is excluded for its cost alone.
Ordinary normal fidelity is a preferred search family, not a final feasibility
constraint. Bounded preferred-upright search now spans the full sphere. Clearance
proposals include small tilts and 90/120/150/180 degrees; this finite search does
not exhaust all rotations or prove global optimality.

The bead envelope proposal becomes h'=h*min(3,1/max(|cos(delta)|,1e-12)). Reversal
has the same envelope as parallel alignment; grazing proposals saturate instead
of rejecting the angle. This is a bounded deposition approximation, not proof
of physical quality. Retain filament volume, recalculate width V/(L*h'), check
actual material contact/support and collision with these dimensions. Unsupported
postures still fail on support; no contact or positional-fidelity waiver.
Lookahead's existing 3h forecast remains a bound for this proposal.

Old profile/journal cap fields are accepted for compatibility but ignored by
new posture search; legacy CLI override is accepted with an ignored-option
notice and hidden from help. GUI cap/fallback controls removed. Recovery retains
historical prefix counts/old limit but reports active policy unrestricted with
limit_degrees=null. No QUALITY_LIMIT stop is emitted. Reach, joint limits,
collision, support, source-position fidelity and bounded-search failures remain
separate. Files: quality.py, planner.py, config.py, dialogs.py, gui.py,
__main__.py, algorithm.py, README.md. Tests cover obsolete saved flags, inversion/
grazing bead envelopes, full-sphere search after old cone obstruction, geometric
ranking, recovery and native Stress 01 continuation. See artifacts for actual
completion status; no complete-model success is implied by this policy change.

Actual validation: 37 posture/sibling/obstruction/geometric/recovery tests,
29 interface/support/recorded-height/routing tests and two additional removed-
controls/inverted-cost regressions passed (68 total). Native Stress 01 resumed
under Python 3.15.2 and passed the historical 61,368-command quality stop with
all real checks enabled. Full native completion/reconstruction are pending;
see artifacts/stress01-scheduling-20261114/CURRENT_STATUS.md for run identity.

## 2026-11-14.12 — recovery quality-policy accounting

When the user explicitly overrides a stopped job's quality limit, keep the
prefix's accepted adjustment counts/maximum and previous limit, but record
the ACTIVE limit/override in the resumed job's statistics. Previously the
copied prefix statistics could still say override=false / limit=12 although
the explicit resumed settings selected a different cap. No motion or check
changes. Files: planner.py, algorithm.py. Validate preserved prefix counts,
separate prefix/current limits, and existing recovery. This does not grant or
enable an override: the user's explicit setting/CLI action is still required.

Recorded validation at this revision: latest sibling/recovery/normal-certificate
group 18 passed. Actual Stress 01 continuation with smoothing ON reproduced the
12-degree QUALITY_LIMIT at command 61,368 (chunk-003, source layer 39, contour
287, point 99). Position-aware obstruction bound remains below the inflated bed
top, and 1,200 previously accepted endpoints yielded zero contradictions. All
16 geometry domains passed preparation across the lower/upper native geometry
investigations; this is not full machine slicing. Independent saved-command
verifier smoke test passed all 8,343 commands and chronological support of the
previously complete mushroom job. Stress 01 has no complete native export;
above-cap travel/support, full-model reconstruction and smoothing-OFF native
completion remain unverified. Explicit approval for a larger cap is pending.

## 2026-11-14.11 — obstruction proof includes allowed positional fidelity

The cone bound must cover numerical IK endpoints inside the allowed TCP
position-error ball, not only exactly coincident endpoints. Increase maximum
arm bottom by position_tolerance and decrease minimum arm top by it; expand
the XY containment bound by the same amount. Include small numerical guards
for the accepted angular/position comparisons. Otherwise a target marginally
inside the obstruction could falsely exclude a permitted slightly raised TCP.
Files: normal_clearance.py, algorithm.py. Validate shifted FK samples and
previously accepted native endpoints; the real quality-stop target remains
certified obstructed through 12 degrees even with .08 mm positional freedom.
Only the conservative exclusion changes, no collision check is weakened.

## 2026-11-14.10 — prove obstructed ordinary cones before repeated IK search

The native run passed 60,000 commands but repeated ordinary IK/cone/numerical
search at every short move in an already permitted adjusted-normal region
took about three seconds per deposition. For the detected rigid wrist with
axial box arm/TCP and box bed, derive an exact obstruction under the SAME
inflated component boxes as check_pose. Let d be arm-centre axial offset,
(a,b,c) its inflated half-extents, z the part-frame tool-normal Z coordinate.
Across ANY heading, maximum arm bottom is p_z+d*z-c*|z|-min(a,b)*sqrt(1-z²);
minimum arm top uses both plus signs. Cone Z bounds are sin(asin(n_z) ± tol),
clamped at the poles. The bottom is convex and top concave on either side of
zero, so only interval endpoints and a possible zero cusp need evaluation.
If the entire arm XY envelope lies inside the expanded bed rectangle and
these Z bounds force overlap throughout the cone, ordinary poses cannot pass
the configured checker. This says nothing about other layer normals or the
whole model's printability.

Skip ONLY the proven-impossible ordinary pose searches. With explicit bounded
quality adjustment enabled, propose current upright held rotations within
the active limit first (attained geometric lower bound H=A=D=0), then the
existing permitted cone candidates. Endpoint, interpolation, actual normal
trace, swept collision, material contact, volume and bead-height checks STILL
run on every move. Nonbox/nonaxial/custom chains and ignored collision pairs
decline the certificate. Files: normal_clearance.py, planner.py, algorithm.py.
Validate against the actual failed target, sampled normals/headings/FK,
clear configurations and ignored pairs, bounded held continuation and native
Stress 01. It is a local geometric exclusion, never an axes-inadequacy claim.
The same certificate also rejects an entirely obstructed permitted-quality
cone before spending time on IK; it does not increase the user's cap. The
real 61,368-command stop is certified obstructed through 12 degrees and has
a clear endpoint at 15 degrees. Continuing above 12 requires explicit user
override, and endpoint clearance alone does not establish travel/support.

## 2026-11-14.9 — forecast actual field-bead dimensions for future access

Lookahead initially installed proposed paths at nominal height/width plus
geometric inflation. Rotation fields have known nonuniform physical spacing
and flow, so a nominal proposal could miss a taller future bead. Forecast
height is max(h*thickness_scale), enlarged by the permitted h/cos(delta) factor
(at most 3). Bound source flow per length by h*max(width) or maximum external
filament volume/length; edge volume is bounded by that rate times source edge
length times max(endpoint inverse-map Jacobian). Width is bounded by volume /
(mapped edge length * min(endpoint physical height)), with the original nominal
collision-width floor. Then apply the same chord/position inflation. This
remains advisory proposed occupancy; actual motions/support and material are
unchanged. Files: layer_schedule.py, boundary_weld.py, algorithm.py. Flat weld
candidates also use a signed-volume sum before mass properties to reject them
without an expected divide-by-zero warning. Validate nonuniform height/flow
counterexamples, future-blocker ranking, unchanged real material, recovery and
native Stress 01. Conservative proposals may overestimate blocked access;
they do not declare impossibility or waive any real check.

## 2026-11-14.8 — bound source slivers instead of weakening underside fidelity

All-chunk Stress 01 geometry preparation passed chunks 1–14, then chunk-015
layer 6 contour 43 failed underside interpolation (.0051478 mm > .005 mm) even
at depth 24. Exact isolation found a source boundary edge only 6.076e-7 mm
long beside an 18.35 mm edge, yielding a tetrahedral condition number 4.17e7.
Interpolated normals change about 2.25 degrees across 9.17e-8 mm. Do not relax
the underside tolerance or omit its filament. Before meshing, greedily group
vertices only within min(1e-6 mm, .001*chord_tolerance) of a retained original
vertex; no transitive chain may move a vertex farther. Remap each original
face. A collapsed triangle must map to an edge or vertex still on the retained
surface; otherwise decline the entire weld. Noncollapsed faces and exact
duplicates have retained triangle images. Barycentric correspondence then
bounds BOTH directed surface distances by the measured maximum vertex move.
Require positive watertight volume, unchanged Euler characteristic/component
count, bounded volume change and a valid Manifold. Source mesh/attachments
remain unchanged; all retained coordinates are original coordinates.
Existing fields with no close pairs are unchanged. Files: boundary_weld.py,
field.py, algorithm.py. Validate the exact upper-branch field/path, thin-feature
loss rejection, full all-chunk preparation and native Stress 01 continuation.
This repairs only certified numerical slivers; it can decline other geometry.

## 2026-11-14.7 — recovery rollback must not replay future branch decisions

Rolling the large native run back to the root preceded its earliest retained
checkpoint, requiring exact instruction-prefix reproduction. That route kept
ALL historical batch choices, including choices after the requested prefix;
it could impose the old ordering on the new planning pass. Batch events now
retain their start-instruction count; recovery of a checkpointless prefix
forces only choices that actually began before its requested instruction
count. Older journals infer starts from contiguous chunk/layer command labels.
When replaying a saved choice, preserve its historical count even while the
instruction prefix is still being reconstructed. Checkpoint path-hash replay
continues to use its exact saved choice count. Files: layer_schedule.py,
recovery.py, algorithm.py. Validate rollback before the earliest checkpoint,
legacy journals, inherited recovery and native interleaved continuation. No
accepted motions/material or source paths are altered by the bookkeeping fix.

## 2026-11-14.6 — read-only proof audit deadline compatibility

The new bounded improvement search also applies to a speculative whole-block
arrival. Its read-only ProofAudit adapter now forwards optional/rotary/parent
deadline contexts to the real audit while continuing to suppress speculative
events and state. Otherwise a certificate arrival needing that search could
raise an adapter AttributeError instead of declining safely. Files:
instruction_shortcuts.py, algorithm.py. Validate affine/shortcut/routing
regressions. Stress 01's ordinary interleaved mode does not use this adapter
for arrivals, so its .5 native run has identical numerical decisions to .6.

## 2026-11-14.5 — real inverse-boundary nanometre segments without lost filament

The complete-input run continued through 59,226 commands, then chunk-002 layer
37 contour 334 hit MAPPED_PATH_COLLAPSE: four sub-epsilon edges totaled 1.515e-8
mm of motion / 1.261e-9 mm filament. Reproduce the full independent field and
actual path: extra inverse refinements had created three redundant nanometre
nodes around a legitimate 0.45624-to-0.44070 mm one-sided height marker.
Do not raise the collapse epsilon or discard that filament. Coalesce only
nanometre nodes with monotonically collinear source/mapped positions (1e-12
mm), identical volume scales, interpolated normal agreement (1e-12), height
agreement (1e-10 mm), and source-volume integral equivalence within 64 machine
epsilons. Re-evaluate the actual inverse map at all three quarter positions
of the merged edge; position/height discrepancy <=1e-10 mm, normal discrepancy
<=1e-12 and identical volume scale are required. Never merge a real one-sided
height marker or flow change. Finite movements and filament are retained.
The reproduced path changes 79 to 76 points, keeps the zero-length height
marker, and has no remaining positive sub-epsilon edges. Generic actual path
collapse still fails. Files: field.py, algorithm.py. Validation: actual field/
path reproduction, exact volume/height-marker counterexamples, rejection of
flow-change erasure, original degenerate-path regressions and native Stress 01.
This is a sufficient numerical compaction, not permission to delete geometry.

## 2026-11-14.4 — honor geometric priorities across permitted heading modes

Inspecting the seven tilted depositions in the first interleaved prefix found
an avoidable world-upside-down pose at command 15,015 (101.3765 degrees). One
canonical tangent-constrained upright branch violated bed joint limits; the default free-
heading alignment hit bed/arm. Testing the other PERMITTED tool headings found
an exact-normal upright pose with bed coordinates (0.3185,-101.3767,84.3750).
Its arrival/reorientation route, final extrusion sweep AND support passed
against the actual 15,014-command material history. Thus choosing a known
nonideal constrained pose before trying permitted clear upright headings
violated the user's geometric ordering.

Arrival and deposition now try ordinary ideal constrained/free canonical
poses, then a bounded two-second ordinary-tolerance heading/cone improvement
pool (up to 512 candidates), before returning to known nonideal poses sorted
by geometric score. Optional search uses at most a quarter of remaining
parent time; it cannot consume the reserved feasible fallback time. Each
selected motion still needs its real collision/support/interpolation checks.
Free-heading fallback is admitted only when the current mode is already free
or allow_planar_fallback permits it. Positions, inverse-field paths, normals,
volumes and quality limits are retained; changing heading does not flatten a
rotation-field path. Respect explicit tangent constraints when fallback is
disabled. Files: planner.py, dialogs.py, algorithm.py. GUI explicit quality
override also checks the bounded-adjustment control so it cannot be silently
ignored on a fresh slice. Validate the actual recorded counterexample with
and without permitted heading, historical world sweeps/support, native Stress
01 and recovery. Bounded pool/search remains a finite heuristic, not proof
that every better posture has been ruled out.

## 2026-11-14.3 — retain intended normals through refinement and recovery

Subdivision now interpolates the intended source normals, rather than an
already degraded executed start normal. Otherwise recursively changing the
reference could accumulate quality loss beyond the user's original limit.
Bounded adjustments retain segment counts/maximum deviation in checkpoint
metadata. Speculative unsupported pose candidates emit debug rejections, not
GUI error overlays; an exhausted actual support failure remains an error.
Accepted quality warnings are shown once per chunk/layer; all actual commands
and bead heights remain recorded. Files: planner.py, quality.py, algorithm.py.
Validation: source-reference counterexamples, quality limit/override regression,
interleaved native recovery and actual Stress 01 continuation. No constraint
relaxation; finite search and sampled-motion limitations remain.

## 2026-11-14.2 — real Stress 01 inverse-height boundary

The first complete-input run reached chunk-003 layer 58 contour 471 during
geometry preparation and stopped at the inverse-map depth 16. The saved path
has only 6.1e-14 mm positional midpoint error but 0.0791 mm physical-height
variation across 2.11e-5 mm of geometry, with 4.52–4.60 mm grazing-normal layer
spacing. A fixed recursion depth was not a geometric resolution criterion.
Allow up to 24 refinements, keeping identical chord/height/underside criteria
and the existing explicitly localized one-sided-height handling; failures now
retain exact source/mapped endpoints, normals, three heights and localization.
This does not approve large bead heights or waive actual material contact.
Also retain each sibling's complete immutable field while lazily generating
its next layer fronts; interleaving does not require preparing every future
path before the first branch can print. Explicit geometry preflight still
works. MAPPING_TOLERANCE is identified as geometry preparation, not axes or
machine infeasibility. Files: field.py, planner.py, algorithm.py. Validation:
reconstruct the actual saved field/path without remeshing; rerun native Stress
01 from the verified root boundary. Finite depth remains a work bound.

## 2026-11-14.1 — sibling access fronts, staged rotations and bounded quality

Previous Stress 01 finished one entire sibling branch before the next; optional
upright-pose improvement could also consume the budget before known nonideal
but feasible poses were tested. Fresh jobs now schedule ready siblings on a
common local build-coordinate front (next-layer height within 0.51 nominal
heights of the minimum). Exact parent and explicit `after` dependencies remain
mandatory. Proposed layer bead occupancy is installed in a private world copy;
next two layer-section extrema/curve witnesses on other siblings are tested
with actual machine IK and component/material collision checks. Choose fewer
blocked witnesses, fewer unresolved witnesses, larger capped minimum material
clearance, smaller front lead, then deterministic layer/id ties. This is bounded
receding-horizon advice, NOT a global optimality/continuous collision proof.
Every chosen path still uses ordinary sweep, material support and fidelity
checks. Whole-branch shortcut copying is disabled while siblings interleave.
Schedule events and checkpoint choice counts allow the exact historical
choices to replay before material restoration; legacy runs keep legacy order.

Constructive exact poses, sorted by negative height/angle/distance/time, are
tried before optional heading/cone/numerical improvements. Nonideal world
postures remain acceptable. Travel additionally proposes six permutations of
configured bed rotations and head-first/bed-first stages at checked park
stations. Every leg is swept; no configuration capability is invented.
Part-normal fidelity remains distinct from world posture: ordinary tolerance
first, then explicit bounded normal fallback (fresh default 12 degrees), with
a separately enabled user override. Motion traces must meet the permitted
angle against interpolated source normals. A tilted bead uses h/cos(delta)
(limited to three nominal heights), retains filament volume and derives width
from V/(Lh); support is reassessed and collision envelopes cover its dimensions.
No collision, reach or support waiver exists. An above-limit clear endpoint
can diagnose QUALITY_LIMIT but does not assert an untested route is printable.
Optional numerical search reserves the parent's remaining time. Limit/override
controls are in settings and terminal; saved legacy jobs default to their old
quality policy. Affected: layer_schedule.py, planner.py, collision.py, quality.py,
kinematics.py, config.py, audit.py, recovery.py, instruction_shortcuts.py,
dialogs.py, gui.py, __main__.py, algorithm.py. Validation in progress: actual
Stress 01 failed-pose isolation, schedule/recovery regressions and full native
Stress 01 runs. Limitations: sampled component sweeps and finite lookahead,
no claim of global best ordering, unchanged source geometry/field preparation.

## 2026-11-13.25 — live replay buffer race and portable snapshot journals

The real GUI-worker regression exposed BufferError while the planner appended
the final retract: ReplayView.batches exported a NumPy view of resizable
array.array storage to the GUI, so concurrent worker append failed. Replay
index writes/read bounds now share an RLock; batches copy ONLY the requested
viewport point/normal/segment/style window and release the lock before yielding.
Retained GUI arrays own their storage and cannot pin the writer's buffers.
No slicing or printer instruction changes. A snapshot regression separately
showed copied SQLite files retained a WAL header and spawned sidecars when
opened read-only. Backup/archived/compact destination files now use DELETE
journal mode before atomic publication; original live run WAL is unchanged.
Affected: replay_view.py, gui.py, snapshot.py, audit.py, algorithm.py. Overlay
key enumeration is snapshotted too. Error-metadata writes after copying also
restore portable DELETE mode. Validate retained render
snapshots while appending, the actual Qt worker, portable single-file reads,
unchanged numerical event/instruction recovery and the main native pipeline.

## 2026-11-13.24 — actual substrate footprints and complete constant-section slabs

Entry layers still used ordinary instruction search. The affine proof now
projects inscribed prior bead capsule prisms after clipping them to the exact
incoming contact slab. Their convex projected footprints, with the unchanged
below-centre rule and tightened overhang allowance, must cover the ENTIRE
first-layer polyline set. The finite bed contributes its actual unbuffered
footprint only when its axial contact condition holds. No ideal source solid
or assumed parent material is installed. This handles vertical attachments
to already printed horizontal beads. Later parities retain the same induction.

The eligible slab range expands to full layer slabs inside the already proved
homogeneous geometric interval, including its first slab. The final epsilon-
offset/partial layer remains ordinary. Store the original geometric region
record separately from the actual skipped range for reproducible recovery.
Select one collision-checked arrival with a read-only speculative planner;
commit that arrival only after the whole block proof succeeds. All rotations
and proof attempts retain the configured arrival deadline; oversized template
path sets decline instead of allocating unbounded work. All rotations
come from configured axes and the geometric ranking. Sources:
affine_shortcut.py, instruction_shortcuts.py, algorithm.py. Validate real
mushroom side contacts, bed edges without lateral enlargement, actual capsule
slab witnesses, low fixtures, interrupted-block recovery, and full-model
independent replay. Nonconstant fields and tangent-following contours retain
ordinary planning unless another certificate applies.

## 2026-11-13.23 — checked lift routes inside affine templates

Actual mushroom templates exposed long inter-layer travels crossing the
already printed plane. Retain direct travels that pass. Collect only the
failing long-travel keys, then rebuild the template once with three-leg
lift/across/approach routes for those keys. Lift plane is max(endpoint build
levels)+maximum_sphere_radius+clearance+3e-6. Re-run ALL envelope, interval,
support and long-travel sweep proofs; a second failure uses ordinary planning.
The chronological front is now the cumulative deposited level, not the
highest nonprinting lift. Every TCP remains at/above that front; no extrusion
occurs while lifting. This preserves the three deposition priorities and
does not add lifts to already validated direct routes. Affected:
affine_shortcut.py, algorithm.py. Validate whole mushroom templates, future
overhead fixtures, checked travel sweeps, resume and physical output.

## 2026-11-13.22 — bound the existing nozzle-tip contact rule analytically

The whole-template box proof conservatively declined cones whose apex is
the TCP: the enclosing box touches the print plane. For the SAME 24-cylinder
cone used by collision.py, a cylinder beginning at z_j>=0 with radius r_j
and a material sphere R has collision-centre distance at/below the tip at
most r_j+sqrt((R+clearance)^2-z_j^2), when z_j<=R+clearance. Subtract R and
maximize over cylinders at the maximum material radius; each expression
is monotone in R, so this bounds all spheres. It must fit the configured
contact_allowance with a tighter margin. This proves the existing local
tip exception for deposition; it does not exempt the arm or distant material.
For travel of length L, also require bound+L/2<contact_allowance, proving
the existing nearest-endpoint contact rule along the full line. Longer
travels use the original sampled sweep once against actual prefix plus a
conservative preceding-cycle copy and chronological current-cycle material.
Older cycles/fixed prefix must be axially unreachable on future copies.
Other component, support, limit, and affine proofs remain mandatory.
Sources: affine_shortcut.py, algorithm.py. Validate tiny contact allowances,
off-axis/non-apex TCP, long travel obstacles, future fixtures, and actual
mushroom versus ordinary independent support/collision replay. These bounds
only apply to the recognized fixed upright cone configuration.

## 2026-11-13.21 — whole-template affine proof before instruction generation

For certified constant-section, identity-mapped, constant-width/height straight
paths, ordinary planning of the first two template layers was still expensive.
affine_shortcut.py now constructs the fixed-rotation algebraic template once
and proves its entire repeated range BEFORE committing anything. Require an
upright held pose with the local geometric/time dominance proof, no tangent
following, a closed two-layer cycle, monotone build-front travel and interval
joint limits. Component origins are affine functions of XYZ. Endpoint AABBs
therefore enclose the continuous straight motion; copying adds the exact
component translation interval. Existing material must be separated from the
whole envelope. New material is bounded by a conservative collision-sphere
radius below the instantaneous advancing front, or requires full 3D separation.
Co-translating machine components retain their checked relative OBB pose;
other pairs require disjoint swept AABBs. No collision exception is introduced.

Support uses actual parallel entry beads. Project their planar capsules into
the chunk frame, shrink radii by 1e-6 mm, use inscribed GEOS round buffers,
and require complete target polylines to be covered by preceding footprints
buffered with the tightened h*tan(overhang)+contact_tolerance allowance. Check
entry->parity1, parity1->parity2, parity2->parity1. This establishes contact
for every point and every repeat by induction, without per-layer/instruction
sampling. Failures restore the consumed paths and use the ordinary planner;
storage/cancel failures propagate. Commit one compact recipe with physical
heights, exact translated material, and a normal recovery boundary. Sources:
affine_shortcut.py, instruction_shortcuts.py, algorithm.py. Validate real
mushroom, obstacle/limit/taper counterexamples, footprint gaps, actual FK and
material equivalence, and interrupted block recovery. This sufficient proof
can decline printable curved/variable-width or low-clearance chunks; they
retain ordinary planning. Geometry/output/material data still have finite cost.

## 2026-11-13.20 — batch material arithmetic and template contact queries

Profiling showed thousands of tiny sphere/support operations within each
two-layer certificate. CollisionWorld.deposit_many uses the SAME segment
counts ceil(length/min(w,h)), midpoint fractions and conservative radii as
individual deposit calls, assembled in NumPy. The planner records each actual
polyline occupancy as one numerical block; recovery still reconstructs from
accepted commands/physical bead heights. Certificate contact queries batch
the identical ordered samples per instruction BEFORE adding its material.
For exactly affine fixed-rotation traces, coalesce support capsules by the
same endpoint-union rule already used in ordinary planning. Curved traces
keep all pieces. Collision sphere samples, contact tolerances, chronology,
and sweep samples remain unchanged. Affected: collision.py, planner.py,
instruction_shortcuts.py, algorithm.py. Validate arrays against scalar
deposit across nonuniform/zero-length segments, scalar/batch contact results,
recovery and actual complete mushroom runs. Costs still scale with emitted
material/output data; this removes Python per-sample overhead, not checks.

## 2026-11-13.19 — support validation after final path preparation

Straight identity paths were support-sampled, compacted by an exact collinear
proof, then recursively support-sampled again. Circle proposals likewise
checked both discarded and final representations. Move planned-path support
validation after these preparation-only recursions. The final path still
gets the same support-spacing bound, contact tests, physical height and bridge
policy; executed FK motion is still checked separately. No instruction is
committed before its final support check. Removing duplicated preliminary
sampling changes incidental sample phases on redundant straight vertices,
not the maximum permitted sample interval or the underlying physical test.
Affected: planner.py, algorithm.py; validate unsupported material rejection,
circles, affine paths, and actual mushroom output/extrusion equivalence.

## 2026-11-13.18 — batch exact wrist endpoint arithmetic

The orientation cache retained the algebra but still rebuilt every candidate's
component frames and scalar angle/time calculations on every arrival. Compile
the actual FK rotation matrices for every legal Euler representation once,
then use NumPy batched matrix products for XYZ, actual tip/normal/tangent,
limits, fidelity and the same five ranking terms. Per-axis triangular/
trapezoidal duration and missing-speed/count rules are unchanged. Candidate
component frames are materialized by the original FK only when requested
(for example by collision checking). Limits and fidelity still filter every
new target. This is exact algebra for the detected topology; custom chains
keep numerical IK. Affected: wrist.py, quality.py, kinematics.py, algorithm.py.
Validate scalar versus batch qualities and FK, nonzero TCP, all wrist Euler
orders, changed reach, cache hits/misses, partial angles, timing and collision.
No geometric, collision or material sampling limit changes.

## 2026-11-13.17 — reuse point-independent exact wrist rotations

Profiling the real mushroom found repeated exact wrist/Euler construction
at each tiny fill-path arrival dominated planning. Rotation alternatives
depend on normal, optional constrained tangent, current rotary coordinates,
mode, seed count and motor speeds, not target position. A bounded 64-entry
per-kinematics cache retains ALL legal orientation branches before XYZ
reachability filtering. Each new target still computes XYZ, checks all joint
limits and fidelity, scores the same geometric priorities, and runs ordinary
travel/deposition/support/collision checks. Cached failures at one XYZ must
not remove a branch reachable at another point. Nonrotary antiparallel
normal alignment now uses a deterministic perpendicular axis independent
of the unconstrained path heading; normal alignment remains exact. Sources:
wrist.py, kinematics.py, algorithm.py. Validate cached versus uncached ordered
results, targets moving into/out of translation reach, changed winding and
normal, and real mushroom runtime. This is reuse of exact algebra, not reuse
of collision or material-history decisions.

## 2026-11-13.16 — three-dimensional separation from a vertical bed

The real mushroom reproduction revealed a conservative certificate rejection:
a bed tilted 90 degrees spans the whole build-axis height range, although
the nozzle and arm are separated from its plane. Retain the existing 1D
separation proof, then try a sufficient full-3D AABB proof. For each component
collect its part-space swept-sample AABB [l,u]. All copies k=1..K lie inside
[l+min(H*a,K*H*a), u+max(H*a,K*H*a)]. Separation from a fixed component's
enclosing swept-sample AABB on ANY coordinate proves those sampled poses
cannot meet throughout the translation interval. The same conservative test
covers future copied material versus fixed fixtures. Previous/current-cycle
checks and older-material/prefix rules remain mandatory. This adds a
separating-axis proof, not a collision exception. Collision precision remains
the existing sampled-motion precision. Affected: instruction_shortcuts.py,
algorithm.py; validate real tilted mushroom cycles and the existing overhead
obstacle/limit counterexamples. General changing-bed symmetry remains excluded.

## 2026-11-13.15 — instruction cycles in the chunk's own build frame

Previously instruction reuse rejected every nonidentity chunk frame, even
after proving its sections homogeneous. Mushroom side chunks therefore
planned every layer despite an upright nozzle over a bed tilted 90 degrees.
For chunk build axis a=R_chunk*Z and constant bed rotation B, translations
are p_k=p+k*H*a and q_k=q+k*H*(B*a,0_rotary). The old global-Z/pure-bed-yaw
family remains eligible. Other varying-bed cycles decline until a symmetry
is proved. Endpoint and intermediate frame behavior, cycle closure, joint
limits, direct prior-cycle support, sampled sweeps, and older/fixed obstacle
separation are still required. Separating envelopes project along a in part
coordinates. Compact instruction recipes retain both point and joint axes;
old recipes default to their old Z translation. Bulk collision occupancy
and physical support beads translate by the same vector. No per-copied-layer
IK, contour generation, support sampling, or collision sweep is performed.
Affected: instruction_shortcuts.py, instruction_blocks.py, collision.py,
support.py, quality.py, planner.py, algorithm.py. Straight upright nonrotary
continuation also avoids redundant local analytic IK only when all remaining
upright members of that solver family have identical XYZ: TCP on tool Z,
exact build-normal alignment, and no distinct upright home-bed alternative.
Different Euler/head-yaw representations cannot reduce that XYZ lower-bound
time and add rotary work. Otherwise it compares the candidates normally.
Validate rotated recipe round trips, actual mushroom
side cycles, prefix recovery, future obstacles and limits, and retained legacy
cycles. Only certified constant-section interiors qualify; entry/exit layers
and template certification still cost work, and material/output size is linear.

## 2026-11-13.14 — user's geometric priorities before motion cost

Previously IK ranked rounded fidelity bins before negative body height, body
angle, body-reference distance, and time. Conventional held-wrist candidates
also bypassed comparison with bed alternatives. All pose solvers now share
quality.py: d=TCP-target+L*tool_up; rank (max(0,-d_z),
atan2(norm(d_xy),max(d_z,0)), norm(TCP-target), time_or_move_count,
move_count). Normal/tangent/position tolerances remain hard constraints.
Only numerical zeros (1e-9 mm, 1e-10 rad) are identified; other scores are
unrounded. Body angle and height use the explicit reference point, while
distance is actual TCP error and can reach zero. Ideal geometric candidates
are tried first; only their rejection triggers bounded clearance/numerical
alternatives. Nonideal alternatives from those sources are compared together.
Held-wrist continuation participates in that order. No safety or geometric
tolerance is relaxed. Sources: quality.py, kinematics.py, wrist.py, planner.py.
The full mathematics is in ALGORITHM_MATHEMATICS.md. Validate upright bed
rotation versus cheap sideways head rotation, changing field normals despite
held-wrist tolerance, all XY quadrants, partial angles, and collision fallback.
Finite numerical searches still do not prove a global optimum for custom
chains. The preserved mushroom run 20261113T190843-33e56b16 actually already
contains 980 side extrusions with a 90-degree bed tilt and upright nozzle;
this correction is not represented as repairing a nonexistent sideways pose
in that particular saved run.

## 2026-11-13.13 — rounded bead contacts match infill and reconstruction

Actual Benchy prefix contacts exposed a material-model mismatch: gap coverage
and simulation use flattened beads with circular end joins, but support used
uncapped rectangular boxes. Points at/near track ends could therefore be
reported unsupported despite contacting the modeled deposited bead. Support
now uses the same planar capsule extruded through physical height. Closest
points are exact (2D capsule times a height interval); exact variable-radius
centerline distances accelerate horizontal layers. Tilted-contact fallback
retains the old body-box witness, then adds a 64-sided INSCRIBED end-cap prism
clipped to the unchanged contact slab. Its radial deficit is
r*(1-cos(pi/64)); it never expands the actual circle. AABB is exactly
L/2*abs(t) + r*sqrt(t*t+s*s) + h/2*abs(n). Bulk recovery and material copying
use the same bounds. No contact/overhang tolerance, below-center rule, bridge
role, source geometry, joint limit or collision check changes. This is a
consistent extrusion model, not permission to accept a rejected job. Affected:
support.py, algorithm.py, deposition support tests; research rollback bounds
are updated too. Validate endpoint witnesses/rejections, tilted beads, planar
cache versus general queries, recovery and actual failed Benchy contacts.
Whole Benchy completion remains unconfirmed.

## 2026-11-13.12 — recovery-block height transport and partial-angle verification

The actual recovered Benchy prefixes exposed a remaining metadata transport
bug: compact templates stored bead_height but their fixed-field expansion
dropped it. instruction_blocks.records now retains that optional value and
validates positive finite heights; old templates retain None. No translated
motion/copy optimization changes. Both actual Benchy prefixes were compared
instruction for instruction: 5,533 commands (smoothing off) and 5,161 (on)
retain identical joints, positions, normals, filament and timing; all 3,704 / 
3,408 deposition commands recover their checked physical heights. Affected:
instruction_blocks.py, algorithm.py and test_recorded_bead_height.py.

The user's partial-angle requirement is verified separately: analytic bed and
wrist IK already builds continuous SO(3) rotations from actual normals/tangents,
then enumerates legal Euler representations without rounding to a degree grid.
The 90-degree values in broad numerical initialization are seeds, not permitted
angle restrictions. Regression coverage exercises 17.3, 42.5 and 66.2-degree
slopes. The actual saved-machine verification additionally checks endpoint
collisions and travel sweeps about X/Y, and counts non-quarter bed angles in
the real accepted Benchy deposition prefixes. This verifies rotation freedom;
it does not imply complete Benchy geometry or whole-model printability.
Evidence: artifacts/autonomous-validation-20261113/partial-rotation-verification.json.

## 2026-11-13.11 — preserve physical bead heights for native quality checks

Planner field paths already compute physical standoff h_phys independently of
deformed layer height. Checkpoint logs kept it, but native jobs discarded it;
simulation and saved-job support verification substituted the nominal setting.
Curved field prints therefore had the wrong reconstructed height/width, making
fidelity comparisons unreliable. Each newly accepted extrusion now records its
existing checked bead_height (no changed joint motion or filament). Native
schema 3 preserves that optional number; readers retain schema 2 and legacy
dictionary compatibility. Recovery hydrates older accepted prefixes from their
checkpoint bead dimensions. Simulation uses recorded h when present and derives
w=extruded_volume/(executed_length*h) from the actual FK trace and filament,
never from source-mesh matching or planned point/normal annotations. Saved-job
support checks use the same h per sampled command. Old jobs/G-code retain the
previous inference, explicitly described in metrics; legacy bead mode remains.
Recorded-height reconstruction is material-model revision 4. This is geometry
metadata, not a thermal/flow simulation or an independent measurement of bead
shape. Affected: planner.py, export.py, simulation.py, support.py, algorithm.py
instruction_blocks.py and native/reconstruction tests. Compact recovery-block
expansion retains the new field, including old templates with no height.
Validate curved-command round-trip heights,
old schema compatibility, invalid metadata rejection, actual cube output and
interrupted-prefix recovery. Full Benchy quality is still unconfirmed.

## 2026-11-13.10 — antiparallel downward build directions

The generalized and geodesic field targets used cross(direction,Z) as a
rotation axis. Both +Z and -Z have zero cross products; -Z was incorrectly
assigned no rotation, losing exactly downward propagation. build_alignment_vectors
now computes theta=atan2(norm(cross(d,Z)),d_z) and uses X as a deterministic
perpendicular axis for the exactly antiparallel singularity. The existing
configured maximum field angle still caps theta; no machine limits change.
General nonzero cross products retain their direction, including nearly
antiparallel vectors. Geometry, material and machine checks remain intact.
This fixes directional geometry math, not a notebook extraction. Affected:
math3d.py, field.py, deformation.py, algorithm.py and direction regression
tests. Tests cover upward, exactly downward, almost downward and capped
rotations. Real horizontal-cap Benchy field experiments remain in artifacts;
no complete model is asserted.

## 2026-11-13.9 — exact contact witnesses on tilted bead boxes

Previously MaterialSupport.contacts found the Euclidean closest point on each
earlier oriented bead box, then required that single point to lie in the axial
contact slab and lateral overhang disk. The closest point can lie outside the
slab although a different point on the SAME box satisfies both constraints.
This incorrectly rejects tilted earlier beads. The old sufficient witness stays
as a fast path. On rejection, clip each eligible box B to
S = {x : |n dot (x-P)| <= tolerance}; project B intersect S into the plane
normal to n; compute its exact convex hull and GEOS distance to projected P.
Accept iff that distance <= h*tan(max_overhang)+tolerance (or the existing
anchor radius). Clipped vertices are the original eight corners inside S plus
the twelve edge intersections with either slab plane. Convexity makes their
projected convex hull the exact projected solid, including line/point cases.
The old below-center condition, bed, bridge and substrate rules remain. The
candidate AABB is the exact bounding box of that contact cylinder:
e_i = radius*sqrt(1-n_i^2) + tolerance*abs(n_i). Neither contact tolerance nor
overhang allowance is increased.
This corrects the existing bead-box model; it does not assert that this model
is a physical extrusion simulation. New math, not a notebook extraction.
Affected: support.py, algorithm.py and tests/test_deposition_support.py.
Validation: explicit tilted-box witness and rejection examples, original
support tests and real radial Benchy path replay; complete machine runs remain
pending. Current machine printability remains undetermined.

## 2026-11-13.8 — narrow ribs in top-sampled field domains

Previously adaptive gap paths were generated only with midpoint section
sampling. Field domains deliberately use top section sampling, so narrow
attachment ribs disappeared until they were wide enough for a nominal
perimeter. That can leave a later perimeter without earlier deposited material.
conventional_paths now separates the gap-coverage decision (adaptive_gaps)
from section sampling. Built-in field preparation requests this pass explicitly;
identity preparation and the default direct-call behavior retain their existing
sampling. The existing deterministic medial-axis proposals, minimum width
w_min = gap_min_width_ratio * line_width, exact continuous GEOS containment
and width bound w <= 2*distance(segment, residual boundary) all remain.
Inverse mapping, actual material support, IK and collision checks remain
mandatory. No changed section heights or source geometry. This is new path
coverage logic, not a notebook extraction. Affected: conventional.py,
preparation.py, algorithm.py and test_adaptive_gap_fill.py. Validation includes
a narrow top-sampled rib, hollow-interior protection, prepared-width round trips
and actual Benchy investigations; full model completion remains unconfirmed.

## 2026-11-13.7 — optional preserved-core field constraint

Whole-Benchy experiments unnecessarily deformed its already printable pedestal
and base. field.py now accepts an optional fixed_region solid. Exact point
containment plus surface distance <=5e-8 mm identify its domain vertices; all
vertices of incident tetrahedra become fixed, retaining their original positions
and exact identity affine maps. Existing bed/contact constraints remain. The
fixed bounds/counts are logged. This is currently used only by the investigation
scripts: normal production selection is unchanged. The experiments additionally
constrain free build coordinates above the original branch-contact minimum.
All geometry, machine and material acceptance gates still apply; no Benchy
completion is asserted. New domain-constraint mathematics, not notebook
extraction. Affected: field.py and algorithm.py. Actual fixed-base field and
physical-path results remain pending in the autonomous-validation artifacts.

## 2026-11-13.6 — bounded overhang gaps in layer-spacing proposals

The detailed whole-Benchy material witness showed a height proposal of
0.376734 mm whose underside still had field coordinate 0.439017, instead of
the previous plane 0.4. The exact intersection was 0.413501 mm away. The ray
left/reentered the source across a 0.030940 mm overhang gap; the previous
connected-ray rule discarded the exact hit and used a local-gradient
extrapolation. It therefore shortened the bead, causing the material gap.

field_spacing.py retains its connected-ray rule as the first choice. If there
is no connected hit, it may propose the nearest exact preceding-plane hit only
when BOTH cumulative out-of-solid length along that ray and absolute deviation
from the local-spacing fallback are <= chord_tolerance. Larger void jumps
remain rejected. The source does not represent the new bead volume before it
is deposited; a small overhang can legitimately cross that boundary. The
separate actual earlier-bead/finite-bed support check remains mandatory, so
this is a bounded height proposal, not permission to extrude across air.
No field, IK, collision or material predicate is bypassed. Affected:
field_spacing.py, field.py, algorithm.py. New mathematics, not notebook
extraction. Evidence: witness-whole-probe3.txt under the autonomous-validation
artifacts. Complete Benchy and the remaining model matrix are still unverified.

## 2026-11-13.5 — physical first-layer bed contact

Refining undersides did not remove the experimental whole-Benchy first-layer
gap: it remained 0.030 mm. The spacing ray left the object's boundary before
reaching the preceding field plane, so its local-gradient fallback extrapolated
the layer height instead of contacting the actual bed, which extends beyond
the source footprint. field_spacing.py now optionally proposes the exact bed
intersection h=(q_z-z_bed)/n_z only on the first deformed layer, for n_z>0,
h>0 and |h-h_previous_proposal|<=chord_tolerance. It cannot introduce tall
support columns. RotationField supplies this plane only for bed-rooted domains;
attached domains retain their previous rule. All actual finite-bed, material,
flow and machine-motion checks remain mandatory. This corrects the physical
height proposal and does not waive a field-support rejection or prove a complete
job. New mathematics, not notebook extraction. Affected: field_spacing.py,
field.py, algorithm.py. Full physical and model re-tests are pending.

## 2026-11-13.4 — physical underside interpolation refinement

An independent proposed-bead check of a nonfolding whole-Benchy candidate
rejected its very first wall: interpolated bead undersides floated 0.030 mm
above the bed despite endpoint heights derived from exact layer intersections.
The previous inverse mapper bounded centerline chord error by 0.04 mm and
height variation by 0.02 mm, each comparable to/exceeding the 0.02 mm physical
support tolerance. Normal/height interpolation together could therefore destroy
the endpoint contact before any machine search.

field.py now additionally bounds midpoint underside error. For mapped endpoint
(q_a,n_a,h_a), (q_b,n_b,h_b), it compares (q_a+q_b)/2 -
normalize(n_a+n_b)*(h_a+h_b)/2 with the exactly mapped midpoint underside.
Recursive splitting requires error <= 0.25*min(0.03,layer_height*0.05).
The existing centerline/height checks and depth limit remain. The localized
duplicate-point rule is restricted to height error above the underside bound,
with normal-induced underside change below half that bound and spatial
localization <=1e-4 mm. This also handles height jumps smaller than the old
0.02 mm height threshold. Unresolved
underside error raises MAPPING_TOLERANCE. Final sampled physical support and
actual joint-motion checks remain authoritative. No model is declared printable
on this refinement alone. This is new physical error control, not a notebook
extraction. Affected: field.py and algorithm.py. Evidence is in
artifacts/autonomous-validation-20261113/physical-path-probe.txt; repeat full
physical-path and full model validation are pending.
An optional diagnostic-only radial argument to RotationField also allows the
existing attributed notebook radial objective on an attached domain while
retaining its exact contact constraints; normal production selection is unchanged.

## 2026-11-13.3 — retained mesher evidence

Previously error-response input/output and TetGen skipped-facet files disappeared
when the worker's temporary directory closed, leaving only its error string.
meshing.py now copies the exact input, native text, JSON response and any
_skipped.face/_skipped.node files into the run before retry/classification.
Volume rejection additionally retains returned nodes/cells and reports exact
zero-volume/nonfinite counts and source/returned volume. Limits and rejection
predicates are unchanged. This is new diagnostic/recovery plumbing, not a
notebook extraction. The normalized-quality Benchy probe remains rejected by
the existing volume gate and is not enabled for production. Actual-model
investigations remain under artifacts/autonomous-validation-20261113.

## 2026-11-13.2 — curved attachment distance and smooth-circle motion spans

After meshing recovery, upside-down Benchy chunk 2 exhausted its field shapes
before machine reachability. Its curved attachment contains fixed noncoplanar
tetrahedra. The alternate geodesic chart assigned all attachment vertices zero
distance, producing zero gradients in those cells and abandoning the candidate.
deformation.py now sets boundary distance b_i=z_i-min(z_boundary). A virtual
source connects to fixed vertex i with nonnegative weight b_i; mesh edges keep
Euclidean lengths. Because boundary Z is 1-Lipschitz, shortest paths retain
every prescribed boundary value. Fixed vertices still map to their exact
contact positions. Optional distance smoothing solves the proper Dirichlet
system A_ff d_f = d_original_f - A_fb b, then restores d_b=b. Flat contacts
retain the original zero-boundary problem. All field and physical gates remain.

Separately the smoothing-on full run exhausted first-layer motion search on
an off-center fitted circular perimeter. Four quarter-circle anchors required
extensive subdivision and repeated IK alternatives. circle_path.py now accepts
a chord bound; planner.py requests sag <=0.2*chord_tolerance, choosing
n >= 2*pi/(2*acos(1-sag/r)), at least four and at most 4096 spans. Fitting still
bounds the entire original polygon within min(0.6*chord_tolerance,0.1*line_width).
Actual joint interpolation is checked against the intended circle using the
remaining chord-error allowance; collision/material checks and rotary movement
remain enabled. No tolerance or time limit is relaxed. These are new algorithms,
not notebook extractions. Affected: deformation.py, circle_path.py, planner.py,
algorithm.py. Full Benchy field and smoothing re-runs remain pending; no axis
inadequacy is established by these geometry/search failures. A diagnostic-only
normalized-quality worker mode (meshing.py and meshing_worker.py) also permits
boundary subdivision with epsilon 1e-12 while retaining quality refinement;
production selection is unchanged pending the actual Benchy field probe.

## 2026-11-13.1 — normalized meshing retry for Benchy boundary reports

A full upside-down Benchy run, shortcut slicing disabled and smoothing off,
completed the first chunk but stopped on chunk 2 with FIELD_DOMAIN_INTERSECTION.
Previously reported self-intersections went directly to boundary simplification,
whereas native facet-recovery errors already received a normalized retry.
Direct native probes of the unchanged saved boundaries established that both
remaining chunks pass that retry. Chunk 2 produced 17,249 tetrahedra with total
volume 14971.933908 mm^3 versus boundary volume 14971.937636 mm^3; chunk 3
produced 97 cells with matching 2.206707803 mm^3 volume. The former error is
2.49e-7 relative, within the existing 1e-6 relative volume gate.

meshing.py now routes the first self-intersection report to the same existing
unrefined worker: x'=(x-mean(x))/max(axis extents), relative epsilon 1e-12,
then inverse-transform returned nodes. The exact vertex/face input is unchanged;
the worker may subdivide its boundary and insert nodes under existing bounds.
There is one retry sharing the original deadline. Positive finite tetrahedra,
volume, field folds, substrate constraints, layer ordering, inverse mapping,
machine limits, collision and actual material-support gates are unchanged.
If the retry fails, the existing bounded cleanup/error classification remains.
This is a numerical mesher decision, not a notebook extraction or proof of
machine reachability. Affected: meshing.py and algorithm.py. Evidence:
artifacts/autonomous-validation-20261113/boundary-probe.txt. Full Benchy
and smoothing-on completion remain pending; no axis inadequacy is established.

## 2026-11-12.9 — process-safe WAL commits and atomic schema creation

The terminal requirement concerns process termination. Revisions 5–8 forced
physical disk synchronization at every small accepted path as well, causing
most actual runtime to wait for disk I/O. Revision 8 still spent 497/749 sampled
stacks in commit despite the favorable small PERSIST benchmark. A subsequent
40-commit WAL/FULL benchmark took 15.09 s; WAL/NORMAL took 0.583 s under the
same concurrent validation workload. Small benchmarks are load-dependent and
do not establish a complete slicing speedup.

snapshot.py now uses WAL/NORMAL. Every completed path/cycle commits atomically
to SQLite's on-disk WAL, retaining all accepted commands and bead dimensions
after Python/terminal termination. SQLite synchronizes at WAL checkpoints.
SN_SLICER_POWER_LOSS_PROTECTION=1 selects WAL/FULL for physical synchronization
at every commit. NORMAL may lose recent committed transactions following an
OS crash/power outage; SQLite documents application-crash durability in either
mode. No machine, geometry, support or collision decision is changed. Recovery
opens an existing WAL/journal read-write through SQLite before read-only use.
Keep sidecars beside interrupted logs; explicit Save/backup and clean close
produce a self-contained database. Never copy a live database alone manually.

All initial CREATE statements now run in one explicit SQL transaction, avoiding
a separate synchronized transaction per schema object. A process killed during
schema creation leaves no usable input record and is ignored by discovery.
This is new logging/recovery engineering, not notebook extraction. Affected:
snapshot.py, algorithm.py and README.md. Native benchmark traces are in
artifacts/real-model-validation; actual model/recovery validation is pending.
Reference: https://www.sqlite.org/pragma.html#pragma_synchronous.

## 2026-11-12.8 — reusable durable journal for Windows

Version 7 batching alone still spent 709/999 idle-inclusive branch samples in
disk commits. A real-disk benchmark of 40 commits, each inserting 8192 bytes,
measured DELETE 28.2744 s, TRUNCATE 0.5545 s, PERSIST 0.3455 s. The native
SQLite deletion of its journal, rather than the required full synchronization
alone, was the major cost on this computer. snapshot.py now uses
journal_mode=PERSIST, synchronous=FULL, journal_size_limit=1048576. SQLite
zeros the reusable rollback-journal header on commit instead of deleting the
file. Atomic rollback, locks, boundary commit points, exact record contents,
and explicit backup behavior remain unchanged. The size limit bounds the
retained journal after a transaction; large active transactions may exceed it.
Do not remove a journal from an interrupted job before SQLite recovers it.
Original logs are preserved and retain their original journal modes.

This is new recovery engineering, not notebook extraction. References:
https://www.sqlite.org/pragma.html#pragma_journal_mode and
https://www.sqlite.org/atomiccommit.html#persistent_rollback_journals.
Benchmark evidence: artifacts/real-model-validation/durable-journal-benchmark.txt.
The commit microbenchmark is not a prediction of whole-model speedup. Actual
model, termination and regression validation are pending for this revision.

## 2026-11-12.7 — diagnostic commit batching without losing accepted boundaries

An actual 30-second Windows Stress 01 branch sample with idle stacks included
spent 1267/1499 samples in StateLog.flush (84.5%). Previously every 64 events
or 0.25 seconds caused a FULL synchronous rollback-journal commit, including
many debug sweeps inside unfinished paths. snapshot.py now batches intermediate
diagnostics up to 4096 events or two seconds. Every resume_checkpoint, failure,
completion and existing geometry milestone still commits immediately with FULL
synchronous protection. Every mathematical record is retained; only disk
transaction grouping changes. Last completed path/cycle instructions and bead
dimensions remain durable. Explicit saves and close still flush. An abrupt
termination can discard up to the buffered unfinished-path diagnostics; that
path was already required to be recomputed. No kinematic, collision, support,
field or route decisions change. This is new logging/recovery engineering,
not notebook extraction. Thirteen focused recovery/state tests passed. A real
CLI cube was terminated and automatically recovered, matching all 1,441 final
commands exactly; evidence is termination-validation/attempt-20261112T221840-4962a0/result.json.
Actual Stress 01 preview recovery restored 3,747 commands and continued beyond
layer 60. Full-model recovery restored 27,189 commands at a verified path
boundary. A later profile still showed 70.9% commit waits, leading to revision 8.
Evidence: artifacts/real-model-validation/version6-branch-idle-profile.txt.

## 2026-11-12.6 — supported core staging and numerical field boundaries

Previously the entire conventional central core was printed before its outboard
branches. Stress 01 therefore installed future stem material above each branch
attachment, unnecessarily obstructing subsequent print-head motion. Version 6
stages eligible supported conventional cores and releases their attached branches
before continuing upward. For each child attachment interval [a,b] in the parent
axis, candidate cuts are z = low + ceil((b-low)/h)h. Cuts strictly inside any
attachment interval, within h/2 of either end, or failing positive-volume,
connectedness and volume-conservation checks are rejected. Flat supported parent
domains only are eligible. Each branch retains its exact partition and attachment;
its fixed substrate becomes the actual completed parent stage. Continuation has
explicit order dependencies on the released branch subtrees as well as its parent.
The independence certificate computes the transitive dependency closure.

Virtual cuts preserve global infill parity (local layer + stage layer offset).
They do not introduce solid roof/floor skins: skin-neighbour sections read the
immutable full core in stage coordinates, while deposited paths and collision
occupancy still use only the current stage. Future core material is genuinely
unprinted; collision and material checks are not waived. Cache keys include the
skin context, stage flags, parity offset and numerical library versions.

Separately, nearly flat boundary facets previously reached TetGen despite
successful meshing, producing effectively zero-volume tetrahedra and unsuitable
field candidates. Version 6 first attempts Manifold boundary simplification at
min(1e-6 mm, chord_tolerance * 1e-3), on a private field domain only. Adoption
requires fewer faces, a closed positive solid, unchanged Euler characteristic
and component count, remaining vertices within 1e-12 mm of original coordinates,
and absolute volume change <= max(1e-6 mm^3, |V|*1e-9). The library's geometric
bound and measured changes are logged. Other candidates retain the original
boundary. All inverse, layer-order, forward-normal and final deposition checks
remain mandatory.

Affected: core_staging.py, chunks.py, config.py, conventional.py, field.py,
preparation.py, prepared_cache.py, planner.py and algorithm.py. These are new
decisions, not notebook extractions. Initial native-field probes for original
chunks 2, 6 and 13 retained exact source vertices and produced accepted
volume-weighted-gradient fields; measured volume changes were respectively
3.23e-7, 4.04e-7 and 1.82e-7 mm^3. The actual staged Stress 01 partition
contains 16 certified chunks, with volume error 1.8122e-6 mm^3 and maximum
pairwise overlap 1.7885e-9 mm^3. Thirty focused tests passed, including explicit
stage dependency and internal-skin/parity tests. The full Python 3.15.2 suite
then passed 205 tests; one optional OCP/CAD test was skipped (OCP unavailable).
Eight existing Trimesh numerical warnings remain. A real CLI process was killed
after 82 written commands, then recovered by repeating its command; all 1,441
completed commands exactly matched an uninterrupted baseline. Evidence lives in
artifacts/real-model-validation/version6-regression.txt, version6-all-tests.txt and
termination-validation/attempt-20261112T220309-4ff09f/result.json.
Full staged Stress 01 validation is pending;
successful geometry preparation alone does not establish machine printability.
Staging is conservative, does not optimize arbitrary branch schedules and may
decline unsupported or curved parent domains. Interrupted paths/native work may
be recomputed on recovery; committed accepted instructions are retained.
Terminal status callbacks also receive events deferred from chunk animation,
so the configured periodic text progress remains visible during template and
ordinary boundary-layer planning. The GUI still updates at chunk boundaries.

## 2026-11-12.5 — terminal interruption recovery

Previously terminal recovery required an explicit saved-file path. Headless
commands now always record full state, atomically record a job key and process
creation identity, and automatically recover a matching interrupted session
when the same command is rerun. The key includes model digest, complete
machine/settings and isolated selection, excluding output/run directories.
An active matching process is distinguished from a dead/reused PID. Completed
jobs are excluded. `--resume-latest` selects the latest stopped terminal job;
`--fresh` explicitly starts again. Saved input/profile remain authoritative.

SQLite commits each completed path or certified instruction-cycle checkpoint
with FULL synchronous rollback-journal protection. Recovery restores the last
committed completed boundary, exact saved instructions, machine pose and
deposited material. An unfinished path is recomputed; unchanged-path hashes
are verified before accepting its saved prefix. The original run is retained.
Isolated chunk recovery retains its selected chunks and assumed-parent mode,
and remains a preview with printer export disabled. It cannot become a full
job through recovery. Normal GUI recovery restrictions remain unchanged.
Recovery runs immediately embed their inherited accepted instructions,
checkpoint and bead dimensions before preparation/reconstruction. If recovery
is itself terminated during that work, its log can restore that inherited
boundary independently of the original file. It does not mistakenly fall back
to zero progress because copied instruction events were not yet emitted.

Completed immutable chunk preparations can be reused only when complete
archive hashes, chunk/attachment/substrate arrays, settings, all source-module
bytes in the transitive geometry dependency closure, Python version and
numerical-library versions match. Changed or absent
caches are regenerated. Cache reuse does not reuse any machine-motion search
or waive support, collision, inverse-map or IK checks. Native work killed
before a completed preparation boundary must be redone. Decomposition and
material reconstruction still run, so restart latency is not zero.
The geometry dependency closure is derived from local imports, including the
native meshing worker. Logging/format plumbing is excluded explicitly. Motion,
GUI and recovery changes therefore do not discard independently verified
geometry preparation; any changed geometry dependency still invalidates it.
Version 5 reconstruction journals accepted instructions in literal blocks of
2048 and records reconstructed collision occupancy as one exact array payload,
instead of re-encoding every sub-trace deposit. The same forward-motion traces,
support boxes and collision spheres are computed; only their redundant recovery
journaling is batched. Partial recovery keeps the embedded inherited boundary.
Text progress is emitted per block without replaying chunk visualization.
Recovery also bulk-loads the unchanged support-box R-tree once after rebuilding
its exact boxes, and omits the optional planar-layer cache during that rebuild.
The complete oriented-box union remains authoritative, as for translated
instruction cycles. This avoids thousands of incremental index insertions and
temporary polygons; subsequent new deposition rebuilds the usual layer cache.
Version 5 now prepares fields per chunk when full geometry preflight was not
explicitly selected. Previously shortcut slicing implicitly preflighted every
field before planning anything. The root/checkpoint can now progress before
unrelated later fields are prepared. Each current field still passes its full
checks before use, and complete-job export still requires every chunk.

Affected: __main__.py, terminal_recovery.py, snapshot.py, recovery.py,
prepared_cache.py, preparation.py, planner.py and algorithm.py. Forced-process
termination/restart validation and remaining Stress 01 outcomes are being
recorded under artifacts/real-model-validation. Abrupt process death can lose
uncommitted work after the last completed checkpoint, never justify exporting
an incomplete plan, and does not start a new process by itself.
Validation forcibly terminated a real Python 3.15.2 / nine-axis CLI cube run
after 22 saved instructions, reran the identical command, and compared all
1,441 completed instructions to an uninterrupted baseline: exact equality.
Original logs were retained. An actual isolated Stress 01 branch also restored
its 2,417-instruction checkpoint and continued with the same preview selection.
Full-model recovery to a later chunk exposed a visualization bug: skipped
earlier homogeneous chunks tried to publish a final instruction before the
saved prefix was restored. Chunk-completion visualization now waits until
the boundary has been restored and there are commands to publish. Hashing and
verification of those earlier paths still run; no geometry checks are omitted.
57 focused regression checks passed after the recovery and normal-cone work;
this does not substitute for full Stress 01 completion, still under iteration.

A clear normal-cone endpoint can require a large wrist change over a tiny
extrusion, causing joint interpolation to leave the desired path. Once per
source segment, the proven wrist chain may first realize those endpoint
rotations at the previous accepted TCP. XYZ is recomputed exactly for that
fixed TCP; limits, endpoint clearance and the ordinary complete travel-route
checks must pass before retract/transform/unretract instructions are emitted.
Material is not deposited during this reorientation. The source extrusion is
then retried with unchanged amount and all normal motion/contact checks.
Failure to find that route remains a bounded search failure, never a waiver.
The existing direct/upward/parked travel candidates now also include bounded
lateral withdrawals for the proven wrist chain. Both held-rotation endpoint
poses are translated by the same part-space offset (radial outward and six
coordinate directions, three bounded distances), then connected and returned.
Exact XYZ compensation retains each endpoint's rotations. Joint limits and
every segment's ordinary swept collision check remain required. This targets
side-printing beside a tall core, where moving along tool-up or bed-up can
approach the obstruction rather than withdraw from it.

Heading-free fallback now explicitly searches its unconstrained rotation about
the original build normal. The previous normal-only solve preserved a few seed
headings and its pose-only numerical objective never optimized a square arm's
clearance around that axis. Up to 24 uniform headings plus four parent-directed
face alignments are tried with the exact original normal. Parent-directed
alignment projects the closest parent direction from an estimated arm center
into the tool plane, so a flat arm face can replace a protruding corner.
Every proposal still passes axis limits, normal fidelity, endpoint clearance,
full motion interpolation, swept collision and deposited-material checks.
These are heading-free candidates only; constrained rotary paths do not gain
unrequested heading freedom. Candidate metadata permits checked air alignment
for a pure heading change as well as a small normal change.
Heading-free search also combines the parent-directed face headings with four
small tilts away from that parent, within the original orientation tolerance.
Searching heading and tilt only separately can miss a valid combined pose.
The combined candidates measure error against the original, untilted normal;
the new reference is never substituted for the original fidelity constraint.

An optional persisted `prefer_geodesic_fields` setting tries the already
validated distance-coordinate charts before compatibility charts on attached
fields. The default remains false while actual-model outcomes are compared.
The old branch-2 chart directed a ball's build normal back toward the tall core;
a distinct geometry-valid distance chart directs it away at the same source
point. This is an alternate parameterization of the identical source solid,
not a change to the part or collision allowances. Both selection orders retain
all determinant, attachment, layer-order, normal-cone, inverse-map and final
machine/material checks. config.py and field.py implement the selection order;
terminal job identity omits the default false flag for older-marker matching.

## 2026-11-12.4 — real-model partition and field iteration

Actual branch planning then exposed SEGMENT_WORK_LIMIT: the best endpoint pose
lay near a bed Euler singularity and forced up to seven subdivision levels.
Planner previously committed that candidate's split tree before testing other
already available endpoint poses. Version 5 records the first split proposal,
tests direct alternatives in existing candidate/group order, and only bisects
if none passes unchanged interpolation, length-ratio, collision and material
checks. It preserves exact endpoint normal and each selected mode's tangent
constraints; configured conventional fallback remains available. Endpoint
quality ranking now ranks directly executable alternatives before subdivided
ones. Search is still bounded and this is not global path optimization.
Actual streaming branch planning reached layer 55, then rejected a joint
interpolation whose mapped path was supported. A candidate with insufficient
executed-motion support is now rejected before material is committed; other
direct poses are tested, followed by bounded subdivision if needed. The same
contact tests remain mandatory. If no candidate succeeds, the material error
is retained rather than suppressed or converted into successful output.
Analytic broad wrist candidates now precede numerical optimization. Optional
numerical wrist search reserves half the remaining segment time for a checked
fallback, including varying-normal paths without tangent constraints.
Actual branch-2 timeout diagnostics show arm/printed-material collisions, not
an invalid tangent frame (Kinematics already projects its heading). A direct
saved-state probe finds endpoint clearance with a 1.5-degree normal adjustment,
within the existing 3-degree tolerance. Version 5 therefore tries 24 bounded
analytic normal-cone targets (radii .25,.5,1 times the configured tolerance;
eight azimuths) before numerical search. Every candidate is rescored and tested
against the ORIGINAL normal and original normal-projected heading, then checked
for endpoint collision. Full joint interpolation, swept collision and actual
material support still run before any instruction is accepted. No tolerance is
increased; this searches allowed orientation freedom that exact-target poses
and a pose-only numerical objective missed. The probe establishes endpoint
clearance only; successful full motion and job completion remain required.
The same cone search is applied to heading-free motion when the user's existing
conventional-fallback option is enabled; otherwise the clear endpoint from the
probe could not be considered after tangent-constrained rotary search failed.
Candidate deposition endpoints are now collision-tested before joint-curve
and sweep work. This is a necessary condition already checked at sweep u=1:
a colliding endpoint cannot be repaired by subdividing the same target. The
saved branch-2 failure spent hundreds of sweep samples on such endpoints,
consuming its time before reaching available alternatives. Clear endpoints
still undergo the complete existing swept-motion and support checks.
For heading-free motion on the proven wrist chain, version 5 also tests holding
the current rotations during a field path when their actual normal error is
within the configured tolerance. Previously the held-rotation proposal was
disabled solely because a field was active, forcing a new orientation on every
tiny segment even when the current one remained accurate and clear. The same
endpoint, swept-motion and actual-material tests decide acceptance. It does
not force a held pose when field change exceeds tolerance or contact fails.
Full Stress 01 preparation later exposed opposed smoothed build normals in
31 cells of branch 6. Version 5 candidate acceptance additionally requires
dot(n_cell,n_vertex)>1e-6 at all four vertices of every tetrahedron. Since
barycentric weights are nonnegative, this ensures interpolated normal progress
inside each cell. Failing candidates remain rejected and other charts are
tested; exhausting them reports FIELD_NORMAL_CHART, a geometry failure.
This does not flip normals, loosen support tolerances or claim impossibility.
An unconstrained notebook-style vertex average can point against a small
incident cell. Version 5 first projects such averages into a shared forward
cone: a 4-variable linear program maximizes a strict incident-normal margin;
when feasible, a convex quadratic objective chooses the closest vector to the
original average under that margin. The normalized result must satisfy every
incident hemisphere again. Empty cones still reject the candidate. This
preserves continuous barycentric normal interpolation and positive local
layer progress; field_normals.py implements the constrained smoothing.
A graph-regularized distance candidate is also available for investigation:
(I+lambda*median(edge_length)^2*L) d_s=d, with contact vertices fixed at zero
and L the positive edge-conductance Laplacian, conductance 1/length^2.
It smooths graph-distance noise before the existing gradient/deformation solve;
the search tries strengths 0, .01, .1 and 1, each with the bounded build-scale
candidates. Every result passes all existing gates, including the forward
cone. The actual branch-6 probe passes determinant, normal-cone and layer-order
checks at smoothing .01 / build scale 1.5, where the unsmoothed chart failed.

Stress 01's supported-footprint extrusion left numerical central-cylinder skins
in its complement. These joined twelve outboard branches into four mesher
domains containing overlapping sliver facets. Version 5 expands the *internal
partition cutter* by min(1e-5,chord_tolerance*1e-3) mm with mitred edges. Both
intersection and difference remain against the unchanged source solid. Every
existing volume, overlap, rootedness and attachment test remains. The direct
model probe now produces the intended root plus twelve attached branches.
The twelve-branch partition successfully reaches deformation instead of the
former TetGen recovery failure. It does not by itself establish printability.
Attachment detection now requires opposite parent/child outward face normals
and at most 1e-6 mm surface separation, rather than the chord-dependent 0.004 mm
proximity that incorrectly included nearby non-contact faces. Contact-to-tet
vertex matching is 5e-8 mm for version 5, compatible with the 1e-8 mm input
weld precision; the previous 2e-6 mm match could also lock interior vertices.
If a genuinely curved contact encloses tetrahedra whose vertices all lie on
that contact, flattening it is impossible without collapse. When the declared
parent solid is available, the alternate chart retains the original curved
contact coordinates. Layer-growth excess must then have resolution-bounded
contact witnesses in the actual parent solid after inverse mapping; it is not
assumed supported by a flat bed. Final planning still checks deposited beads,
IK and collisions. field_substrate.py implements these parent witnesses.

Attached-domain rotation solves now honor field_multiplier, capped by
field_angle, as the original root-domain implementation already did. Search
also tries stronger bounded targets before weaker ones. An alternate chart
uses shortest edge-geodesic distance from contact vertices as its build
coordinate. A volume-weighted gradient solve aligns transverse coordinates;
the existing bounded local untangler may repair a small cluster of cells.
Geodesic candidates try build-coordinate scales 1, 1.25, 1.5 and 2, leaving
fixed contact coordinates unchanged. This changes the slicing parameterization,
not the source model; final mapped-material and motion checks remain mandatory.
Every candidate still requires all determinant ratios above 0.05, exact fixed
contacts, valid layer ordering, inverse-map checks, and final deposited-support
and machine-motion checks. No candidate is accepted merely for completing.
Changes: chunks.py, field.py, deformation.py, config.py, algorithm.py. Saved versions 1–4
retain their prior partition, normal interpolation and nominal-height field
construction; the new physical-height/forward-normal gates apply to version 5.
Actual GUI/model runs,
candidate outcomes, further fixes and validation are recorded in
artifacts/real-model-validation during this ongoing investigation.
An immutable field also caches up to 4096 exact point queries in memory.
Repeated coordinates reuse previously checked containment, ambiguity, normal
and Jacobian results. Returned arrays are copies; the source field never changes.
The initial calculation remains recorded and prepared paths retain all results.
Mapped paths retain physical normal layer-spacing factors. The initial
dot(J*Z,n) projection was incorrect for smoothed normals and finite steps that
cross tetrahedra. Version 5 now intersects P-t*n with the preceding layer's
piecewise-affine build-coordinate isosurface: in each candidate cell,
t=(z(P)-z_previous)/(grad(z) dot n), accepting only positive intersections
whose signed barycentric coordinates lie inside that cell; the first hit is
used. Signed barycentric ray intervals must cover the connected solid from
the bead top to that hit, preventing a query from crossing a void to another
component. An original-cell R-tree bounds the query, with a 4096-entry cache.
For boundary overhangs without an in-solid hit, the local proposal is
h/(grad(z) dot n), still subject to mandatory actual-material checks. Invalid
or nonpositive spacing is rejected. field_spacing.py implements this query.
The first actual Stress 01 branch wall failed support with the projection,
whereas its exact preceding-layer intersections pass the same contact test.
Support probes interpolate these heights; each executed segment uses its mean
physical height for contact and bead dimensions. Extrusion still uses the
original deformed-coordinate layer thickness times det(J), preserving volume.
Prepared-path archives and recovery hashes include the physical-height array.
Mapped segments also subdivide until endpoint height variation and twice the
midpoint interpolation residual are <= the material contact tolerance (so the
constant mean differs by at most half that tolerance at either endpoint).
Previously a mean height over a long varying-height segment could leave its
start unsupported even though the continuously varying path passed. This
retains the constant-height executed-bead model with a bounded approximation;
actual joint-motion support is still independently checked.
At a spacing discontinuity localized within 1e-4 mm after 16 bisections, two
identical position/source samples retain the respective one-sided heights.
Their intervening move has zero length and extrusion; adjacent finite moves
use their own side's height. This represents a piecewise height jump rather
than attempting infinite subdivision. Geometric chord errors still reject.
Isolated-chunk parent-solid witnesses use the same axial contact tolerance and
lateral overhang allowance as prior deposited bead witnesses, rather than an
isotropic closest-surface distance. Standalone/full jobs still rely on their
actual previously deposited beads, never assumed parent solids.
The terminal renderer tools/render_slice_run.py closes its state reader before
creating an off-screen image, so inspecting a run does not hold a database read
transaction across rendering while a slicer is writing.

## 2026-11-12.3 — reduce wrist template work and preflight field failures

Run 20261112T185356-ce5b5bba spent about 275 seconds preparing and planning
chunk 1, then stopped in native TetGen on chunk 2 with access violation
3221225477. Separate probes also reported TetGen recoversubfaces errors;
an independent Gmsh probe reported overlapping boundary facets. This is a
geometry-preparation failure, not a machine infeasibility determination.

Version 4 extends monotone collinear identity-path coalescing to the proven
Cartesian/spherical-wrist topology. Previously this was six-axis only.
Conventional deposition first tries held rotary coordinates: XYZ = R_bed*p -
R_tool*TCP. With rotations fixed, interpolation of XYZ is an affine part-space
line. Endpoint limits and normal alignment are checked, then the existing
interpolation, collision and material-support gates apply. If this candidate
fails, existing analytic/numerical alternatives remain. Pure-yaw Z uses
q_Z=p_Z-TCP_Z exactly. Saved versions 1–3 retain their previous candidate order.

Shortcut jobs preflight field chunks before spending time on homogeneous
templates. Native crashes/internal recovery errors get one isolated retry
using normalized coordinates, no quality refinement, bounded boundary
subdivision and a tighter predicate epsilon; the source boundary is unchanged.
Tetrahedra must be finite, nondegenerate and conserve source volume within
max(1e-6, volume*1e-6). Cell and Steiner bounds remain. Failed retries preserve
the input and produce a specific boundary-recovery diagnostic.

The actual problematic boundary still fails recovery: it is now detected in
10.4 seconds before any instructions are planned, instead of after roughly
275 seconds. No geometry approximation or machine checks were bypassed to
claim a complete Stress 01 job. Fixing that partition/field geometry remains
a limitation. Investigations and measurements: artifacts/shortcut-performance.
Affected files: planner.py, config.py, preparation.py, meshing.py,
meshing_worker.py, algorithm.py, and this log. Validation is recorded with
the benchmark artifacts.

Measured on the saved nine-axis profile, full-state logging enabled: a
30-layer 4x4x12 mm prism took 22.22 s with shortcut disabled and 3.33 s with
it enabled (6.67x). Both used the new conventional candidate path and produced
the same 81.30481587 mm filament amount and 330 deposition moves; the shortcut
adds checked cycle-closing travels. The Stress 01 first-chunk reproduction
fell from the prior measured 270.5 s to 213.4 s (21%); its rotary wall work
remains expensive with smoothing disabled. The prism result is not a claimed
6.67x speedup for Stress 01. 188 full-suite tests passed, with one optional
CAD skip, before the added focused recovery/performance tests. Native retries
share one total meshing deadline and keep the source geometry unchanged.

## 2026-11-12.2 — skip repeated geometry, bulk commands, and chunk visualization

The earlier shortcut still constructed every target layer, compared its paths,
emitted copied commands individually and animated them in the normal GUI feed.
It also displayed template preparation instruction by instruction. The latest
run 20261112T182652-99aa34ae had the shortcut enabled and identified the two
cylinders, but was displaying its template layer 1 when inspected.

Homogeneity remains equivalence of complete mathematical cross-sections normal
to the chunk's local printing axis (local Z after attachment framing), including
islands and holes. The all-vertex-interval and projected-face predicates bound
changes between samples. It is distinct from machine-motion eligibility.
Version 3 orders homogeneous layer paths from a canonical anchor, making the
ordered paths a pure function of the section, settings and infill parity.
After one verified two-layer cycle, the geometry iterator jumps directly to
the end of the repeated interval; it does not generate or compare target paths.
Recovery hashes that section/parity recipe and regenerates the same jump.

Copied numerical commands use vectorized Z translations with preserved
extrusion, normals, roles and guarded timing. One instruction_cycle record
stores the template and repetition count; readers expand it only for physical
output, recovery and the completed-chunk view. Accepted collision spheres and
oriented support boxes are translated in bulk, rather than redeposited or
validated per copied command. The previous cycle certificate remains required.

Chunks containing admitted homogeneous intervals suppress incremental move
events in the live and replay GUI. A chunk_complete event installs their
completed paths in one viewport update and advances to the next chunk. Full
template diagnostics remain in the state log. Version 1/2 saved jobs retain
their previous geometry ordering and recovery behavior. Original runs and
main.ipynb remain unchanged. Output integrity checks also run in bounded NumPy
batches, preserving their acceptance rules without per-command NumPy calls.

Affected files: conventional.py, preparation.py, homogeneity.py,
instruction_shortcuts.py, instruction_blocks.py, planner.py, collision.py,
support.py, audit.py, snapshot.py, recovery.py, replay_view.py, ui_data.py,
gui.py, export.py, config.py, algorithm.py and help documents.

Validation on Python 3.15.2: 188 tests passed, one optional OCP/CAD test skipped;
unraisable exceptions were treated as errors. Tests assert that repeated target
layers never reach path construction/comparison or the ordinary command builder,
that the GUI receives one chunk update, and that compact state/replay recovery
returns the complete command sequence. They compare bulk support occupancy to
ordinary translated bead boxes and retain future-limit/obstacle rejection.
The separate reproduction of latest run 20261112T182652-99aa34ae completed the
entire first chunk at 111533 instructions. It copied 103345 instructions over
138 layers (including the small square upper interval), emitted three cycle
records, and exposed one chunk_complete and zero individual instruction events
for that chunk. It was deliberately cancelled at that boundary, preserving the
original run. Artifacts are under artifacts/chunk-shortcut-blocks.

Limits: complete machine output and the in-memory program still require one
coordinate record per physical command. Initial/transition layers and one
two-layer template per region still require normal motion planning; this work
is hidden from incremental animation, not bypassed. Existing geometric and
cycle-certificate limits remain. Nonidentity fields, custom chains, spatial
intent overrides, failed material induction or separation bounds retain ordinary
planning. Geometry equality does not itself establish machine safety. The
reproduction verifies the first chunk; later field chunks were not completed.

## 2026-11-12.1 — homogeneous regions and printer instruction cycles

Previously Shortcut slicing cached planar paths and still performed IK,
route search, collision and material-support checks for every output move.
There was no homogeneity pass after independent chunk determination.

The new pipeline performs the existing chunk independence certification,
extracts the existing curvature, substrate, support-transition and field
decision into preparation.classify_chunk, then runs
homogeneity.homogeneous_regions in each local chunk frame. It examines
every interval between vertex heights, bounds side-triangle lateral
width, compares complete polygon sections with island and hole topology,
covers entire projected edges, and excludes internal shelves. Its
numerical boundary tolerance is recorded, normally 0.000004 mm.
The exact predicates and controls are catalogued in CHUNK_CLASSIFICATION.md.
Homogeneous identity domains use a fixed reference section within each
interval. At full density the whole interior is solid, so it also avoids
splitting that interior into separate terrace-skin and solid-fill regions.
Independent workers and serial preparation use the same derived data.

Inside an eligible region, instruction_shortcuts.InstructionShortcuts
plans a two-layer cycle, preserving alternating infill parity, and finds
a checked closing travel. Adding 2*layer_height to carriage Z must map
the end pose to the next cycle's start pose with identical other joints
and retraction state. Admission requires the recognized Cartesian or
Cartesian plus spherical-wrist topology, an identity root frame, an
untilted bed, full-height horizontal deposited traces, matching ordered
target paths and material dimensions, and limits valid over all copies.

Before copying, a template verification installs the preceding translated
cycle in a separate collision and material-support state, then checks the
current cycle in command order. It requires direct support for extrusion.
Collision clearance increases by 1e-6 mm, contact allowance decreases by
1e-6 mm, and support tolerance decreases by 1e-6 mm. Swept component Z
envelopes must exclude every cycle older than the preceding one, exclude
the fixed printed prefix for future copies, and separate moving and fixed
machine components throughout the copied height interval. The certificate
check also excludes future deposited material from fixed non-bed components;
the speculative world uses the actual loaded component meshes. The prior-cycle
check and the older-cycle separation establish the material-history
induction. The cycle can otherwise retain its existing rotary motion.

Once certified, copies add a fixed Z displacement to joint Z and
part-space points. Extrusion, normals, and roles are retained. Timing is
copied with a 1e-9 relative and 1e-9 s absolute numerical guard. Writing
each command, updating deposited-material indexes, and cancellation checks
continue. Copies perform no new IK, travel search, collision sweeps, or
support queries. The completed range receives a saved recovery boundary
with path hash and bead dimensions. Copy-output exceptions propagate and
cannot restart ordinary planning over partially written copied commands.
Earlier logs and replays default to instruction_shortcut_version 1.
Fresh GUI slices select current internal versions even after an old resume.

Pure-yaw wrist IK and FK now preserve mathematical Z and the build-up normal
exactly for zero bed/head tilt, avoiding quaternion roundoff that made
flat traces microscopically nonplanar. This changes only that proven
rigid case. IK uses q_Z=p_Z-TCP_Z in this case. Other chains retain their
existing IK and FK.

Changed files include homogeneity.py, instruction_shortcuts.py, chunks.py,
preparation.py, conventional.py, planner.py, kinematics.py, wrist.py, config.py,
recovery.py, dialogs.py, gui.py, audit.py, algorithm.py, and package help resources.
Summary logging permits recovered commands without optional calculation
payloads when instruction mathematics is enabled; it no longer indexes a
missing math field during recovery.
Tests cover a taper, a changing hole, a shelf between layer samples,
actual omission of ordinary path planning on copied layers, recovery at
the copied boundary, and a joint limit violated only in later copies.
They also cover a fixed obstacle encountered only at future heights, copy
storage failure without replanning partially committed output, pure-yaw
height arithmetic, and correct copied-command diagnostic provenance.

Validation on Python 3.15.2: 182 tests passed and one optional CAD test was
skipped because OCP is absent. A subsequent 31-test GUI/recovery/shortcut
check passed with unraisable-generator warnings treated as errors after
moving the preparation yield outside its context-variable scope.
The untouched paused run 20261112T044829-dcee9df2 was reproduced separately
under artifacts/instruction-shortcuts. Its Z 0–4 mm cylinder reused 5631
instructions across 6 layers; its Z 4–58 mm cylinder reused 97240 across
130 layers. The investigation stopped deliberately at the completed
layer-142 recovery boundary, after 108860 total instructions. This validates
the two requested cylindrical regions, not completion of the remaining
rotation-field chunks. Final stricter projected-face predicates independently
retained the same three homogeneous intervals in the saved partition.

Limits include 4096 vertex planes, 4000 template commands, 100,000 template
sweep samples, 1,000,000 prepared target points, and 1,000,000 copied
instructions. The certificate retains the engine's sampled sweep
resolution. It is not a continuous physical certification. Unsupported
chains, fields, tilted beds, material gaps or obstacles can cause
ordinary planning even when a shape is homogeneous. Finding valid
template motions can still encounter existing planning budgets.

## 2026-11-08.3 — reserve time during optional rotary alignment

Stress 01 on revision 2026-11-08.2 reached contour 1, point 22 on layer 0.
Its rotary candidate passed endpoint IK but produced excessive motion
length under joint interpolation. The planner attempted a travel move
back to the segment's start with different rotary axes. This optional
alignment still shared the full source-segment deadline.

In `sn_slicer/planner.py`, when conventional fallback is enabled and
the planner is beyond any prefix it must reproduce, optional alignment
now uses the existing rotary search deadline. If D is the segment
deadline and t is the start of alignment, the alignment deadline is
t + max(0, D - t)/2. The travel planner checks the deadline before
committing any route instructions. If alignment times out, the planner
returns to the outer deadline and retries the same deposition target
with conventional motion. Conventional fallback can broaden the pose
search even when the local seed yields no pose. Existing geometry,
collision and deposited-material checks still apply. This change covers
the optional alignment branch. Other searches retain their own budgets.

The controlled regression forces a timeout during optional rotary
alignment and verifies a checked conventional extrusion. Eight focused
state log and resume tests passed. Resuming Stress 01 from its saved
198-instruction boundary with the original settings passed point 22 via
rotary alignment and extrusion. The diagnostic run stopped at point 23.

## 2026-11-08.2 — original section planes and time for rotary fallback

The original shortcut could substitute a midpoint section, changing
contour vertices or their order even when the section covered the same
area. Shortcut slicing now samples the ordinary section planes, including
the neighboring skin planes. It reuses paths only when the ordered section
and skin inputs match exactly. The previous sampling rule remains available
for recovering a saved job that used it. More triangulated extrusions can
miss the cache when their sampled contours have different vertices.

The Stress 01 timeout was recorded with the shortcut disabled. Previously
rotary inverse kinematics could consume the full source-segment deadline
before the planner reached the permitted conventional fallback. With
fallback enabled, a rotary candidate search started at time t now expires
at t + max(0, D - t)/2, where D is the current segment deadline.
Pause time extends both deadlines. If the rotary search expires, the
planner tries the current pose as a conventional IK seed, then the usual
broad conventional search if needed. This decision occurs during candidate
generation, before the candidate emits any move. The outer deadline and
subdivision work limit still apply. Fallback keeps the target point and
normal and must pass the existing interpolation, collision, and material
support checks. Fallback subdivisions keep conventional motion so they
do not restart rotary search for the same move. While regenerating a saved
instruction prefix, the planner retains the original rotary time policy.

Affected files include `sn_slicer/conventional.py`, `sn_slicer/config.py`,
`sn_slicer/recovery.py`, `sn_slicer/planner.py`, `sn_slicer/audit.py`,
`sn_slicer/sidebar_controls.py`, and `sn_slicer/dialogs.py`. The change
addresses rotary candidate search deadlines. Arrival, conventional pose
search, and other parts of planning can still hit their configured limits.

Validation passed 15 focused tests, including exact path equality with the
shortcut enabled and a forced rotary timeout that accepted a checked
conventional move. A targeted Stress 01 rerun with Shortcut slicing enabled
and the saved machine and 30-second limit emitted the previously blocked
rotary instruction 177 at point 172. The probe stopped at point 173.

## 2026-11-08.1 — certified layer reuse

Previously the built-in path generator intersected each distinct sampled
plane and built fresh walls, skin, gap fill and infill for every layer.
Fast slicing is enabled for new settings and works independently within
each prepared chunk, in its local slicing frame.

For a closed, consistently wound positive-volume mesh with nondegenerate
triangles, certify a vertical extrusion between successive vertex heights
only when each triangle is horizontal or has two vertices with exactly the
same XY coordinates. Each nonhorizontal triangle then intersects a plane in
its open height interval along a segment on a fixed XY line. Within a slab,
the same triangles intersect the plane and the same mesh edges connect the
segments. Vertical edges provide fixed XY corners and moving intersections
on diagonals subdivide the same straight boundary. The complete contour set,
including holes and disconnected islands, is constant across that slab.
Use its midpoint for section geometry. Sample requested heights directly if
they fall within Trimesh's plane-intersection tolerance of any vertex height
or the mesh does not meet the certificate.

A path template is eligible only for the same infill parity, fill density,
skin mode, and byte-identical ordered section geometry. Where an interior
uses terrace skin, both neighboring sections must also be byte-identical.
Keep at most one template per parity, with at most 100,000 path points and
1 MB of encoded geometry per template. The transform maps (x, y, z) to
(x, y, target layer Z). It preserves line widths, recalculates target
thickness, and reruns the nearest-start ordering against the previous
actual endpoint. Mapping into the part, IK, travel, collision, extrusion,
and deposited-material checks run for each layer in print order.

Files include `sn_slicer/conventional.py`, `sn_slicer/config.py` and
`sn_slicer/recovery.py`. Logs record representative section planes and
template hits. Earlier saved runs without the setting resume with fast
slicing disabled, preserving their original preparation. A representative
plane can change redundant collinear subdivisions and path start points.
The guarantee concerns layer geometry, and printer command streams can
differ. This optimization handles Z translations in the local slice frame.
Tapered, twisted and nearly matching sections use ordinary preparation
unless the exact template key matches. External slicers use their own
path generation. Native meshing, field generation and verified motion may
still dominate total job time.

Validation on Windows with Python 3.15.2 passed 170 tests, with the optional
CAD test skipped. Focused fixtures verify a through-hole against ordinary
path preparation, distinct terrace skin, rejection of a 1e-8 taper, target
thickness and sidebar persistence. In a path preparation benchmark at
0.25 mm layer spacing, the 120-layer box took 0.641 s with fast slicing
off and 0.071 s with it on. The cylinder took 2.270 s and 0.168 s.
Both reused 114 layers and retained their path counts.

## 2026-11-07.4 — isolated mesher working files and optional CUDA simulation

Previously the TetGen subprocess started in the package's parent directory
with an injected copy of the parent's import path. The worker now runs its
installed Python file with the current interpreter and bytecode writes
disabled. Its working directory is the existing per-invocation temporary
folder. Any incidental native files stay with that invocation. TetGen inputs,
refinement settings, volume and field checks, exit classification and
cancellation budgets retain their existing behavior.

Previously SciPy computed the two material boundaries and one-cell
coverage on the CPU. For printed and reference occupancy masks P and R,
both backends calculate the shell S(X) = X AND NOT erosion(X).
The covered reference count is |S(R) AND dilation(P)| and reference surface
coverage is that count divided by |S(R)|. Erosion and dilation use one pass
with the six axial neighbors and center, with false outside the grid.
The CuPy implementation uses Boolean masks and returns both complete shells
to the CPU. Jaccard and the exact SciPy nearest-neighbor calculations use
their original algorithms. Bead rasterization and grid spacing also retain
their existing algorithms.

CUDA is attempted at 4,000,000 or more grid points unless disabled. The
admission check estimates eight bytes of working memory per voxel and
requires that estimate to fit within half of free device memory. Import,
driver, allocation and execution failures fall back to SciPy. The simulation
reports the backend and any fallback category. Small grids avoid initializing
CUDA. Driver initialization, compilation and host copies can dominate the
first comparison. Compute acceleration requires compatible NVIDIA hardware.

Affected core files are `sn_slicer/meshing.py`, `sn_slicer/simulation.py` and
`sn_slicer/algorithm.py`. Packaging and results display are in
`pyproject.toml` and `sn_slicer/simulation_dialog.py`.

Validation on Windows with Python 3.12 passed 167 tests, including native
mesher isolation, cancellation and volume conservation. One CAD test was
skipped because the optional importer was absent. An isolated wheel
installation generated a 1,287-instruction cube job with deposition support
checked. On the GeForce GT 1030, a 4,300,800-voxel comparison returned
bit-identical CPU and CUDA shells and identical coverage counts. The
SciPy pass took 0.162 s. CUDA took 15.65 s on the first pass and 0.140 s
on the next pass in the same process. These timings cover morphology.

## 2026-11-07.3 — indexed viewport playback and parallel error context

Files include `replay_view.py`, `ui_data.py`, `rendering.py`, `gui.py`,
`parallel_preview.py`, and `preparation.py`. Seeking previously reset the
viewport and played a suffix of raw events, which could omit older overlays
and could spend many UI ticks reprocessing solver diagnostics. The replay
reader now indexes instruction event positions and overlay positions once.
A binary search selects the last command at or before the target and the
last configured number of visible-history segments. For instruction points
`p[i-1]` and `p[i]`, a displayed segment has length greater than
`1e-7 mm` and uses the destination instruction's movement style.
Rendering reuses aligned segment blocks shared with the previous view in
either direction. The target pose and latest relevant overlays are looked
up directly. Ordinary playback applies upcoming events to the current
view and uses the index for large playback steps.

This index is for viewing. It does not restore deposition occupancy or
replace the verified checkpoints used when resuming slicing. Older files
only expose overlays they recorded. Command-only archives use their saved
instruction payloads for playback. The first open still reads and indexes the
saved history. The configured display limit bounds path rendering.

The archived 74,171-command Mushroom run took 28.9 seconds to read and
index in one local trial. Four subsequent jumps took 58.5–474.6 ms,
including a full 50,000-segment window. A nearby rewind within that window
took 58.5 ms. The partial parallel replay restored both workers inside
geometry preparation and cleared them at the failure. The regression tests
also verify block reuse during rewind, a bounded number of event payload
reads, and independent visibility.

Parallel preparation used to forward only the worker's exception code,
message and traceback. It now preserves structured details, including the
native exit code and diagnostic path, and identifies the failing chunk in
the stop message. The latest run's native TetGen access violation reproduced
with parallel preparation disabled. No meshing, collision or deposition
acceptance rule changed. See `artifacts/replay-crash-20261107T045123-3306fc10`.

## 2026-11-07.2 — report why material contact and support analysis stop

Files: `support.py`, `planner.py`, `field.py`, `gui.py`, `algorithm.py`.
The previous deposition error hid the path role, the contact test that
failed, and why bridging could not recover it. Exterior support proposals
looked like a diagnosis of the rejected path even when the failed contact
was inside the part.

For a bead top `p`, unit build direction `n` and height `h`, the contact
probe remains `u = p - h*n`. The existing bead predicate uses axial gap at
most `epsilon = min(0.03, 0.05 * layer_height)` and lateral gap at most
`h * tan(max_overhang) + epsilon`, with the existing orientation and substrate
conditions. Failure reports record the first bead top and underside, the
normal, both tolerances, part coordinates and path location. A vertical probe
also reports the minimum XY distance to an earlier horizontal bead footprint
in the eligible height band, when that cache contains such a bead. This
diagnostic describes a measured gap under the current deposition order.

The existing bridge rule allows eligible fill paths with two existing contacts,
sampled span within the configured limit, and chord at least span minus
`epsilon`. Only the two endpoints use the additional mid-height anchor
probe. The implementation now queries those two directly. Previously it
queried the entire path with that probe and discarded all interior results.
Rejected spans distinguish disabled/ineligible bridging, missing start/end
anchors, excess length and excessive curvature. Actual commanded-motion
failures and saved-command checks identify their own samples or instruction
range. Field errors state whether the failure was layer overlap or geometry
validity before the machine search. The GUI keeps the finished status while
older events finish rendering and displays the full stop reason in Details.

The exterior scan keeps its face selection and ray-based support geometry.
Its separate report includes bed-plane and model-surface anchor counts and
outside-footprint candidates. When a failed bead is available, it records
whether its underside lies inside the nominal solid and whether a column tip
is within one column radius in XY and one contact tolerance in Z. The latter
is a proximity test. Re-slicing and full motion/deposition checks remain
necessary to validate any scaffold. The report makes no global printability
claim. No field, deposition acceptance, bridge limit, collision, routing or
checkpoint rule is relaxed.

Validation includes replaying the exact 3,880-command prefix from
`runs/20261107T034250-f2086586` with the logged nine-axis profile. The planner
again stops at chunk 001, displayed layer 8, path 223. Two of 36 solid-fill
samples fail. The nearest earlier horizontal bead is 0.594 mm away versus the
0.420 mm allowance, and the terminal 0.383 mm lacks an end anchor. None of the
456 candidate exterior columns has a tip near that interior witness. The
isolated trial and the comparison to the original rotation-field notebook
are recorded in `artifacts/latest-run-20261107T034250-f2086586`. The production
fill layout still ends each clipped line at its selected region boundary.

The GUI launch regression restores a saved arm control and confirms that
cancelled edits leave the active profile intact. A 77-instruction headless
smoke job used all nine saved axes without a machine argument. The final
full suite passed **166 tests**, with seven existing Trimesh warnings.

## 2026-11-07.1 — reduce field assembly memory

The extended retries exposed memory pressure in field construction. The old
code stored all 16 centered-cell entries per tetrahedron in Python lists and
kept those lists alive during optimization, alongside separate graph triplets.
`field_operators.py` now assembles the same ordered COO entries with NumPy and
returns CSR operators; temporary triplets leave scope before optimization.
For each tetrahedron the operator remains exactly `N=I-11^T/4`; each graph edge
still contributes `(i,i,+1),(i,j,-1),(j,i,-1),(j,j,+1)`. No mesh, boundary,
objective, determinant, support, collision, iteration or acceptance threshold
changes. Source notebook cell/line attribution is retained in both modules.

Regressions compare CSR structure/data and operator products against the prior
loops, including empty graphs, duplicate edges and repeated cell indices.
This reduces assembly allocations; it does not solve invalid single-chart
attachments or native TetGen failures. Earlier extended runs retain their
frozen engine; new retries identify this revision separately.

## 2026-11-06.18 — avoid rejected wrist winding products

Files: `wrist.py`, `algorithm.py`. The nine-axis benchmark exposed expensive
bed/head winding enumeration. Previously the local solver formed the Cartesian
product of all legal bed and head Euler states, then rejected pairs with any
rotary displacement above `180 + 1e-6` degrees. For wide joint ranges, nearly
all pairs could be rejected only after allocation of the full nine-vector.

That same test is separable:
`all(abs([b,h]-[b0,h0]) <= L)` iff
`all(abs(b-b0) <= L) and all(abs(h-h0) <= L)`.
Each ordered Euler list is now filtered first. The original pair-level guard
remains. Broad search retains every state. No accepted candidate, candidate
order, score, FK, interpolation, collision, support or recovery decision is
changed by this reordering. This is not a claim that nine-axis bounded planning
always finishes or finds a globally optimal route.
Faster enumeration can change whether a wall-clock budget is reached; the
candidate stream before any such interruption is unchanged.

Regressions run the full endpoint solver with the early filter and with a
test-only identity filter that reproduces the previous late-rejection loop.
They compare every ordered joint vector, error and score, including two Euler
orders, rotary/conventional constraints and wide legal windings. A separate
product-set check includes boundaries and both broad/local modes.

Targeted wrist and current/legacy recovery groups: **22 passed**. A separate
wide-winding endpoint workload keeps the same **81 ordered candidates/scores**
while reducing formed products **35,721 → 81** and measured CPU time
**2.8125 s → 0.2500 s (11.25×)**. This is an endpoint microbenchmark, not a
whole-program speed claim. Reproducible tool/data:
`tools/benchmark_wrist_filter.py`, `artifacts/quality_98/wrist-filter-benchmark.json`.

Final full suite: **160 passed, 7 existing warnings in 210.88 seconds**
(`artifacts/sn-slicer-regression-release.txt`). The harness also freezes active
source before dispatch and rejects a loaded-package/snapshot mismatch. One
rename-transition run correctly recorded active revision .15 rather than .14;
all 53 recorded source hashes now have a byte-matching recovered snapshot under
`artifacts/quality_98/migration-source-15`. Its original record is unchanged.

## 2026-11-06.17 — eliminate biased surface-distance subsampling

Files: `simulation.py`, `simulation_dialog.py`, `algorithm.py` and the validation
report tool. The full-grid **SciPy Jaccard / IoU calculation and deposition
reconstruction are unchanged**. This corrects a secondary diagnostic.

Previously the Hausdorff check took every kth lexicographically ordered raster
surface point to stay below 100,000 points per surface. On opposite planar
faces, each XY column can contribute two boundary points. A stride of two can
then omit an entire face. In the retained fluted-hub measurement the sampled
distance was 1.14 mm, yet Trimesh's full reconstructed surface was only 0.03 mm
from that reported reference witness. Evidence:
`artifacts/quality_98/surface-witness-investigation.json`.
Checking the opposite direction also finds the old printed witness only
0.03000005 mm from the original surface, confirming that the stored pair was
biased in both directions (`surface-witness-direction-check.json`).

The replacement uses SciPy's exact Euclidean nearest-neighbor queries
(`cKDTree.query(k=1, eps=0, p=2, workers=1)`) on **all** raster boundary points:
`H(A,B) = max(max_a min_b ||a-b||, max_b min_a ||b-a||)`.
Queries run in blocks of 8,192 with cancellation between blocks. The two trees
are built in sequence and released between directions. A combined 2,000,000
surface-point budget is checked before coordinate arrays are collected. If the
optional distance exceeds that budget or memory allocation fails, the result
explicitly omits the distance and reports why; it preserves the completed mesh
and the already-computed full-grid IoU. It does not silently substitute a sample.

This is exact for the selected raster boundary point sets, not continuous CAD
surface distance. Older recorded sampled distances remain labeled in their raw
measurements. Regressions compare against SciPy's full-set directed Hausdorff,
reproduce the two-face stride counterexample, check cancellation, and prove the
point-budget check occurs before coordinate allocation.
[SciPy query semantics](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query.html).

Resimulating the same saved hub commands at the same 0.06 mm grid gives exactly
the same IoU, **97.9384324331%**, and a full-set raster Hausdorff of **1.103087
mm at a different pair**. That remaining distance is real in the reconstruction:
small interior pores create surfaces far from the original exterior. The actual
reconstructed section at Z=1.71 mm is retained in
`artifacts/quality_98/surface-section-diagnosis.png` and its JSON area counts.
This correction does not eliminate those pores or claim the hub meets 98%.
The surface/simulation group passed **14 tests**; GUI/menu/surface group passed
**15 tests** after the native menu lifetime fix.

## 2026-11-06.16 — active package and output naming

The active Python package is `sn_slicer`, the distribution/CLI is `sn-slicer`,
and `launch.py` invokes `python -m sn_slicer`. Imports, child mesher invocation,
test patches, source-hash tools, temporary prefixes and current documentation
use those names. Newly generated files use `.snjob`, `.snlog`, `.snreplay` and
the internal `.snpaths` preparation cache. Open dialogs accept the legacy
suffixes too. Existing numerical schemas, payloads, field mathematics, motion
decisions, support gates and checkpoint hashes are unchanged by this migration.

Original runs, benchmark source snapshots and the notebook are preserved.
The benchmark explicitly loads a requested pre-migration snapshot under the
current import namespace without modifying that snapshot; it retains the old
filename conventions when required by that engine's recovery dispatcher.
It fails explicitly when a requested engine is absent, rather than silently
running the current engine and mislabeling the measurement.

Validation: **150 passed, 7 existing Trimesh warnings in 255.51 seconds**
(`artifacts/sn-slicer-regression.txt`). This includes native meshing subprocesses,
independent simulation processes, GUI playback, both filename families and real
instruction-prefix recovery. `python -m sn_slicer --help`, the installed
`sn-slicer --help` and `pip check` pass. Importing outside the project resolves
the new editable package, and the previous editable import/launcher is removed.

## 2026-11-06.15 — native filename compatibility before package migration

Files: `native_formats.py`, `recovery.py`, `algorithm.py`.
The recovery dispatcher previously accepted only the older filename suffixes.
It now accepts `.snlog` / `.snreplay` as well as `.fflog` / `.ffreplay`,
case-insensitively. The job reader already detects its versioned JSON payload
independently of its suffix. This adds names for the same payloads; no geometry,
motion, checkpoint hashes, support verification or file schema changes.
Original files are opened in place and are not renamed or converted.

The regressions execute a real small slice, save it, reopen both suffix
families, and resume from a selected verified boundary. They also compare the
untouched source bytes after reading/resumption. Existing legacy settings and
prefix-verification rules remain in force.

## 2026-11-06.14 — remove repeated whole-material index rebuilding

Files: `collision.py`, `planner.py`, `algorithm.py`. Long complete-model tests
exposed an expensive growing-material path: rebuilding one KD-tree over all
deposited spheres every 128 additions. Across N additions that repeats work on
approximately N²/256 points, before the tree construction cost itself.

The replacement is a binomial forest of disjoint power-of-two cKDTree blocks.
Equal-sized blocks merge like binary carries; a point is rebuilt only O(log N)
times. A query takes the union of the same SciPy radius query over every block
and the unchanged pending tail. Every original center/radius remains; none is
downsampled, quantized or removed. Old merged blocks are released. The result is
the same sphere-neighborhood multiset, independent of block layout. Completed
jobs record the indexed-sphere count, block count and cumulative build points.

For proven stock rigid XYZ/bed and spherical-wrist chains, unchanged rotary
coordinates imply `TCP_part(u)=a+u*(b-a)` with constant up-vector. Contiguous
equal-cross-section support boxes on that affine move have the same union as
one whole-move box. Only that support representation is coalesced; the original
dense collision spheres and all motion/support sampling remain. Arbitrary
expression chains and changing rotations retain their dense representation.
The same proof is used while restoring a verified prefix. Tests compare full
KD neighborhoods and support-contact answers, including tails, bulk insertions
and translated/rotated affine moves.

The controlled index workload uses 65,536 sphere insertions and 4,096 queries
with identical result counts: CPU time **22.796875 s → 1.593750 s (14.30×)**,
and cumulative build points **16,809,984 → 360,448**. This is an index
microbenchmark, not an application-wide speed claim. Exact-neighborhood,
rotated support-union and existing restore/rotary groups: **19 passed**
(`artifacts/quality_98-index-tests-v2.txt`). Results and reproducible workload:
`artifacts/quality_98/material-index-benchmark.json`,
`tools/benchmark_material_index.py`.

## 2026-11-06.13 — rotation-invariant plane-step inference

The simulator now recognizes consecutive parallel deposition planes for any
constant executed up-vector n, using `d=mean(dot(TCP_part,n))`, rather than
recognizing only horizontal part-Z planes. Their smaller observed d-step can
identify a final partial layer after rotating a chunk. A new normal family uses
nominal height; only the first world-Z family can assume the original bed at
zero. Curved trajectories retain nominal height. The existing ambiguity for
unrelated parallel regions remains explicitly documented. The regression runs
the same raw joints/extrusion at bed roll 0 and 90 degrees, with deliberately
wrong target annotations, and checks actual bead dimensions in both cases.

Full suite with the adaptive pass enabled (.12): **138 passed, 7 existing
warnings in 421.18 seconds** (`artifacts/quality_98-regression-enabled.txt`).

## 2026-11-06.12 — enable the validated adaptive pass

The controlled thin-rib reconstruction improves from **78.202995% to
98.294509%**, both with the same version-3 bead model. Five new gap tests cover
exact concave-target clearance, saved-instruction reconstruction, intentional
empty infill, lossless preparation-cache widths and invalid width rejection.
Full suite at .10: **135 passed, 7 existing warnings in 289.01 seconds**
(`artifacts/quality_98-regression-gap.txt`). This establishes the local fix,
not success for every stress example.

Adaptive gap fill is now on for new settings and can be disabled in Deposition.
Legacy resume resources that predate this option retain it off, preserving their
original path specification. Longer example runs explicitly record the option
and use replay/checkpoint capture so future time/resource interruptions can
continue through the existing verified-boundary recovery mechanism.

## 2026-11-06.11 — guard tiny-tolerance and gap work limits

Gap raster dimensions are checked as finite floats before conversion to integer
indices, preventing integer overflow at extremely small contour tolerances.
Limits additionally cover ten million processed pixels and 100,000 proposed
points per section, with cancellation between patches. Tiny segments use the
shared path-position epsilon. Merged equal-width collinear segments must pass
the exact whole-segment clearance test again. Gap work-limit failures are
explicit geometry-preparation failures; machine printability is undetermined.
Circle interpolation no longer has a 1e-5 mm error floor that could exceed a
user's tighter contour setting. It never widens the remaining contour budget.
Observed horizontal planes are grouped within
`max(1e-7,min(position_tolerance,0.02*layer_height))` mm so tiny endpoint noise
does not become a fictitious ultra-thin layer and an excessively wide bead.

The adaptive-width and simulation group passed **12 tests** after the initial
under-width and cross-section inference defects were fixed
(`artifacts/quality_98-gap-tests-v4.txt`). Baseline and adaptive outputs in those
tests use the same version-3 material model, not different comparison metrics.

## 2026-11-06.10 — explicit simulator cross-section assumption

File: `simulation.py`. Adaptive rib testing exposed a separate reconstruction
defect: version 2 interpreted every smaller `E*filament_area/executed_length`
as reduced bead height at nominal width. A reduced-width bead at the same
nozzle height was therefore reconstructed as an incorrectly shallow bead.

Version 3 instead uses nominal nozzle standoff for curved trajectories and
observed smaller consecutive horizontal TCP-plane steps where available, then
`width=flow_cross_section/height`. It uses actual FK positions/up vectors only,
not target positions, target normals, contour labels, original surfaces or
new gap-width arrays. The old assumption remains available through
`simulate_program(..., bead_model='legacy')`. Metric definitions and source
geometry are unchanged. Reports record both material model version and the
explicit height-inference assumption. Historical version-2 scores are retained;
version-3 resimulations must be separate measurements.

This remains a geometric bead model. Joints/time/E alone do not determine full
thermal flow or bead shape uniquely. Nominal standoff on a curved substrate and
plane transitions between unrelated regions are assumptions, not measured
physical clearances. Both versions use the same commanded volume/flow area.
Testing must compare baseline and adaptive geometry under the same material
model, and must not treat a changed reconstruction assumption as a slicing gain.

## 2026-11-06.9 — adaptive-width omitted-material pass

Files: `gap_fill.py`, `conventional.py`, `preparation.py`, `planner.py`,
`config.py`, `dialogs.py`, `pyproject.toml`, `algorithm.py`.
Hybrid reconstructions expose real missing thin ribs/tips from fixed-width
offsets, independently of rotary reachability. The new optional adaptive gap
pass targets only the intended solid wall band and full-density fill/skins in
built-in identity domains. It subtracts the planned nominal bead footprints;
intentional sparse-infill voids and deformed/external domains are excluded.

Scikit-image's deterministic medial axis (`rng=0`) on a grid no coarser than
`min(line_width/16,chord_tolerance/2)` proposes centerlines. Each connected patch
is bounded to one million pixels and 50,000 skeleton sites. GEOS then checks
each complete simplified line segment against the exact residual polygon:
`residual.covers(segment)` and
`width <= 2*distance(segment, residual.boundary)`. This includes end-cap
clearance. The approximate skeleton proposes paths; it does not authorize
geometry outside the true section. Minimum width is configurable (default half
the nominal width), maximum is the nominal width. Unresolvable smaller gaps
remain omissions; no universal 98% claim follows from this pass.

Straight centerlines retain width-change anchors at nominal width/4 spacing
before clearance evaluation. Only collinear, equal-width successive segments
are subsequently coalesced. Otherwise the minimum clearance at a strip's end
would incorrectly shrink its entire length, a defect found by reconstruction.

Per-segment width arrays are saved losslessly in preparation archives and
included in resume path hashes. Planner extrusion integrates source width:
`E = layer_thickness/A_filament * integral(width ds)`, then applies the existing
inverse-map volume correction and executed-length correction. Variable widths
cannot conflict with explicit extrusion or analytic-circle metadata. Such paths
are excluded from constant-width coalescing/circle fitting. They retain ordinary
contour classification, joint interpolation, material support and collision
checks. The independent simulator still reads only joints/time/E.

This is a geometric bead-width model, not a new thermal/flow model. Testing and
independent reconstruction are in `artifacts/quality_98-gap-tests.txt`; the option
remains off until those checks establish its intended behavior.

## 2026-11-06.8 — preserve exact native failure classification

Files: `field.py`, `algorithm.py`. A stress-15 retry exposed that
`PlanningError` inherits `RuntimeError`: the surrounding TetGen retry handler
therefore relabeled an already precise meshing timeout as a generic meshing
error. Both initial and retry handlers now rethrow `PlanningError` unchanged.
Native process exit, resource deadlines and cancellation retain their code and
details. Two regressions inject a process failure and timeout through the field
constructor and assert the exact preserved classification.

Full regression at revision .7: **126 passed, 7 warnings in 370.20 seconds**
(`artifacts/quality_98-regression-final.txt`). The warnings are the previously
documented numerical zero-volume Boolean skins. The .8 exception-classification
regressions are recorded in `artifacts/quality_98-failure-classification-tests.txt`.

## 2026-11-06.7 — bound native refinement before allocation

Files: `meshing_worker.py`, `meshing.py`, `config.py`, `dialogs.py`,
`algorithm.py`. A post-meshing cell-count limit does not bound TetGen's memory
while it refines. On this 8 GB system, heavy native work caused transient
low-disk events as well as time/resource interruptions. The explicit
`field_max_steiner_points` setting defaults to 10,000 and passes TetGen's
documented `steinerleft` argument, reducing the installed TetGen 0.8.4 default
of 100,000. It bounds newly inserted refinement vertices;
it is not an absolute bound on input triangles or total mesher memory. Increasing
the field-cell limit does not silently increase this separate refinement budget.
TetGen's requested quality ratio is still 1.5, but stopping refinement may leave
lower-quality cells. Every finite/index, enclosed-volume, invertibility,
substrate and downstream motion/support check still applies. Failure remains
geometry/resource failure, not a claim of machine impossibility. Source surfaces
are not decimated to fit this budget.

The circle instruction mathematics also now reports source **arc** length in
the same variable used by its extrusion equation; commanded geometry and E are
unchanged by that logging correction.

## 2026-11-06.6 — native mesher crash isolation

Files: `meshing.py`, `meshing_worker.py`, `field.py`, `config.py`, `dialogs.py`,
`algorithm.py`. The new stress-15 traceback identified an access violation
inside TetGen's native `tetrahedralize`; two saddle runs also exited with Windows
heap-corruption status. A Python exception handler cannot contain these faults.

The same attributed TetGen call and numerical options now run in a subprocess.
Only finite numeric mesh arrays cross a non-pickle NPZ boundary. The parent
checks cancellation and the configurable meshing time limit (120 s default),
kills/reaps a cancelled or timed-out worker, and removes temporary inputs/results.
A native exit retains its diagnostic text and reports `FIELD_MESHER_PROCESS`
while the application stays alive. Normal TetGen errors retain the prior
bounded-conditioning retry; the source geometry, cell-volume tests and field
acceptance checks are unchanged. Cell count is checked before returning the
array; parent code additionally checks shape, index range and finite nodes.
This is containment, not a claim to fix TetGen's underlying native defect.

Exact nearest-face queries for field centers also run in 16-point batches;
they use the same Trimesh query and independently computed point result, avoiding
a temporary array proportional to every tetrahedron at once.

New tests cover volume conservation, child exit, cancellation, timeout and
temporary-resource cleanup. Regression/test results are retained with the
quality benchmark. The benchmark additionally limits native BLAS/OpenMP worker
threads and records its enlarged per-segment deadline; these are explicit run
settings, not relaxed geometric tolerances or bypassed checks.

## 2026-11-06.2 through 2026-11-06.5 — quality and resource improvements

### Bounded exact contact queries (.2)

Files: `proximity.py`, `chunks.py`. A baseline tree run attempted a 1.67 GiB
point/triangle temporary allocation in Trimesh. These callers need only the
predicate `distance(point,surface) < t` (or `<= t` for retention). The new query
uses the triangle R-tree with the point's `[p-t,p+t]` box, then streams at most
2,048 candidate triangles per block through Trimesh's own triangle closest-point
calculation. Any triangle within Euclidean distance t must intersect this box,
so pruning preserves the predicate exactly. Original tolerances and strict vs
inclusive comparisons remain. It does not approximate global nearest queries.
Random box/sphere comparisons, boundary/empty/nonfinite tests, 40,000 distant
points and the actual Benchy partition: **5 passed** in
`artifacts/quality_98-proximity-tests.txt`.

### Rigid FK and redundant straight samples (.2)

Files: `kinematics.py`, `planner.py`. After the existing stock-chain proof,
forward kinematics evaluates `R_bed=Rx(A)Ry(B)Rz(C)` and the carriage translations
directly, resolving additional static descendants normally. General chains keep
the transform evaluator; the immutable bounded pose cache remains.

Conventional collinear samples may be removed only with identity inverse map,
exact local-Z normals, unit volume scales, built-in extrusion, no explicit
intent regions, and proven stock rigid kinematics. Every omitted point must be
within 1e-9 mm of the retained monotone segment. Corners and wall classification
remain; fields, variable flow and rotary contours are excluded. Actual joint
interpolation, sweeps and material support remain checked. **39 existing tests
passed** (`artifacts/quality_98-optimization-tests.txt`).

### Spherical arm-wrist endpoint alternatives (.3)

Files: `wrist.py`, `kinematics.py`, `planner.py`, `simulation.py`. A fast path
requires stock XYZ carriages/three-axis bed, three distinct positive orthogonal
arm rotations with zero pivots/origins, and a nozzle carried by that arm. All six
Euler permutations are supported. Nonzero custom pivots and unknown operations
keep numerical IK.

Exact candidates satisfy `R_tool=R_bed[cross(t,n),t,n]` for tangent following
and `XYZ=R_bed*p-R_tool*TCP`. Candidate families fix the current/home bed or
tool orientation while solving the other, enumerate legal Euler branches and
windings, and preserve an available angle in gimbal families. Actual FK verifies
endpoint errors; the existing quality tuple ranks them. They are **not a proof
of globally optimal redundant-robot motion**. If analytic options fail, routing
explicitly retries broad numerical IK before ordinary fallback decisions.

For a quality-equivalent pure-yaw move, head/bed can share displacement in
proportion to configured speed. Simultaneous duration is the maximum joint
duration; staged route times still sum. A 60-degree yaw at 120 and 15 deg/s takes
60/135 s without acceleration/setup limits. Other limits, clearance and timing
still use the ordinary checks. Batched simulation FK uses the same proven rigid
chain; general chains keep general FK. **10 tests passed**, including forced
generic frame comparisons with TCP/static descendants, all gimbal permutations,
timing and numerical fallback (`artifacts/quality_98-wrist-focused.txt`).

### Mid-layer sampling, comparison provenance and preflight (.4)

Files: `conventional.py`, `preparation.py`, `planner.py`, `simulation.py`,
`config.py`, `dialogs.py`. Previously a full bead used its top cross-section,
biasing sloped surfaces. Built-in identity domains now sample
`z_sample=z_bottom+actual_thickness/2`, while commanded TCP remains at bead top.
The last partial layer uses its actual thickness; neighboring skin sections
follow the same sampling convention. Deformed domains retain top sections to
avoid an unproved change to inverse-map containment. External engines retain
their own conventions.

The metric remains **1 minus SciPy Jaccard dissimilarity** on the same deposited
and reference voxel sets. The simulator additionally exposes origin, grid
shape, and printed/reference/intersection/union counts. Full infill is used for
solid comparisons; incomplete programs never pass. Different grid spacings are
separate measurements, not a changed metric or threshold.

Optional **Geometry preflight** (default off) prepares/caches remaining geometry
before any machine routing, exposing later invalid charts before base printing.
It installs no unprinted material and does not change independent-chunk
eligibility. Geometry still feeds ordered IK, travel, collision and support.
Tests verify reduced taper integration bias with unchanged layer tops and
identical complete instructions with preflight on/off. These pass in the
six-test group below. The earlier combined core group passed **58 tests**
(`artifacts/quality_98-final-core-tests.txt`).

### Circle-aware rotary contours (.5)

Files: `circle_path.py`, `conventional.py`, `planner.py`, `collision.py`.
Previously hundreds of circular mesh edges each became a straight interpolation
target. With smoothing on, a closed, planar, coherently curved identity-domain
wall can now use a SciPy least-squares circle within
`min(0.6*chord_tolerance,0.1*line_width)`. Explicit faceted intent/regions,
variable external extrusion, fields, mixed strategies, unknown chains and
nonmonotone winding are excluded.

Fit error bounds the interiors of all original polygon edges, not only their
vertices: the exact segment minimum radius captures a coarse polygon's inward
sag. Five anchors define four signed quarter arcs. Actual joint interpolation
is compared with the analytic circle at quarter points and the dense material
trace; its remaining error budget is `chord_tolerance-fit_error`. Nonconforming
moves subdivide on that circle; tangents use its true signed derivative.

Source extrusion uses intended arc length and subdivides in half with the arc:
`E_command=E_source*executed_length/intended_arc_length`. Chord-based source
halves would underfill a split quarter arc by about 7.6%; a regression guards
the actual deposited volume. Swept collision contact follows the analytic arc
with the same small local TCP exemption. Dense substrate and executed-material
checks remain. Finite sweep/support resolution is not a continuous-time proof.

Fit rejection, centered/off-center executed FK, subdivision volume, repeated
rotary loops/unwinding, midpoint and preflight: **6 passed in 19.24 seconds**
(`artifacts/quality_98-circle-tests-v2.txt`). The old loop test's arbitrary
minimum polygon instruction count was replaced by its behavioral requirement:
complete consecutive rotary layers with safe unwinding.

### Benchmark protocol and unresolved limitations

`tools/benchmark_examples.py` attempts all 25 example STLs in isolated bounded
processes, saves complete native jobs or explicitly incomplete prefixes, reloads
them, then reconstructs using only saved joints, time and E. Original runs and
frozen source snapshots remain under `artifacts/quality_98`. Results retain
hashes, settings, budgets, failure context, commands and generated surfaces.
Warning-level compact diagnostics intentionally omit full-state snapshots.
Transient Windows locks on the disposable progress file no longer abort tests.

Most 90-second baseline attempts ended during base printing. Their overlaps
describe incomplete prefixes, not final fidelity. One optimized cube completed
at 99.6039% on a 0.16 mm grid. Finer/later results are separate workbook/report
entries. This result cannot be generalized to the stress suite.

The stress suite exposes TetGen errors, the configured 50,000-cell bound and
invalid/unsupported flattened charts. Whole-object fields are tested separately.
No such failure proves the configured machine cannot print the part. No safety
check was disabled, unsupported conventional print substituted, reference
geometry copied into a reconstruction, or 98% result fabricated. **98% for all
15 stress models has not been established.** Multiple substrate charts/different
partitions remain necessary for some models.

`main.ipynb` is unchanged. Existing extraction/adaptation source citations remain.
New rigid-chain, circle and bounded-query code is not represented as notebook
extraction. Final regression results and per-model measurements are recorded
with the benchmark artifacts.

## 2026-11-06.1 — Benchy preparation and failure diagnosis

### Source evidence and what the arm settings mean

Investigated `runs/20261106T055903-b70d8436/session.fflog`, with its original
machine/settings and the matching upside-down Benchy STL. The STL is now copied
unchanged into `examples/benchy upsidedown tilted.stl`.

The source run constructed **zero instructions**. Events 16–23 rejected eight
deformations; event 24 raised `FIELD_FOLD` after 129.125 seconds. The final minimum
tetrahedral volume ratio was -2.5695. This was a geometry preparation failure,
before any deposition IK, route, or material-support evaluation. The generated
vertical support proposal did not prove that supports were unavoidable with the
configured arm axes.

The saved hierarchy was already correct:

`world → carriage_x → carriage_y → carriage_z → arm → nozzle`.

XYZ translations belong to the respective carriage frames. The carriages have
no physical geometry in this profile. The arm has independent local X, Z and Y
rotations, in that order, each spanning -180 to +180 degrees. The nozzle inherits
all three. A 90-degree arm X rotation moved both frames together. An independent
IK probe found seven feasible downward-facing endpoint poses, including a best
endpoint position error of approximately 2.49e-10 mm and zero reported normal
error. That probe establishes endpoint reachability, not collision clearance or
a complete printing order.

All three saved arm pivots and the TCP are at local (0,0,0). The arm collision
box's geometry offset (0,0,26) positions the box; it does not move a joint pivot.
The notebook's export convention instead hardcodes a polar C/X/Z/B mechanism
with a 42 mm nozzle-offset compensation (cell 17 lines 4–7; cell 18 lines 34–52).
It does not read this application's arbitrary-component machine profile, nor
perform its component/material collision and deposited-substrate checks. Its
export also skips NaN and negative-Z points (cell 18 lines 24–28). These are
substantive differences; an exported file alone cannot certify this machine.

### 1. Preserve the complement of a chunk partition

File: `sn_slicer/chunks.py`.

Previously, after an extruded-footprint cut produced a base-connected core and
an upper island, the code retained the root and recomputed
`remainder = original - root`. This second nearly coplanar boolean changed the
Benchy volume by **0.123278756 mm³**, exceeding the partition predicate. The
slicer abandoned the split and sent the whole model to one field solve.

Now it retains both sides of the original cut. If `original = C ∪ R`, and the
core consists of root `C0` and disconnected islands `Ci`, it uses:

`new_core = C0; new_remainder = R ∪ (union of Ci, i != 0)`.

All volume, attachment and dependency checks remain. On this model the initial
partition's volume error is approximately **2.58e-7 mm³**. The decomposition now
retains three chunks rather than rejecting the split. Small meaningful branches
remain explicit or are retained in the core; numerical zero-volume boolean
artifacts remain separately reported.

### 2. Restore the source's graph choices

File: `sn_slicer/notebook_field.py`.

The previous support distances came from face-neighbor tetrahedra, and the
initial gradient smoothing expanded edge-neighbor rings. The source uses point
neighbors for support paths (main.ipynb cell 2 lines 52–71), edge neighbors for
the gradient plane fit (cell 3 lines 45–94), and two point-neighbor rings for
smoothing (cell 3 lines 96–111).

The bed-rooted radial method now uses those distinct graphs. Boolean
vertex/cell incidence `H` gives point adjacency from `H.T @ H`, without its
diagonal. Edges receive Euclidean center distances. SciPy's multi-source sparse
Dijkstra returns distances, source cells and predecessors. Processing cells in
distance order computes the highest Z on each supporting path, without storing
every complete path as a Python list. The existing quartic rotation objective
and bounded rotation settings remain. The previously documented correction that
executes all requested smoothing iterations remains.

### 3. Retain and check separate deformation candidates

Files: `sn_slicer/field.py`, `sn_slicer/deformation.py`.

Previously the full-strength quartic refinement overwrote the linear solution,
even if refinement made it invalid. Eight strength reductions tested only the
resulting candidate at each strength. The first nonfolding candidate was accepted
before the later support-order test; an unsupported candidate ended the search.

Now each strength `s = 1, 1/2, ..., 1/128` considers:

1. Full-strength quartic centered-cell refinement, where applicable.
2. The separately retained linear centered-cell solution.
3. A volume-weighted deformation-gradient alternative if those fail.
4. Bounded local untangling of that alternative when only a small cell cluster
   is collapsed/inverted.

The attributed centered-cell objectives from main.ipynb cell 7 remain:

`N = I - 11.T/4`, linear energy `sum ||N Qc - Rc N Pc||_F²`, or the source's
quartic energy `sum (||N Qc - Rc N Pc||_F²)²`.

The additional gradient energy is new code, explicitly identified as such:

`E_old = [p1-p0, p2-p0, p3-p0]`,
`F = E_new * inverse(E_old)`,
`min sum_c abs(det(E_old_c))/6 * ||F_c - R_c(s)||_F²`.

Its sparse shape-function operator is column-equilibrated and solved by SciPy
LSQR, with fixed contact displacements eliminated exactly. This penalizes strain
in thin cells directly, unlike the centered-coordinate compatibility energy.
It is an alternative objective, not a claim of numerical equivalence to the
source's quartic objective. Solver status, iteration counts and residual norms
are recorded; nonconverged LSQR solutions are rejected. The quartic refinement
retains its existing 40-evaluation budget and reports that solver's termination
status separately; the original notebook allows up to 1,000 evaluations.

Local repair uses SciPy SLSQP to minimize normalized squared vertex correction
subject to `det(E_new)/det(E_old) >= 0.051` for **every incident cell**, including
previously valid neighbors. Contact vertices remain fixed. It runs only for at
most 32 bad cells, 96 variable vertices and 3,000 affected cells, with at most 150
iterations. Coordinate corrections are bounded by
`max(chord_tolerance, min(0.5 mm, layer_height))`. Failure leaves the candidate
rejected. This does not change source-model vertices; it adjusts the temporary
slicing domain, whose inverse mapping must still preserve the source geometry.

Every candidate must pass all of the existing acceptance requirements:
finite coordinates, volume ratio above 0.05 in every tetrahedron, substrate
placement, and supported ordering of the actual deformed sections. Support is
checked before accepting each candidate. Actual instruction interpolation,
collision sweeps and deposited-material support remain mandatory downstream.
Strength reduction cannot bypass those checks.

### 4. Correct attachment selection and detect an impossible chart early

File: `sn_slicer/field.py`.

Previously `chord_tolerance` (0.04 mm here) also selected fixed contact vertices.
That accidentally treated nearby interior vertices as exact attachment points.
Matching now uses a separate **0.000002 mm** numerical tolerance, independent of
the user's contour-quality setting. No resolved contact vertices produce
`FIELD_SUBSTRATE_UNRESOLVED`; the code no longer silently substitutes a
different lowest-point substrate.

There is also a provable contradiction in some single-chart attachments. If
every vertex of a nonzero-volume tetrahedron is fixed to the flattened substrate
`z=0`, its determinant must become zero. No free variable, optimizer iteration,
or extra physical axis can make that chart invertible.

This Benchy's large curved-contact branch previously fixed 170 vertices and
collapsed 101 such cells. Exact contact matching retains 167 vertices, but 69
fixed cells still force collapse. The new preflight identifies this before
optimizing and raises `FIELD_SUBSTRATE_CHART`, retaining the exact original
vertices, cells, contact constraints and locked-cell indices in `session.fflog`.
This is a limitation of the selected chart, not an invalid arm configuration.

### 5. Separate geometry failure from machine infeasibility

Files: `sn_slicer/field.py`, `sn_slicer/planner.py`.

Preparation failures now identify `phase=geometry_preparation`, whether
kinematics was evaluated, and `machine_printability=undetermined`. Failure
records distinguish invalid cells, below-substrate placement and unsupported
candidate ordering. Optional vertical support proposals explicitly state their
original-orientation scope; they do not prove that all rotary alternatives need
supports. No failure exports a complete printer job.

### 6. Diagnostic and interface changes

Files: `sn_slicer/algorithm.py`, `sn_slicer/audit.py`, `sn_slicer/gui.py`,
`sn_slicer/axes_dialog.py`, `tools/diagnose_benchy_arm.py`, `AGENTS.md`.

Runs and completed programs identify this revision. Both compact text journals
and full-state logs point to this change history. Help has **Core algorithm
change log**. The motion editor labels the pivot as local millimetres and its
tooltip distinguishes pivot location from geometry offset. No saved joint,
geometry or carriage setting was silently changed. Project instructions require
future core changes to update this document and the revision identifiers.

The reproduction tool reads the original run without changing it, verifies the
copied model hash, and writes bounded investigations under
`artifacts/benchy-arm-investigation`. Use `--phase geometry`, `--whole-field`, or
`--phase plan --chunk chunk-...`; isolated chunk tests remain nonexportable.

### Validation and remaining work

Full regression suite: **103 passed, 7 warnings in 173.15 seconds**. The warnings
are trimesh mass-property calculations on numerical zero-volume boolean artifacts,
which are explicitly reported and discarded; the actual volume partition is
checked independently. Targeted pre-existing geometry, support and independent-
chunk tests: **37 passed**. New regressions cover the actual Benchy volume partition, the saved
arm topology/downward endpoint, point-neighbor routing, rigid/very-thin-cell
gradient deformation, constrained untangling, impossible curved charts and
retaining a valid linear solution after a bad quartic refinement.

**The complete upside-down Benchy is not yet validated as a support-free printer
program.** The fixed split exposes a curved attachment that cannot be represented
by the current single flattened chart. The whole-object alternative also
requires separate support-order validation. Reaching an underside endpoint does
not by itself solve this geometry/scheduling problem. Multiple substrate charts
or a different decomposition/curved-layer method remain necessary for this case;
collision and material checks have not been disabled to conceal that limitation.

Final full-suite and reproduction results are recorded in `VALIDATION.md` and
`BENCHY_ARM_DIAGNOSIS.md`.
