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
