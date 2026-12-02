# 2026-11-28.135 — first-layer in-plane instruction interpolation

Scope: shortcut slicing only. The v134 recorded run `20261128T032110-565981f5`
contained 88 conventionally planned solid rows at layer 0 and 56 at layer 10.
Layer 1–9 already used certified whole-layer instruction translation. Geometric
row clipping and straight-row compaction in v134 did not avoid ordinary motion
planning or supply interpolated instruction provenance on the seed layers.

## New route

`inplane_shortcut.try_row`, invoked within the ordinary per-path frozen-material
boundary, checks a builtin, fast-slicing, version-9 straight solid/infill interval.
The unchanged section generator supplies the intersection points of every valid
material interval; the shortcut never joins intervals separated by a void. It
requires exact identity mapping, constant upright normal and width/height, rigid
chunk transform, monotonic collinearity and a certified rigid XYZ carriage
translation chain. The current joint pose fixes the orientation. It is not safe
to interpolate arbitrary rotary perimeter joint coordinates, so the clipped row
endpoints instead have exact carriage coordinates computed by
`q_xyz(P) = q_xyz(anchor) + R_bed (P − P_anchor)`. Remaining joints are unchanged.
Ordinary physical motion mode remains conventional, with independent interpolated
provenance recorded in the instruction event's context. No ordinary path planner
or numerical IK is used for an accepted row.

Limits, executed trace, extrusion, support, and travel are checked before any
material or instruction publication. Continuous collision sufficiency certificates
use fixed-orientation swept bounding boxes, fixed component separating axes and
an analytic continuous cone bound with the unchanged existing contact policy. A
monotone earlier-material center projection bounds that cone contact test. The
ordinary checked sweep is used if the sufficiency certificate does not apply.
Support uses finite bed containment or a conservative earlier-horizontal-bead
footprint, otherwise existing sampled support and bridge checks. No exemption
is added for strict contact mode, assumed solids or independent speculative motion
workers. Unsupported geometry, arbitrary non-affine machines, incomplete proofs,
curved paths, mapped height/flow, explicit intent regions and roof fronts retain
the previous ordinary path route. Both first and later layers are eligible.

The actual saved model contains a hole in the rectangular base as well as the
rounded upper section. The first-layer and upper-section replays restore 106 and
6,893 earlier instructions, respectively; the latter has 138,366 collision
spheres and 7,950 beads before the new row plan. All 144 rows shortcut-slice;
previous material and instruction prefixes remain unchanged. A separate fresh
root-mesh run starts from initial machine state, extracts the actual first 11
layers, verifies each new extruded row inside its source section, and checks
that the GUI motion-color classifier labels all 936 fill rows interpolated.
The 9 repeated layers retain 5,168 copied commands. Source geometry, nozzle,
rotary behavior, ordinary fallback, main.ipynb and AGENTS.md remain unchanged.

## Tests and limitations

`tests/test_inplane_instruction_shortcuts_v135.py` contains the saved-state
replays, native optional replay, synthetic rectangle layer-cycle integration,
fresh recorded root integration, rejection of unsupported/obstructed strokes
without commit and rejection of nonmonotone/curved/nonplanar inputs. All fixtures
are directly under `tests/fixtures`, not `tests/Examples`. The native R-tree,
Manifold, TetGen and GUI libraries are unavailable in this environment. The
prepared root replay uses an independent exact AABB index in an isolated test
subprocess; a missing native mesh constructor explicitly raises if invoked.
No full native model or physical print is claimed. The GUI's actual classification
function is tested without Qt/PyVista rendering. Full continuous-time collision
and support for arbitrary nonlinear trajectories are not claimed by this patch.

Measured comparisons, test logs and the extraction/benchmark drivers are in
`artifacts/v135/`. A v8 setting reproduces v134 and v9 enables the new route.
Fresh GUI slicing automatically selects the new version; previously saved jobs
retain their recorded version for resume compatibility.

Final verification: full suite 1,311 passed, 45 failed, 22 skipped, 44
collection errors in 484.94 seconds. The exact failure and collection-error
identities match v134 after its ordering fix. Two additional tests (fresh root
and negative no-commit cases) were added after full-suite collection; both passed
in the final focused run (6 passed, 1 native skip). Combined: 1,313 passes,
45 existing failures, 22 skips, 44 existing collection errors. All six new
executable tests pass. No production edits after the full-suite launch.

Fresh eleven-layer paired benchmark: 3 runs each, medians 8.642590 s (v8)
and 7.457935 s (v9), 13.707% lower planning time. The 7,135 physical commands,
including all wall motion labels, total 1,963.9296878161774 mm filament in both
versions; differences in joints, coordinates, normals, timing and extrusion
are at floating-point roundoff. The independent GUI-classifier visualization
uses the actual emitted instruction journals, not a live native GUI screenshot.
