# 15 numbered stress models

Open **01.stl through 15.stl** in Sn Slicer. Filenames contain numbers only.
All dimensions are millimetres. Each model is centered in XY and rests at Z=0.
`preview.png` is a contact sheet of the actual meshes. `manifest.json` records
hashes, dimensions, topology, triangle counts and construction checks.

These are adversarial models, not a promise that every configured printer can
print them without supports. They target both successful planning and precise,
recoverable rejection of an invalid chart, collision, unsupported path or limit.

| File | Geometry | Main things to examine |
| --- | --- | --- |
| [01.stl](01.stl) | Twelve mixed outriggers on a column | Independent side chunks and intermediate frame changes; six curved hooks alternate with six rectangular braces. Construction verifies twelve disjoint outboard components after removing the common core. |
| [02.stl](02.stl) | Three-generation ternary tree | 27 cubic terminals, curved tapered limbs, square collars; dependency order between generations and sibling preparation. |
| [03.stl](03.stl) | Four-way fork and rejoin | Curved buttresses reconnect into a shared upper crown. Reject independence assumptions that ignore the merge or its prerequisites. |
| [04.stl](04.stl) | Four descending compound hooks | Underhangs, varying approach directions, curved paths changing into square beams and terminal blocks. |
| [05.stl](05.stl) | Arch and C-channel clearance ladder | 3.5/6/10/16 mm entrances; arm clearance, return lips, alternate approaches and accurate failure locations. |
| [06.stl](06.stl) | Smooth/hard-corner discriminator | Twisted circle/superellipse, shallow ripples, genuinely polygonal gear teeth, square crown, bore and keyway. Smoothing must preserve intended sharp features. |
| [07.stl](07.stl) | Double helical tower | Two three-turn helices, square mast, quarter-turn cubes and braces; winding limits and rotary/rectangular changes. |
| [08.stl](08.stl) | Nine independently tilted trees | 81 cubic terminals. Separate subtrees above one base, many dependent limbs inside each subtree. Construction checks their XY envelopes remain separate. |
| [09.stl](09.stl) | Gyroid sheet and interrupted cubic cage | Many holes, thin curved sheets, multiple contours and flat cutouts; tetrahedral-domain and rendering/resource limits. |
| [10.stl](10.stl) | Trefoil knot on three square piers | Nontrivial looping topology, curved substrates, rejoining regions and competing collision routes. |
| [11.stl](11.stl) | Ellipsoidal petal crown | Eight compound curved petals with rectangular ends, nonplanar attachments and an axial bore; explicitly challenges single-chart flattening. |
| [12.stl](12.stl) | Nested rotary shells | Three 1.8 mm shells, different heights, radial rectangular ribs and square tabs; repeated complete contours, bed yaw/head spin and winding resets. |
| [13.stl](13.stl) | Diagonal compound elbow | Two curved beams about y=x with square collars; compare a dedicated oblique rotation with combinations of ordinary rotations. |
| [14.stl](14.stl) | 24 mm pitch screw ribbon | Three turns, square ribbon section, cylindrical mast, radial braces and sharp teeth; test a coupled rotate/translate control. |
| [15.stl](15.stl) | Joined forest cathedral | Four third-generation trees, 108 terminal cubes, windowed towers, gyroid core, bowed buttresses and warped circular crown. Independent opportunities deliberately coexist with cross-links and a shared upper structure. |

## Machine profiles

These are synthetic benchmark rigs. They describe their own geometry and control
semantics and do not configure an attached physical printer. Load through the
program's machine-profile command. The compact head is attached to the arm; XYZ
carriages, a three-rotation bed and three independent arm rotations are included.

| Profile | Purpose |
| --- | --- |
| `profiles/01.json` | Same compact rig, bed rotations 120 deg/s and head rotations 15 deg/s. |
| `profiles/02.json` | Identical geometry, axes and limits; speeds reversed to bed 15/head 120 deg/s. |
| `profiles/03.json` | Identical rig with rotary timing unspecified, exercising the relevant transformation-count fallback. |
| `profiles/04.json` | Baseline rig plus a bed rotation about direction (1,1,0), equivalent to the y=x axis through the origin. |
| `profiles/05.json` | Baseline rig plus one bed screw control: rotate Z by q degrees, then translate local Z by q*24/360 mm. Range -1080 to +1080 degrees. |
| `profiles/06.json` | Profile 01 timings and controls with a larger 18×18×28 mm arm envelope and a 12 mm high, 3 mm radius nozzle. Compare clearance results with 01. |
| `profiles/07.json` | Baseline for 04/05: same rig with bed 40/head 60 deg/s, without their additional control. |

Timing data are optional; the program's current objective prioritizes quality
and safety before time. There is no separate switch that permits sacrificing
geometric quality to win a timing comparison. Comparisons here test the existing
quality-first ranking and its time/transform-count tie breaker.

The manifest includes endpoint-level mathematical witnesses through the actual
kinematics API: swapping the two speed assignments changes 60-degree yaw timing
from 0.5 versus 4 seconds to 4 versus 0.5 seconds; a 65-degree diagonal rotation
matches an ordinary three-joint endpoint to approximately 1.1e-16 matrix error;
the screw control cancels a three-turn helix at 73 samples to approximately
5.7e-14 mm. These are transform/timing checks, not complete routed jobs or a
claim that the bounded planner always selects the fastest available solution.

## Settings profiles

| Settings | Purpose |
| --- | --- |
| `settings/01.json` | Fine reference: 0.30 mm layers, 0.45 mm lines, 0.035 mm chord tolerance; automatic intent, smoothing on, serial preparation. |
| `settings/02.json` | The same geometric/process settings, with independent preparation enabled and four workers. |
| `settings/03.json` | Faster exploration: 0.60 mm layers, 0.65 mm lines, 0.06 mm chord tolerance. This is a different-quality run, so do not use it as the timed equivalent of 01. |
| `settings/04.json` | Fine reference with instruction calculations enabled for inspecting selected transforms and ranking equations. |

Fine profiles retain full-state logs but omit per-iteration solver history to
limit disk use. None disable collision, substrate, interpolation or inverse-map
checks. Some cases may reach the configured field-cell or search budget; a
specific, saved failure is useful benchmark evidence.

## Controlled comparisons

1. **Independent geometry:** try 01 and 08 with settings 01, then settings 02.
   Check the actual eligibility report and prerequisite graph. Concurrency is
   appropriate only for certified chunks with the required frame transitions.
   More visible branches do not imply more permitted workers.
2. **Dependency controls:** use 03, 10 and 15. Their joining geometry must not be
   treated as an already completed independent substrate. Ineligible work must
   retain the normal ordered planning behavior.
3. **Quality before speed:** use 06, 12 and 13, settings 01 unchanged, profiles
   01 versus 02. Compare actual moving axes, verified geometry and motion times.
   Faster rotation is not permission to distort the shape or skip a contour.
4. **A seemingly minor extra axis:** use 13 with profiles 07 and 04. The added
   diagonal control can represent some diagonal reorientations directly; the
   original axes can require multiple changing joint coordinates.
5. **Coupled operations:** use 14 with profiles 07 and 05. On a 24 mm pitch
   helix, a matching negative screw rotation can cancel both angular motion and
   height in the part-to-world transform. This makes fewer-control routes
   available; the planner still has to find and validate them.
6. **Collision-sensitive alternatives:** use 04, 05 and 11 with profiles 01 and
   06. Compare the same target geometry, recording the component pair and pose
   for each rejected approach. A field failure is separate from a collision.
7. **Intent and smoothing:** inspect 06/07/12/14 with automatic intent and
   smoothing on/off. Curved lobes and winding runs coexist with real corners;
   intended gear teeth and cubic transitions must remain sharp. Examine local
   strategy changes rather than expecting one mode for an entire model.
8. **Resource/diagnostic stress:** 09 and 15 challenge meshing, logs, replay and
   display unloading. Check bounded failure and usable recovery state when a
   configured budget is reached.

Use the built-in print simulation and original model comparison only for a
completed validated output. An isolated-chunk preview assumes its prerequisite
solids; it does not certify a complete physical job. Compare equivalently sampled
reconstructions before interpreting a shorter motion estimate as a quality-
preserving optimization. The planner uses a bounded search; a missed route is
not proof that no valid route exists.

## Construction and validation

The reproducible generator is `tools/generate_stress_15.py`. It uses analytic
curves/sweeps and Manifold solid operations, not the notebook or modifications
to the core slicing algorithm. Complex junctions receive bounded 0.002 mm mesh
simplification. The implicit sheets may include explicit 0.02 mm junction fillets
where coincident mathematical sheet edges would otherwise form pinched contacts;
their positions and added volumes are recorded in the manifest.
Unintended isolated crop specks and sealed crop pockets below 0.5 mm³ are removed
or filled during construction, respectively, with every signed volume and action
recorded. Larger disconnected features cause generation to fail. The designed
gyroid through-passages, limbs, teeth, lips and primary geometry remain.

Compact binary STL is used when its float32 coordinates preserve validity.
Where binary rounding merges distinct branch surfaces, a full-precision ASCII
STL is supplied under the same numeric filename. Neither format changes the
number of models. Every delivered file is re-imported through the application's
normal importer and checked for finite coordinates, consistent winding, positive
enclosed volume, watertightness, one connected solid and volume preservation.
These are geometry checks, not slicing or printability certification.

Regenerate from the project root:

```powershell
.\.venv\Scripts\python.exe tools\generate_stress_15.py --preview
```
