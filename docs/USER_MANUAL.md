# Sn Slicer user manual

## View and navigation
The numbered X, Y and Z axes originate at the physical bed origin and extend past it. Their spacing follows zoom. Object dimensions are a separate View toggle. Drag to orbit, middle-drag to pan, wheel to zoom, and F to fit. Click a face of the navigation cube for its corresponding view. View offers isometric and orthographic/perspective controls.

Open **View → Visibility** and click the eye beside a toolpath category,
machine component, or overlay. Path type and motion filters combine.
The travel and reorientation group controls their overall visibility,
with individual travel and axis-reorientation rows inside that filter.
Support columns, overhang faces, and rejected samples can be hidden separately.

Release the replay slider to show that position directly. The view uses the
configured display segment limit and retains overlapping geometry when moving
the slider. Choose a negative speed for reverse playback. Use **Resume slicing from a saved file** to continue planning from
a verified checkpoint.

## Sidebar and slicing

Windows shows a desktop notification when a build succeeds, fails, or is
cancelled. Terminal slices also post their outcomes to this inbox, including
interrupted runs. The taskbar icon counts unread outcomes. Click a notification or
open **View → Build notifications** to read the queued outcomes and clear
their badge. Unread outcomes survive a restart.

The left sidebar edits layer height, line width, wall count, infill fraction (0 to 1), solid layers, printing and travel speeds, conventional backend, design intent, smoothing and independent chunk preparation. Changes apply to the next slice. The Axes button opens machine geometry and control definitions. Settings contains all other process and diagnostic controls. Parameters are locked while slicing.

Set **Hollow thickness** under **Settings → Deposition** to use the same
millimetre target for the side walls and caps. **Automatic** uses twice the
wall count times line width for the sides and the solid-layer count for the
caps, with a minimum of one cap layer. An explicit thickness must fit two
line widths and one layer height. Caps are sampled at layer resolution.

Smoothing consolidates small strategy fragments without moving the mesh. Curved/faceted intent overrides automatic detection. Parallel slicing can prepare eligible chunk geometry and candidate machine instructions concurrently. The main planner checks each candidate's arrival, collision clearance and support against material already deposited before accepting it. External engines need their executable and explicit profile. Disable supports, arcs and coordinate-changing start scripts when using them.

**Shortcut slicing** in the left Build summary is enabled by default.
After chunk classification, a homogeneity check locates constant-section
regions, including cylinders and boxes. Eligible regions use a two-layer
printer instruction cycle to preserve alternating infill directions.
The mathematical sections are perpendicular to the chunk's local primary
printing axis. Equivalent sections yield a repeating geometry block. The
geometry stream jumps across that block after preparing its template;
remaining target layers are not individually generated or compared.
The cycle and its repeated height range receive a shared motion, collision,
and material-support certificate. Remaining cycles use translated joint
commands, extrusion and timing, stored as a compact repetition record.
Accepted material occupancy is also translated in bulk. If a region or
machine fails the certificate, ordinary planning continues and records why.

The viewport draws ordinary deposition as it is planned. When a repeated
instruction block is committed, its deposition appears in blue under
**Interpolated**. Replay shows the same block at its commit time. Clear
**Shortcut slicing** before starting a new slice to generate and plan every
layer individually. Full template diagnostics remain in the saved state log.

Boundary layers, transitions, bed tilt and custom kinematics can limit
reuse. A homogeneous shape alone does not establish repeatable machine
motion. Help → Chunk finding and classification describes the predicates,
tolerances and named algorithm elements. Earlier saved runs retain their
saved preparation when resumed. Start a new slice to use the new cycle
certificates. Build summary settings, machine name, and visibility choices
are saved per user and restored when Sn Slicer opens again.

The live view and replay draw deposited paths as opaque bead boxes using
the run's nominal line width and layer height. Their upper faces follow the
commanded path and their thickness follows the build normal. Adjacent
full-density fill paths therefore meet in the display. Travel remains a
line. The print simulator provides the extrusion-based material reconstruction.

## Axes and component geometry
Add components, choose their parents and shapes, then define translations and rotations. Parent choices update when components are added or renamed. Dimensions and offsets are millimetres. A virtual component (shape none) represents a moving reference frame; it is marked in red during preview. Custom mesh collision envelopes are conservative boxes. Ignore pairs are comma-separated component names.

### Attaching components

In **Component motions**, select a component and check one or more entries in **Attached to (multiple)**. These are physical connection constraints; reciprocal links and physical loops are allowed. For an arm carrying a nozzle, select nozzle and check arm. The first connection also selects that component as the **Motion reference** when the coordinate graph permits it. Additional connections must remain in contact throughout the configured motion ranges.

**Motion reference** defines the local coordinate frame and inherited movement. A component has one coordinate frame, with any number of physical connections. Reference-frame cycles are invalid; physical connection loops are allowed. This is forward kinematics with connection verification, not an automatic closed-loop mechanism solver. Configure coupled controls explicitly. Existing reference relationships remain implicit mounting connections even if not listed as additional connections.

The nozzle inherits the arm's translation and rotation, while its own controls can rotate it independently. Origins, offsets and pivots are local coordinates; changing the reference may change placement. World / printer frame is a fixed mounting reference. Model brackets or connectors when a physical connection bridges a gap.

### Saving and issue classifications

Saving in **Axes** or loading a machine profile makes that profile active for
future launches and ordinary headless slices. On Windows it is stored in
`%LOCALAPPDATA%\Sn Slicer\machine.json`. **Save machine profile…** exports a
separate copy. The `--machine` argument overrides the active profile for that
launch. Replays and resumed jobs use their recorded machine, leaving the active
profile available for the next launch.

Verification runs only when saving the Axes configuration. Editing and preview animations do not launch warning checks or popups. Save runs the checks in the background; **Verification details** retains the full issue list, classifications and exact joint coordinates and can save a JSON report.

**Fatal** issues include disconnected attachments, components adjacent at home that separate during motion, undefined expressions, zero rotation directions and nonfinite transforms. A zero rotation direction reports that rotation around nothing is not permitted and asks for a nonzero direction. **Warnings** include collisions, articulation interference, disabled collision checks and incomplete sample coverage.

Fatal issues block saving by default. **Allow saving fatal configurations**, also available in Settings, defaults off. Enabling it permits saving a representable configuration after an explicit warning acknowledgement; it does not make the configuration printable or bypass the slicer's checks. Broken file structure, missing references, invalid dimensions and cyclic coordinate frames still require correction because they cannot form a valid machine document. Collisions require Save acknowledgement in a warning popup; Cancel returns to editing.

Checks reuse forward kinematics and component collision predicates. They inspect home, sampled individual control ranges, pairwise limit combinations and simultaneous range samples. Connections use a 0.01 mm contact tolerance and track available home contact surfaces when components articulate. Collision envelopes and joint exemptions do not certify clearance.

These are bounded geometric diagnostics, not a continuous-motion proof. The report marks exhausted sample budgets. Virtual frames and unmodeled brackets, bearings or telescoping mechanisms cannot establish physical connectivity on their own. Add geometry for physical connectors. Preview remains an animation, not a motion approval.

Each independent control commands q. Translation vectors are expressions such as (q,0,0). Rotation vectors specify the line direction, with an origin point and an angle expression in degrees. Rotating about y=x uses direction (1,1,0). Expressions support q, pi, e, arithmetic and the supported trigonometric functions; trig takes radians. Coupled operations share one q, as in a screw rotation plus translation (0,0,q/360*5). Operations execute in displayed order. Blank speed uses transform count for time ranking. Unit is deg or mm; limits, home, speed, acceleration and setup time refer to q.

Preview component animates its controls in sequence. Preview motion animates only the selected operation. The red marker shows the moving frame even for virtual carriages. Labels show the commanded value and range. These are geometry animations, not collision-approved printer moves.

The tool/output page selects the bed and tool components, TCP, tool-up direction, nozzle and filament dimensions and collision clearance/contact allowance. Optional G-code scripts are passed to export; unique nonreserved output letters are required for every configured joint.

## Export printer program
Export saves the already completed, support-checked machine instructions. Native .snjob retains the machine, settings, source hash, joints, extrusion and timing. G-code uses this application's multi-axis G90/M83/G93 convention with configured joint letters. The controller must support those semantics. Export does not connect to or start a printer. Incomplete or isolated chunk tests cannot be exported as complete printer jobs.

New full-state logs and replays use `.snlog` and `.snreplay`. Existing `.ffjob`,
`.fflog` and `.ffreplay` files remain accepted by the matching Open and Resume
commands; their contents do not need conversion or renaming.

## Deposition stops and support proposals

On a deposition stop, the details pane gives the chunk, layer, path type and
first failed contact in bed-fixed coordinates. A bead underside is tested
against the bed and earlier material. A straight fill bridge also needs
existing anchors on both sides of the gap. The event lists rejected spans and
reports a measured lateral gap when earlier horizontal beads are available.
The path number and layer number displayed in the message start at 1.

**Support proposal** shows candidate columns for the exterior in the original
bed orientation. Blue columns start below orange exterior faces. Red points
mark rejected path samples. An interior fill or motion failure can have no
nearby candidate column. The proposal event reports
bed and model anchors, out-of-footprint sites, and whether a candidate tip
lies near the first blocked contact. The supported assembly requires a new
slice to verify clearance and deposition.

## Simulation and quality

The current geometric bead model uses nominal nozzle standoff, observes smaller
consecutive horizontal TCP-plane steps when available, and infers bead width
from executed distance and filament volume. Reports identify material model 3.
Historical model 2 instead inferred smaller height at nominal width; those old
scores are separate measurements. Neither model includes thermal flow or sag,
and physical bead shape is not uniquely determined by joints/time/extrusion.

**Adaptive gap fill**, in Deposition settings, proposes variable-width walls in
thin omitted solid regions. **Gap min width ratio** sets the smallest permitted
width relative to nominal line width. Intentional sparse infill voids remain
empty. The option defaults on for new slices and can be disabled. Older resume
files preserve their original disabled setting when the option was absent.
Simulation executes saved joint and extrusion commands and reconstructs bead volume. Choose the original source for comparison. Similarity uses SciPy Jaccard overlap and bidirectional Hausdorff distance at the selected grid spacing. Export simulated mesh saves that reconstruction. Thermal flow and sag are outside the material model. Sparse infill creates deliberate internal space; use infill 1 for solid comparisons.

## Logs, replay and recovery

**Geometry preflight**, in Settings → Geometry and routing, prepares all chunk
geometry before machine routing. It can expose a later invalid field before
spending time on the base. It defaults off and caches geometry on disk. Actual
machine travel, collisions and material support still follow print order.

Similarity reports include grid origin/shape and printed, reference,
intersection and union voxel counts. Different grid spacings are separate
measurements. An incomplete reconstruction measures only the saved prefix and
cannot establish final-part fidelity. A smaller spacing needs more memory.

With smoothing on, confirmed circular walls in identity domains can use
tolerance-bounded rotary arcs. Explicit sharp intent, mixed contours, field maps
and variable-extrusion external paths keep their existing geometry decisions.
Record state saves session.snlog with model, machine, constructed instructions, evaluation history and current material. Solver iteration recording controls detail and size. The instruction-calculation toggle defaults off; enable it to inspect substituted equations. Select an evaluation to inspect its data. Save full-state log captures a consistent snapshot. Resume from saved file accepts the interrupted session.snlog or a replay containing sufficient original resources and commands, and continues from a verified boundary. Retain any SQLite journal alongside an interrupted log until recovery. Change the run/output directory if storage is full.

Replay records visual history and supports playback, seeking and speed changes. Visual segment limit bounds displayed geometry; it does not erase planned instructions or saved logs. Proposed supports identify missing substrate and require re-slicing with the assembly. A bounded search failure reports that no validated route was found in the configured search.


## Pivots and preparation failures
The pivot coordinates are local to the current operation, after the component origin and preceding operations. Geometry offset only places the displayed and collision solid. A carried nozzle inherits its motion reference's rotations; its own axes remain local independent controls. Carriages with shape none are reference frames rather than physical solids.

A geometry preparation failure does not establish that the configured axes cannot print a model. Diagnostics distinguish failed deformation or substrate charts from IK, collision and deposited-material failures. A vertical support proposal is for the original bed orientation; it does not prove all rotary alternatives require supports.

**Help → Core algorithm change log** lists the exact core changes, equations, tests and limitations. New runs and completed programs record their algorithm revision, with detailed state retained in session.snlog.
