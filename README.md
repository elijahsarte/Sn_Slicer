# Sn Slicer

A native Python application for hybrid conventional and rotation-field multi-axis slicing. The supplied `main.ipynb` is the basis of the volumetric field pipeline; all extracted and adapted code is attributed in source comments and in [notebook provenance](docs/NOTEBOOK_PROVENANCE.md). The notebook remains unmodified. **The `Old` directory is excluded.**

![Sn Slicer desktop](artifacts/interface/native-ui.png)

Version 0.3 adds a white interface, a component-first **Axes** editor, default-on contour smoothing, optional independent chunk preparation, custom region tests, and substantially smaller diagnostic logs. See [the current validation and measurements](docs/VALIDATION_0_3.md).

The [25-model quality report](artifacts/quality_98/REPORT.md) and
[results workbook](outputs/quality_98_20261106/Slicing_Quality_Results.xlsx)
retain complete reconstructions, partial attempts and preparation/search failures.
The all-model 98% target remains unmet. Exact core changes and restrictions are
recorded in [the algorithm change log](docs/CORE_ALGORITHM_CHANGES.md).

With parallel slicing and live visualization enabled, each active chunk worker gets a differently colored preview nozzle. It traces the worker's prepared paths in the chunk's position on the part. The printer program still orders motion and collision checks sequentially.

## Branch access and posture optimization

Sibling interleaving advances branches from a common parent on shared section
fronts. Lookahead compares upcoming access before selecting the next branch.
Every actual collision and material-support check remains mandatory.

Negative nozzle height, body angle and TCP distance are optimization costs,
not posture exclusions. Sideways, perpendicular and inverted orientations are
permitted over the full orientation sphere, subject to actual joint limits,
reach, collision, positional fidelity and material support. The planner prefers
smaller geometric costs and uses time/transform count to break geometric ties.
There is no normal-deviation cap or override control. Old saved cap fields and
the legacy CLI override option no longer constrain new continuation poses.
Search remains finite; failure does not prove mathematical impossibility.

Recovery retains historical branch choices through the selected boundary,
then makes new lookahead decisions using the restored deposited material.
The [mathematics](docs/ALGORITHM_MATHEMATICS.md) and
[change log](docs/CORE_ALGORITHM_CHANGES.md) describe the finite search and
sampling bounds.

## Start the application

Create a fresh virtual environment on each computer. The project accepts
Python 3.12 and later. Choose a version with compatible native dependencies
for your operating system. From the source folder on Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -B -m pip install --no-compile -r requirements.txt
.\.venv\Scripts\python.exe -B launch.py
```

On macOS or Linux, use `python3.12 -m venv .venv`, then use
`.venv/bin/python` in place of `.venv\Scripts\python.exe`. Native
dependency wheels and a working OpenGL driver are required for the GUI.
With a built wheel, install the wheel in the fresh environment and run
`python -B -m sn_slicer` using that environment's interpreter.

Pass a model to start slicing as soon as it loads. The desktop window shows
live progress and the toolpath.

```powershell
python -m sn_slicer "examples/stress_15/01.stl"
```

Add `--open-only` to inspect the model before slicing, or `--headless` to
slice in the terminal. Use `--disable-live-slicing-vis` to keep the desktop
window, progress, logs and saved replay but suppress live toolpath/geometry
updates throughout that invocation (including automatic slicing). The replay
controls remain available. For example:

```powershell
python -m sn_slicer "examples/stress_15/01.stl" --disable-live-slicing-vis
```

`requirements.txt` installs Sn Slicer and its runtime dependencies from
`pyproject.toml`. Use the extras below to add CUDA, CAD import, or test tools.
The installed command is `sn-slicer`. The active package and generated internal
files now use Sn Slicer names. New programs, full-state logs and replays use
`.snjob`, `.snlog` and `.snreplay`; existing `.ffjob`, `.fflog` and `.ffreplay`
files still open and resume without conversion. Historical run filenames and
frozen benchmark source copies retain their original names.

Native extensions need a wheel or a working source build for the selected
Python version. The project has no Python upper version limit. When trying
a newly released Python, check the installation before moving your working
environment to it. CUDA and CAD import have their own native dependencies
and may gain support on a different schedule.

### Python 3.15.2 on Windows x64

Manifold 3.5.4 has no upstream Windows wheel for CPython 3.15. A local build
from the upstream source is available in this workspace under
`artifacts/python315/`. Use it when installing on Windows x64:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe -B -m pip install --no-compile --find-links artifacts/python315 -r requirements.txt
.\.venv\Scripts\python.exe -B -m sn_slicer
```

If you transfer the source with Git, copy the Manifold wheel separately
and point `--find-links` at its containing directory. If a compatible
wheel is available from PyPI, use the standard install command.
The local wheel uses upstream Manifold with its optional internal
parallelization disabled. It was built with LLVM-MinGW 20260616 (UCRT),
Ninja, and `CMAKE_ARGS="-DMANIFOLD_PAR=OFF -DCMAKE_MODULE_LINKER_FLAGS=-static -DCMAKE_SHARED_LINKER_FLAGS=-static"`.
The Python 3.15 dependency set permits the
scikit-image 0.27 release candidate for its CPython 3.15 wheel. At the
time of this validation, the optional CUDA and OpenCascade packages
had no matching Windows x64 wheels for Python 3.15.

Use **File → Open 3D object** or **File → Examples**. Configure the printer under **Settings → Axes**, then **Settings → Slicing and diagnostics**. Click **Slice object**. Orbit, pan and zoom remain available while the worker calculates paths. Select an evaluation to inspect its numerical details. Full-state logging retains mathematics independently of text-log verbosity.

File, settings, profiles, replay and export commands are in the menu bar. The build summary and evaluation panels are movable, resizable docks; hide either under **View**. The summary collapses on narrow windows, and the evaluation panel moves below the viewport on small screens. Dialogs fit the current monitor's available work area, support resizing/maximizing, and keep their confirmation buttons outside scrolling contents. Input units are under **File → Input units**.

The viewport colors conventional deposition green, rotary deposition amber, transitions blue, and fallback deposition pink. Printer visibility does not disable collision checks. **View → Fit object** (`F`) follows the currently transformed object. Live visualization can be disabled independently of recording.

### Moving to another computer

Copy the source or install its wheel. Leave the old virtual environment,
build outputs and Python caches behind. Use the launch commands above to
suppress Python bytecode writes. The installed `sn-slicer` command is
also available after activating the environment.

Export your machine from the Axes workflow and import the profile on the
destination. For custom component meshes, keep each mesh and its companion
assets in the same relative location to the JSON on the destination.
Profiles exported on the same volume store relative mesh references.
For older absolute references or assets on another volume, reselect the mesh
on the destination and save the profile. The active machine is saved per user.
Export custom slicing settings separately and update any external engine,
engine profile, run or output paths specific to the old computer.
The built-in slicer requires no external executable. Relative run and output
directories start from your working directory, so launch from a writable
directory. Run `python -B -m sn_slicer --write-examples` there to generate
the starter examples and profiles.

Use `pip install --no-compile ".[cad]"` from source for CAD import or
`".[test]"` for tests. `requirements-tested.txt` records the earlier tested
Windows Python 3.12 environment.

### GPU acceleration

The interactive viewport uses VTK/OpenGL. For compute acceleration on
supported NVIDIA systems, install one CUDA extra in the same environment.
For example, run `python -B -m pip install --no-compile ".[cuda12]"` from
source, or use `".[cuda13]"` for a CUDA 13-compatible driver and GPU.
The extras install CUDA runtime components through CuPy. See the
[CuPy installation guide](https://docs.cupy.dev/en/stable/install.html).

Simulation automatically uses CUDA for reference and print boundary
calculations on sufficiently large voxel grids when device memory allows.
Simulation results identify the backend. Small comparisons, unavailable
CUDA and other GPUs use SciPy for these calculations. Set
`SN_SLICER_GPU=off` before launch to force CPU compute. Geometry preparation,
path planning, printer safety checks and the other simulation stages run on
the CPU.

## What is implemented

- STL, OBJ, 3MF, AMF, PLY, OFF, GLB/glTF and VTK surface import through Trimesh/VTK; STEP, IGES and BREP through the CAD extra. Input scale is selectable. Open or zero-volume meshes fail with a diagnostic instead of being silently filled.
- A component tree and any number of named axes. Each axis owns an ordered chain of translations and rotations about arbitrary lines, with limits, home position, optional speed, acceleration and setup time. Components can be boxes, cylinders, cones, spheres, custom meshes or virtual links.
- Conventional Python perimeters, nested holes, alternating clipped infill, bottom/top skins and local terrace skins. Optional external PrusaSlicer/CuraEngine adapters feed their deposition paths into the same field and motion planner.
- Supported-core extraction followed by attached outboard chunks. A chunk's shared attachment defines its local printing frame. Higher islands separated from the base by air stay in the unprinted branch. Every split checks volume conservation.
- Contour evidence from XY, XZ and YZ sections. Coherent small-angle turning favors rotary motion; straight edges, large corners and zigzags favor conventional motion. Global and spatial curved/faceted overrides preserve explicit design intent. Straight runs are reevaluated inside mixed paths.
- The notebook-derived tetrahedral rotation field, support-path graph, neighbor smoothing, sparse deformation, conventional slicing in the deformed domain and signed-barycentric inverse mapping. Graph-like curved attachment surfaces can be flattened in the slicing domain and restored by inverse mapping. Invalid/inverting fields stop with diagnostics.
- Bounded multistart inverse kinematics. Feasible candidates are ranked lexicographically by fidelity, negative vertical body displacement, horizontal body angle, body distance, then time/transform count. Curved paths request tool-relative tangent control as well as build-normal alignment. Closed-contour look-ahead allows rotary unwinding between loops.
- Conservative component-envelope collisions, deposited-bead occupancy, sampled joint-space sweeps, direct/lifted/parked transitions and bounded bidirectional search for alternate travel routes. Lifts can follow either tool-up or the tilted bed's normal. Firmware joint interpolation is checked against the requested part-space path and subdivided when necessary. Intermediate moves are explicit instructions.
- Background slicing, pause/cancel, an interactive 3D printer/model view, evaluation log, mathematical inspection, replay recording, playback, seeking and playback speed controls.
- Structured JSONL journals, scoped failure reports with traceback and last event, process-wide Python/native fault logs, complete-plan export and diagnostic partial replays. No deposition point is silently skipped to produce an apparently successful file.

## Axes

Choose **Settings → Axes**, select one component, and add rotations or translations directly. The bed appears once; its default three rows are its independent X-, Y-, and Z-axis rotations. Selecting a motion exposes its limits, home value, timing, and printer output letter. **Component geometry**, **Tool output**, previews and JSON editing remain available. Only a mechanically coupled control (such as a screw) needs several motions sharing one `q`; use the explicit coupling button for that case.

The component parent relation is a tree rooted at `world`. Joint origins are measured in the parent frame. Axes are applied in table order within their component; operations within an axis are applied in chain order. Translations are in millimetres, rotation amounts in degrees, and trigonometric functions accept radians.

Examples:

| Transformation | Builder entries |
| --- | --- |
| Bed roll | Rotate, vector `(1,0,0)`, origin `(0,0,0)`, amount `q` |
| Rotate about the line `y = x`, `z = 0` | Rotate, vector `(1,1,0)`, origin `(0,0,0)`, amount `q` |
| Rotate about a displaced line | Set the line direction and a point on it as the rotation origin |
| Extend an arm along local X | Translate, vector `(q,0,0)` |
| 5 mm-pitch screw | Rotate by `q`, then translate by `(0,0,q/360*5)` |
| Coupled linkage | Chain operations whose coordinates/angles are arithmetic expressions of the same `q` |

Expressions support `q`, `pi`, `e`, arithmetic, `sin/cos/tan`, inverse trig, `sqrt`, `radians/degrees`, `exp/log`, `min/max/abs`. An AST interpreter accepts only those operations; it does not evaluate Python code. Scale/shear are not modeled as printer joints: the modeled printer components are rigid bodies. Coupled rigid transformations can be chained indefinitely.

**Tool TCP** is the deposition point in the tool component's local coordinates. **Tool up** points from that point into the nozzle/head. Geometry offsets locate the physical body relative to this frame. Explicit collision exclusions describe intended mechanical contacts; exclusions should be limited to genuinely joined geometry.

The bed frame's `z=0` plane is the initial build surface. Its actual cross-section, including holes or circular boundaries, must support the model's initial footprint. Later chunks can attach to sloped or graph-like curved printed surfaces.

The default profile is a Cartesian head with a three-axis bed. `profiles/three_axis.json`, `diagonal_axis.json` and `screw_axis.json` demonstrate alternatives. Profiles are editable JSON as well as GUI tables.

`profiles/compact_head_demo.json` is an illustrative small-head geometry with a fully rotating bed for clearance experiments. It is a mathematical example, not specifications for a measured printer.

## Conventional slicer integration

Select `builtin`, `prusa` or `cura` in settings. External engines require their executable and an explicit profile/definition. For Windows PrusaSlicer use `prusa-slicer-console.exe`. CuraEngine also requires its normal definition resources to be installed and discoverable. The adapter disables positioning scripts, adhesion and support generation, and requests centered coordinates; it reads linear deposition only. The planner generates its own travel, retraction and axis transformations.

External G-code parsing handles absolute/relative XYZ, absolute/relative extrusion, extrusion resets and feed values. Unsupported arcs, inch units and coordinate offsets are rejected. Extrusion outside the deformed volume is rejected. External CLI compatibility is version-dependent; the parser is tested, but no installed external slicer executable was available for a full engine integration test in this environment. The included Python engine is functional without one.

## Commands and output

### Instruction calculations and print simulation

Enable **Settings → Slicing and diagnostics → Diagnostics → List calculations for each instruction** before slicing. It defaults off. Select an instruction in the evaluation list to see its equations and substituted values, including joint transforms, timing, filament volume and, for deposition, source extrusion and sampled interpolation checks. The listing is available in the instruction journal even when the general math log is off.

Open **Simulation → Simulate current printer program** after slicing or opening a full-state log. **Open printer program and simulate** accepts `.snjob` and the slicer's generated G-code dialect. For G-code, load the same machine and slicing settings used for export. Use `.snjob` for jobs with custom start or end scripts. Recorded prefixes are labeled partial, and isolated chunk tests require their assumed substrate and are excluded.

Choose a reconstruction spacing, run the simulation, and use the playback controls to watch the printer move and material accumulate. The reference overlay is optional. If the original model is not already paired with the program, choose it using the original import units. **Export simulated mesh** saves the reconstructed material as STL or OBJ in the part frame.

The simulation reconstructs nozzle positions from the commanded axes and forward kinematics, handles filament retraction and repayment, and sweeps an extrusion-dependent bead along sampled motion. It uses an immediate-placement material model. Thermal flow, cooling, and sag are outside that model. The exported mesh is an isosurface of the resulting material grid. [PyVista contour API](https://docs.pyvista.org/api/core/_autosummary/pyvista.datasetfilters.contour)

Numerical reconstruction runs in a separate process, keeping VTK computation away from the interactive Qt renderer. Cancellation releases that process. Flat beads retain their full height through circular joins; artificial subdivisions no longer pinch every join into a cavity.

The live slicing preview draws toolpath centerlines. Use the print simulation to see the deposited bead volume. The default 20% infill leaves open space between lines inside the part, with solid top and bottom skins. Set **Infill** to `1.0` in Slicing and diagnostics for a fully filled interior. The built-in slicer overlaps fill slightly with the inner wall, and the simulation uses a flattened bead cross-section to represent bonding between adjacent tracks and layers.

Deposition paths now require supporting material. The planner tests sampled bead undersides against the actual bed and previously accepted beads, then checks the commanded joint interpolation. Same-layer wall segments cannot support an indefinitely growing overhang. **Max bridge span** permits straight infill/skin bridges only between two existing anchors and defaults to 5 mm. Set it to zero to require underlying contact throughout. These are geometric checks at a recorded sampling resolution, with the configured overhang allowance.

Extrusion follows the executed part-space arc length. A short move that would spend most of its travel rotating is prealigned without extrusion or subdivided. Mixed contours release their tangent constraint on conventional sections, and each continuous curved run receives its own rotary lookahead. Only accepted, executed bead geometry supplies later chunks.

Horizontal support queries use a [Shapely STRtree](https://shapely.readthedocs.io/en/stable/strtree.html) over accepted bead footprints. The nearest footprint gives distance to their union directly, avoiding repeated polygon merging/buffering. The extra planar index retains at most eight planes; other orientations use the 3D material index.

**Simulation → Verify saved program support** reads a `.snjob` and its original model, executes its joint/extrusion commands, and checks deposition support independently of its target-point annotations. Older programs require this verification before printer export. The live instruction summary also lists the rotary axes actually moving.

When planning fails because a field, build direction or deposition path cannot be validated, the ending view shows red overhang faces and blue proposed supports. **View → Support proposal** toggles them. Columns contact sampled overhang surfaces and end at the bed or the first solid below. The proposal uses the original bed orientation and **Support spacing**. It needs re-slicing and collision checking as part of the supported assembly. A failed bounded field or axis search reports that failure explicitly and does not establish that every possible support-free plan is impossible.

The **View** menu includes object dimensions, numbered world axes and grid, orthographic/perspective projection, standard views, and Fit object (`F`). The orientation widget provides clickable camera directions. Dimension lengths stay in the model's coordinates while the printer moves, and numerical axes show world coordinates.

Similarity is **volumetric intersection over union**, evaluated with SciPy's `scipy.spatial.distance.jaccard` on the same grid in the same coordinate frame. The surface Hausdorff distance uses SciPy's `directed_hausdorff` in both directions on the voxel boundary points. It is reported in millimetres with the grid spacing and point counts. Very large surfaces use deterministic subsampling to bound comparison time. Coverage measures how much of the reference volume has material, and excess measures how much simulated material is outside it. Intentional infill voids reduce volumetric similarity, so read it alongside surface coverage and excess. [SciPy Jaccard metric](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jaccard.html), [SciPy Hausdorff distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.directed_hausdorff.html)

```powershell
# Conventional core plus two bed-reoriented side chunks, saved in sliced_models/
.\.venv\Scripts\python.exe -m sn_slicer --headless --demo mushroom --settings profiles\fast_preview.json

# A curved contour using rotary motion
.\.venv\Scripts\python.exe -m sn_slicer --headless --demo cylinder --settings profiles\fast_preview.json --output sliced_models\cylinder.gcode

# Your own model and machine
.\.venv\Scripts\python.exe -m sn_slicer part.stl --headless --machine profiles\six_axis_bed.json --output part.snjob

# Numerical, integration, CAD and native GUI checks
.\.venv\Scripts\python.exe -m pytest tests -q
```

Headless slices use the active machine and last slicing settings saved in the
desktop app, including **Shortcut slicing**. Pass `--settings` or `--machine`
for a per-run profile, or `--parallel` / `--no-parallel` to override that
setting alone. Recovered jobs keep their archived machine and planning settings.

`fast_preview.json` deliberately has no infill or solid skins and uses thick layers to exercise geometry quickly. Use `default_settings.json` or your own calibrated process settings for a filled part.

Completed printer programs save automatically as `.snjob` files in `sliced_models/`. **Settings → Slicing and diagnostics → Diagnostics → Output directory** controls this location. The GUI shows the path when slicing completes. Explicit CLI `--output` paths override the default. Isolated chunk previews and incomplete slices only produce diagnostic artifacts.

**`.snjob`** is the versioned native JSON program. Version 2 stores instruction field names once (`instruction_columns`), repeated words once (`symbols`), and instructions as rows. It retains the complete machine definition, settings, source hash, joint coordinates, target, normal, extrusion, duration, chunk, layer, mode and statistics without rounding coordinates. `sn_slicer.export.load_program` reads both legacy jobs and version 2. Joint-vector ordering is `machine.axes`. A controller consumer must understand the versioned format; G-code export keeps its existing command convention.

**`.gcode`** uses the notebook's absolute-joint/relative-extrusion/inverse-time convention (`G90`, `M83`, `G93`), with all explicitly configured joint letters and `F = 60 / seconds`. Every axis needs a unique nonreserved letter. It is **not universally compatible with ordinary three-axis firmware**. Configure a matching controller, axis semantics, home state, start/end commands, thermal behavior and material process. No automatic hardware connection or unsolicited machine motion is included.

Run artifacts are saved under `runs/<UTC-time>-<id>/`:

| File | Contents |
| --- | --- |
| `session.snlog` | Self-contained full-state log: inputs, fields, instructions, every recorded evaluation/math payload, pending work and deposited-material occupancy |
| `events.jsonl` | Sequence-numbered evaluations, contexts and selected mathematics/visual data |
| `failure.json` | Error code, traceback, exact evaluation context, inputs and preceding event |
| `session.snreplay` | Complete visual replay with embedded model/profile/settings |
| `partial.snreplay` | Failed/cancelled-session diagnostic replay |
| `external-*.log` | External slicer stdout/stderr |

Replays are ZIP/JSON/NumPy data with schema and resource checks; no pickle or embedded executable code is loaded. Saving a replay uses the original run's profile/settings snapshot even if the editor has subsequently changed.

## One-file state logs and responsive playback

**File → Save full-state log** (`Ctrl+Shift+S`) saves a consistent `.snlog` snapshot while a run is active, stopped, cancelled or complete. **File → Open full-state log** opens it for mathematical inspection and playback. A successful plan loaded this way can also be exported. The single file contains the model, source hash, exact machine/settings, embedded component meshes, chunk/support geometry, tetrahedral field, all constructed instructions, rejected candidates, solver residuals when enabled, collision samples, inverse mappings, current source/subsegment targets and deposited-bead occupancy. An explicit save includes camera and interface state. No separate STL or journal is needed to reopen it.

The file uses lossless dictionary and delta encoding for events and content-addressed, byte-shuffled compression for NumPy arrays when it saves space. Transactions checkpoint the live database. Use `sn_slicer.snapshot.StateReader` for programmatic inspection.

**Record state** defaults on. It is independent of text-log severity and visualization. **State solver iterations** controls detailed residual history and file size. Complete history consumes disk space; disabling it cannot retroactively recover missing evaluations. Older `.snreplay`/JSONL files retain only the data recorded by that older run.

Choose **Run directory** in the Diagnostics tab to put live artifacts on a drive/folder with sufficient space. It defaults to `runs` under the working folder; full numerical histories can be much larger than visual replays.

### Resume an interrupted slice

Terminal slicing always records recovery state. After closing or terminating
PowerShell/Python, rerun the same headless command: a matching interrupted job
is recovered automatically with its saved model, machine, settings and accepted
instructions. `--fresh` starts over intentionally. To recover the latest stopped
terminal job without finding its filename:

```powershell
python -B launch.py --headless --resume-latest --settings settings.json
```

The settings file selects the run/output directories; slicing parameters come
from the saved job. Recovery uses the last committed completed path boundary
and recomputes an unfinished path. Verified unchanged prepared chunks are reused.
Every completed path/cycle boundary is committed durably; intermediate
diagnostic writes are batched to avoid repeated disk stalls.
The default SQLite WAL mode retains committed paths after terminal/Python
termination. Keep any `session.snlog-wal`, `session.snlog-shm` or
`session.snlog-journal` beside an interrupted log until recovery. Use the
application's Save command to obtain a standalone file during an active run.
For per-commit protection against computer power loss as well, set
`$env:SN_SLICER_POWER_LOSS_PROTECTION='1'` before launching; this requires
additional disk synchronization. Normal mode may lose recent commits after
an OS crash or power outage.
Isolated chunk tests recover with the same assumed parents and still cannot
export printer instructions. A closed terminal cannot relaunch itself; recovery
starts when you rerun the command. Original run folders remain intact.

Keep **Record state** enabled for automatic recovery after a crash or disk-full error.

1. After freeing disk space or changing **Run directory** and **Output directory**, choose **Slicing → Resume from saved file**.
2. Open `runs/<run-id>/session.snlog` from the interrupted run. Keep any `session.snlog-journal` beside it until SQLite has recovered the database. A complete or partial `.snreplay` also works when it contains the original model, profile and motion commands.
3. Accept the latest recorded instruction count or enter an earlier one. Checkpointed files resume at the last completed path boundary at or before that count. The planner verifies the regenerated path geometry, reconstructs the saved machine pose and deposited material, and continues in a fresh run directory. Any work after that boundary is recomputed.

Older files without checkpoints can resume by reproducing and verifying the saved instructions through the selected count. A changed backend or machine geometry can prevent a match. For those runs, use the original resources or start a fresh slice. Replay playback still supports seeking independently of slice recovery. These controls continue planning a printer program from its original start.

```powershell
.\.venv\Scripts\python.exe -m sn_slicer --headless --resume-from runs\<run-id>\session.snlog --through-instruction 250
```

The live event feed and replay history are disk-backed. The evaluation list uses virtual rows with a small payload cache. Geometry grows in fixed batches; completed batches are reused, and old displayed batches are unloaded at **Visual segment limit** (default 50,000). This changes only the displayed history, not the planned program, collision occupancy or saved log. Updates have a time budget and render at most 15 frames per second. Replay seeking is incremental, so camera and window controls remain responsive. **View → Clear displayed history** releases displayed paths without erasing the log.

Source segments have configurable work and time budgets. A contour that exhausted rotary alignment keeps its conventional fallback for that contour's remaining instruction set; normal fidelity and collision checks remain active. Subdivision interpolates both normal and tangent. These rules prevent repeated whole-turn retries from turning one tiny source segment into thousands of microscopic instructions. Exhausting a budget produces an explicit diagnostic and blocks complete-program export.

The investigation of the upside-down Benchy is documented in [Benchy diagnosis](docs/BENCHY_DIAGNOSIS.md); its saved machine profile is preserved in `profiles/benchy_logged_machine.json`. The final checks and their limits are recorded in [validation](docs/VALIDATION.md).

## Composite model validation

Actual slicing, live status, errors and saved-path images are available from
PowerShell without controlling the desktop. For example:

```powershell
python -B launch.py --headless examples/stress_15/01.stl --settings settings.json --machine machine.json
python -B tools/inspect_slice_run.py artifacts/my-run
python -B tools/render_slice_run.py artifacts/my-run --output artifacts/my-run/paths.png
```

Use the run directory printed by the slicer for the last two commands. The
inspector reports the current chunk/layer, instruction count and failure.
Headless slicing prints periodic progress every ten seconds; adjust this with
`--progress-interval SECONDS`, or use zero to disable the periodic messages.
The renderer also works on active or failed runs; `--instruction 1000` selects
a prefix and `--segments 50000` controls retained display history. It uses
recorded physical bead dimensions where checkpointed, reporting explicitly
when an unfinished path or older log requires nominal dimensions. Reading
ends before off-screen rendering, so the slicer can keep writing its log.

`examples/hybrid_validation/` contains five reproducible, watertight solids joining curved and rectangular features: a twisted fluted hub, dome/chimney, hollow S-bend duct, reentrant hook, and a bored saddle with two outboard wings. The manifest records dimensions and construction details.

```powershell
# Generate inputs without slicing, then run all cases with full-state logging.
.\.venv\Scripts\python.exe tools/Examples/validate_hybrid_models.py --generate-only
.\.venv\Scripts\python.exe tools/Examples/validate_hybrid_models.py --reuse-models

# Investigate a result's actual joint motion, log evaluations and sections.
.\.venv\Scripts\python.exe tools/Examples/inspect_hybrid_result.py artifacts\hybrid_validation\<attempt>\<model>\result.json

# Recheck a saved output at finer reconstruction spacing.
.\.venv\Scripts\python.exe tools/Examples/validate_hybrid_models.py --resimulate artifacts\hybrid_validation\<attempt>\<model>\result.json --pitch .08 --resolution-check
.\.venv\Scripts\python.exe tools/Examples/validate_hybrid_models.py --collect
```

Each completed `.snjob` is loaded from disk, independently checked for deposition support, and simulated through the same API as the GUI. Blocked cases reconstruct their accepted prefix with an explicit partial label. Results retain source hashes, settings, machine geometry, native output, reconstructed STL, images, library metrics, and any error. `artifacts/hybrid_validation/summary/report.md` compiles each machine/process configuration and retains the attempt history.

## Engineering limits

This is a working **research implementation**, not a proven universal slicer or a printer-certified controller. These limits affect the requested general case:

- A triangle mesh cannot reveal all original design intent. Automatic curved/faceted classification is evidence-based; use intent overrides for intentionally faceted polygons or coarse curved meshes.
- Chunk splitting and kinematic routing are finite searches. A failed search means **no route was found within the configured limits**, not that no route exists mathematically. The candidate quality order is strict, but global optimality over all decompositions and trajectories is not proved.
- Collision checks cover the specified geometry and deposited beads with conservative envelopes and finite sweep spacing. They can reject valid close-clearance routes and can miss motion between samples, especially with rapidly varying custom expressions. They do not constitute continuous-time collision certification. Smaller steps improve resolution at substantial cost.
- Graph-like curved supporting surfaces can be inverse-mapped. Arbitrary multi-sheet/closed attachment fields may require additional decomposition; volume, mapping or collision failures stop the job. Complex hooks can expose these limits. Visual support proposals are available; executable support toolpaths and global replanning after an exhausted chunk are not implemented.
- The built-in conventional engine does not replace the years of material/process tuning in established slicers: no adaptive-width walls, pressure advance, thermal simulation, nozzle deflection, material sag or adhesion/gravity model is included. Thin regions that produce no paths fail; narrow subfeatures within an otherwise printable region may need a thinner line width.
- Display and collision geometry must represent your actual printer. Joint velocities without configured values use a documented default for motion-duration estimates; time ranking uses transformation count when timing data is incomplete. Motion estimates exclude heating and other physical process delays.

The numerical choices, equations and architecture are described in [architecture](docs/ARCHITECTURE.md). Library research and primary-source links are in [research](docs/RESEARCH.md).

The consolidated application manual is available through **Help → User manual** and in [docs/USER_MANUAL.md](docs/USER_MANUAL.md). The interface uses native Qt/Windows controls. Bed-coordinate axes and grid change tick spacing with zoom; component and operation previews animate in their own window.

In **Axes → Component motions**, **Attached to (multiple)** declares physical connections, while **Motion reference** controls inherited movement and local coordinates. Verification runs only on Save. Disconnections and undefined motion are fatal and block saving unless the default-off override is enabled; collisions are acknowledged warnings. Physical connection loops are supported as verified constraints, not an automatic closed-loop solver. See the consolidated user manual for coverage and limitations.


Core algorithm changes are documented in [the detailed change history](docs/CORE_ALGORITHM_CHANGES.md), also available in Help. Runs record their algorithm revision. The November 6 rotating-arm Benchy investigation and remaining single-chart limitation are documented in [the diagnosis](docs/BENCHY_ARM_DIAGNOSIS.md).

Fifteen exclusively numbered adversarial models are in [examples/stress_15](examples/stress_15/README.md), with a rendered gallery, geometric validation manifest, seven comparison machine profiles and four settings profiles. The reproducible generator is `tools/Examples/generate_stress_15.py`; the full bundle is `examples/stress_15.zip`.


### Graphical Test Lab

Run `python launch_test_suite.py` from the repository directory. Discovery lists tests without running them; **Run all tests** executes them, and **Profile all tests** records mathematical operation calls and timings (slower). Use Results and Operation Profiler for comparisons. Historical version notes are stored under the ignored `updates/` directory. Example-only tools are in `tools/Examples/`.
