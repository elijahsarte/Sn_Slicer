# Sn Slicer 0.3 — November 3, 2026

The application uses a white theme and the name **Sn Slicer**. As of November 6,
the Python package is `sn_slicer`; `launch.py` and `python -m sn_slicer` open
the application. The installed CLI is `sn-slicer`. Existing jobs and replays
remain readable. `Old` was excluded throughout, and the original notebook remains
unchanged. Adaptations still cite notebook cells and source lines in the code.

## Interface and use

- **Settings → Axes** shows a component once, with its rotations/translations
  directly in a motion table. Limits, timing, output letters, geometry, physical
  attachments, previews and advanced JSON remain editable. Shared controls are
  an explicitly labelled option for coupled linkages.
- **Settings → Slicing & diagnostics → Deposition → Smoothing** defaults on.
  The detector measures coherent turning over boundary length, handles dense
  tessellations and closed seams, and consolidates short mode fragments. It
  does not move toolpath vertices. Explicit curved/faceted regions override it.
- **Geometry & routing → Parallel slicing** is optional. Only certified
  independent chunk geometry is prepared in separate processes. A certificate
  records fixed attachments, partition checks and numerical tolerances before
  dispatch. The pure preparation function reads geometry/settings, not machine
  history. Results are consumed in the original order; machine poses, travel,
  extrusion and deposited-material collision checks remain sequential. This is
  an algorithmic dependency argument, not continuous-collision certification or
  a promise of identical floating-point results across library versions.
- **Slicing → Analyze independent chunks for testing** lets you select and
  highlight eligible extracted chunks. **Custom region test** additionally
  selects a half-space using a plane point and normal. It is useful when an
  automatic decomposition cannot be certified. The other half is treated as
  known prerequisite geometry. Its surface and solid interior participate in
  collision checks. Tests cannot be exported as printer jobs.
- **View → Toolpath display** separates walls, solid skins, sparse infill and
  travel. Travel defaults hidden. Field wireframes are removed when deposition
  begins unless explicitly retained. Completed path batches, history caches,
  forward-kinematics caches and section caches have bounded sizes.

## Storage

`session.fflog` version 2 is still one self-contained SQLite file. MessagePack
records reference shared field structures, strings, event descriptions and
contexts. Exact byte deltas encode repeated numerical records, with a full
checkpoint at least every 32 records in a chain. This is lossless language and
delta encoding, not an archive around the file. Float64 values and signed zero
are retained. Large arrays remain content-addressed and are stored once.

Instruction payloads are no longer duplicated in the event, visual event and
instruction table. The default text journal contains summaries; the full-state
file retains the captured calculations. Select **Text log detail → full** for
the old verbose text journal. Disabling full-state capture automatically keeps
full text records so a summary does not become the only diagnostic record.
Replay export reads the full-state file when present.

**File → Compact an existing log** writes a new compact copy and leaves the
original untouched. Legacy logs remain readable. The converter streams records
and arrays, checks row counts and database integrity, and publishes the copy
only after successful verification. CLI equivalent:

```powershell
.\.venv\Scripts\python.exe tools\compact_log.py old.fflog compact.fflog
```

The first 12,000 solver records from the November 2 Benchy log had 7,323,527 bytes
of already-compressed legacy payloads. The new **entire sample database** was
2,420,736 bytes: **67.0% smaller**, including its tables and indices. Sampled
records reconstructed exactly. This is a sample measurement, not a claimed
size for an unperformed conversion of the entire 1.84 GB log. Temporary sample
databases were removed; `artifacts/log-size-comparison.json` retains the result.

Native `.ffjob` version 2 also uses a column and symbol dictionary. G-code
commands remain explicit and unchanged in convention. The job reader supports
both versions.

## Performance and checks

The exact solver applies only after recognizing the standard XYZ head and
Rx/Ry/Rz bed transform topology. It enumerates both Euler branches and legal
windings, verifies limits/fidelity and still passes interpolation and collision
checks. Custom mathematical chains continue to use bounded numerical IK.

For **24 identical recorded Benchy targets**, numerical IK took 2.281 seconds;
the exact solver took 0.180 seconds (**12.7× faster for that solver benchmark**).
Maximum position errors were approximately 2.77e-11 and 7.51e-15 mm respectively.
This is not a whole-slice speedup claim. The benchmark can be repeated with
`tools/measure_ik.py`; results are in `artifacts/kinematics-performance.json`.

Tests cover serial/parallel equality on a supported chunk fixture, rejection of
unproven/external dependencies, custom plane partitions, virtual substrates,
blocked test exports, dense/noisy/shifted contours, facets, exact/custom IK,
rotary winding, geometric mapping and collision routing, CAD import, small
screen dialogs, virtual history, bounded render caches, binary/delta random
access, legacy log conversion, full snapshots, replay, storage failures and
compact instruction round trips.

Native screenshots: `artifacts/sn-slicer-desktop.png`,
`artifacts/sn-slicer-axes.png`, and `artifacts/sn-slicer-settings-small.png`.
The settings screenshot uses an 800×560 available screen; OK/Cancel stay outside
the scrolling content.

## Benchy status

See [the detailed investigation](BENCHY_DIAGNOSIS.md). The original November 2
run was incomplete, not evidence that the whole model had been sliced correctly.
The grid was largely skin/infill plus lingering diagnostic overlays. Mixed
rotary/conventional fragments on its two curved base walls were a real strategy
bug and have a regression fix.

Automatic cuts of this model can produce an invalid partition or unresolved
boundary edges. The current checks retain a connected domain or reject an
unproven independent test rather than certifying those cuts. A complete printer
job for this Benchy is **not yet validated**. The custom plane test at z=25 mm
successfully bypassed the lower half, built its rotation field, and planned
3,214 instructions in a 120-second bounded check; it stopped at the validation
budget, not on a claim of completion. That result is retained in
`artifacts/benchy-top25-check.json`.

Notebook SHA-256:
`7ed44af6bc1d840d6f0b526212c3e62f1663e38813a8073a619746298a01ce53`.
