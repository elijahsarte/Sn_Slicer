# Upside-down tilted Benchy investigation

Inspected the complete original journal, failure report and replay in `runs/20261030T222734-505591b3`. These original files were not changed. The model was `C:/Users/Elijah/Downloads/benchy upsidedown tilted.stl`, with 12,662 triangles, one connected body, and centered extents approximately 61.447 × 30.777 × 49.863 mm. SHA-256: `2409235558073698c3af082a2822d78926816fd6b41b4b3679e7cd8e3d4db2c0`.

## Where progress stopped

The final diagnostic is `CANCELLED`, at 18,419.563 seconds, rather than a completed job or proof of geometric impossibility. The context is zero-based layer **1** (displayed layer 2), contour **58**, source point **52**, outer instruction scope **1216**. That one scope generated **1,208 instructions**. Their bounding extent was only **0.02163 × 0.13076 × 0.000141 mm**. The final positions were near `(1.700, -0.620, 0.800)` in part coordinates. This explains the appearance of endlessly working on the same part of the inverted roof near the bed.

The run attempted rotary contour following, selected conventional fallback at 541.860 seconds, and subsequently emitted many fallback segments. Recursive subdivision nevertheless retried the original rotary request. It also passed the final tangent unchanged to every midpoint: halving position distance did not halve the requested orientation change. Rotary candidates made large joint changes, collision sweeps rejected them, and the recursion produced tiny conventional children before retrying rotary again. The existing depth limit bounded each branch but permitted thousands of branches. There was no shared source-segment work/time limit.

The renderer compounded the delay by rebuilding every accumulated path on each redraw. The live feed retained an unbounded event history, and the instruction widget retained full event payloads. Those costs increased as the subdivision loop emitted more data.

## Other evidence in this run

- The saved machine has **three operations on X**: translation `(q,0,0)`, rotation about X by `q` degrees, then rotation about Y by `q` degrees. This is a coupled head translation/rotation, with one millimetre of X also commanding two one-degree rotations. It is preserved in `profiles/benchy_logged_machine.json`; no assumption is made that it matches or fails to match the physical printer.
- Decomposition retained one connected field domain after a proposed split produced a 0.000158 mm³ branch. A separate global decomposition issue can therefore affect this model; the run did not actually reach a second chunk.
- TetGen produced 27,367 cells. Six deformation attempts inverted cells; field strength was reduced to `0.015625` before acceptance. That was a large fidelity reduction and was explicitly logged. It was not the location of the five-hour stall.
- The old journal's INFO configuration omitted many solver details. Sequence numbers reach 34,514 while fewer rows were retained. Missing mathematics cannot be reconstructed exactly from that old file; the new full-state file records these evaluations independently of INFO filtering.

## Fix and reproduction

Subdivision now interpolates tangent and normal. A conventional fallback persists for the rest of its contour; the next contour begins a fresh rotary evaluation. One shared work counter and time budget bounds every source segment. Interpolation is checked before expensive collision sweeps, and exhausted budgets stop with a scoped error. No collision check is disabled.

`tools/probe_benchy_progress.py` reconstructs the saved machine, the 1,216-instruction prefix and its deposited occupancy, then requests contour 58's point 52 with the already-selected fallback. Because the old log omitted endpoint field mathematics, the probe uses the last recorded build normal. On this machine the reconstructed move completed in **0.0712 seconds**, with **one instruction**, zero target-point error, and conventional-fallback mode. This verifies the stalled-move correction; it is not a claim that the entire Benchy has completed or that every remaining route is reachable.

```powershell
.\.venv\Scripts\python.exe tools\probe_benchy_progress.py runs\20261030T222734-505591b3 "C:\Users\Elijah\Downloads\benchy upsidedown tilted.stl"
```

For future investigations, `session.fflog` includes original geometry, machine, settings, field data, all constructed instructions, material occupancy, pending source/subsegment targets and every captured evaluation in one file. Save it during slicing with **File → Save full-state log**.

## Zero tangent in the November 3 run

Run `20261103T175648-8edf7404` stopped at layer 28 (zero-based layer 27),
contour 573, after 7,887 instructions. The saved inverse-map events 88381–88384
show a clipped infill line whose endpoints differed by about `8.88e-16` mm
before mapping. Its mapped endpoints differed by about `1.78e-15` mm. The
arrival code normalized this difference before the deposition loop could
reject it as roundoff. Event 88387 recorded the resulting exception.

Clipping now rejects roundoff-sized fill fragments. A separate check at the
planner boundary validates the mapped geometry and chooses the first usable
edge for arrival. If a collapsed span represents meaningful distance or
filament, planning stops with `MAPPED_PATH_COLLAPSE` and records the lengths
and filament involved. Nonfinite geometry and undefined field normals have
specific diagnostics. The `1e-8` mm motion floor comes from the previous
deposition check and stays separate from the printer's configured resolution.

The regression check reconstructed all 5,900 deposited material records and
the last saved printer pose. It reproduced the exact contour 573 and skipped
it without issuing motion. Contours 574–581 then produced 41 additional
instructions. The log for that check is in
`artifacts/benchy-zero-tangent-check/20261103T214258-4be75264/`.

A separate clipping check found the exact `8.88e-16` mm fragment in the saved
field geometry and rejected it at the source. A fresh whole-model run passed
the original stopping layer and reached layer 30 with 9,000 instructions. It
was stopped there after the regression check. A complete Benchy job remains
unverified.
