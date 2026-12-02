# Algorithm revision 2026-11-28.136

## Material registration independent of affine trace sample count

A mathematically certified affine, constant-normal stroke whose complete physical chord exceeds the existing path resolution is not empty merely because *each* FK sampling subinterval is shorter than that resolution. If all individual samples are omitted and the whole chord is resolved, register the single complete chord using the existing sphere and bead primitives. This does not change the motion, extrusion, position tolerance, collision or support checks. Nonaffine motion and unresolved complete chords are not merged by this rule.

The actual v135 journal for run `20261128T040908-b0346fa8` stopped in chunk 2, layer 2, contour 9, source point 25, after instruction 162220. A 1.2066113469978337e-8 mm source movement was sampled in four ~3.0165e-9 mm pieces; all were below the 1e-8 mm material threshold. The normal seam proof correctly rejected the missing bead. The repaired material registration retains that bead and its ordinary seam certificate.

## Preferred upright endpoint travel

For general machine chains, a queued ideal-geometry endpoint that failed a quick travel attempt gets a bounded deeper search before an inferior quick arrival is committed. This includes a proposed remote withdrawal/reorientation/approach path for certified affine translation axes when substantial rotation is required. Candidate station height derives from configured geometry extents and actual endpoint heights; it is not a proof of clearance. Every leg is accepted only by the ordinary swept-motion test with configured joint limits and contact policy. Rejected proposals retain existing alternative endpoint and fallback searches. No fixed model or axis names determine the chosen posture.

## Viewport solid wall history and coplanar depth priority

The live and replay viewport retains solid external-wall beads, including old history; older interior and transition strokes retain their compact line representation. Actual role and mode labels are unchanged. VTK's relative polygon and line offsets establish consistent role priority for coincident surfaces. This is a display-only operation. Wall retention increases rendering memory, in exchange for preventing older shell geometry from becoming transparent disconnected lines.

## Recorded verification

`tests/Examples/test_recorded_gear_seam_v136.py` restores actual exact chronological instruction and material arrays, verifies the originally failing edge and remainder of the contour, tests the initial upright arrival plus deposition, and regenerates all 27 prepared paths from the completed root for the first three branch layers. Native R-tree test also runs when available. Here the independent exact inclusive AABB index is used because R-tree is unavailable. Preparation data is recorded native output, not a new native deformation/Boolean run. No physical printer or Windows Qt viewport test is claimed.

`tests/test_surface_and_arrival_v136.py` checks history, unchanged colors, role depth offsets, replay and preferred-route ordering with fallback retained. `artifacts/v136/render_depth_probe.py` separately checks actual VTK offscreen rendering of coincident faces across six camera orientations. `artifacts/v136/recorded_viewport_probe.py` checks the actual saved path history.

No edits to `main.ipynb` or `AGENTS.md`. No change to shortcut-slicing rules or physical tolerances. The existing sampled collision checks are retained; this is not continuous-time collision certification.
