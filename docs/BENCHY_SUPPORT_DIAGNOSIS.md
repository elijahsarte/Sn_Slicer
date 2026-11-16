# Benchy support investigation

The inspected source run is `runs/20261104T233319-b2a5455f/session.fflog`. Its associated program is `sliced_models/benchy upsidedown tilted-20261104T233319-b2a5455f.ffjob`, containing 92,824 instructions. The source model hash is `2409235558073698c3af082a2822d78926816fd6b41b4b3679e7cd8e3d4db2c0`.

The old program contains unsupported extrusion. It was incorrectly marked complete.

| Recorded evaluation | Evidence |
| --- | --- |
| Decomposition, events 5–6 | Rejected the proposed split and retained one connected field domain |
| Field optimization | 27,367 cells, initially up to 79.33 degrees of rotation |
| Deformation, events 14–20 | Six rejected deformations, then acceptance at strength 0.015625 |
| Strategy, event 22 | Still described the result as a rotation-field domain |
| Printed A/B joint ranges | Approximately −1.13 to +1.17 degrees |
| Printed C joint range | −360 to approximately +360 degrees |
| Completion, event 960945 | 64,303 rotary-labelled deposition segments, 4,134 fallback decisions, and an exported printer program |

The deformation check tested invertibility and the domain's lower bound. It omitted a check that deformed layers actually had a supported printing order. Motion planning tested reachability, interpolation and collisions, but omitted a deposited-material support test. Rotating a contour around C could therefore be labelled rotary while the overhang still lacked a substrate.

The saved deformed domain first fails the layer-support scan at 8.4 mm. Independent execution of the saved joint/extrusion commands rejects the path spanning one-based instructions 3,647–3,723. The first reported unsupported sample is approximately `(2.824394, 2.759703, 8.793655)` mm in the part frame. That check uses 0.2 mm sampling, the saved 45-degree overhang setting, and the configured maximum 5 mm straight infill bridge. The failing path is a wall.

The original notebook explicitly records `in_air` in cell 2, lines 126–143. Its radial field combines overhang angles and path-to-base gradients, and uses squared residuals inside `least_squares`. The app's previous generalized vector/quadratic calculation changed that objective. Bed-rooted domains now use the notebook radial formulation, and the full-strength deformation receives the notebook's quartic compatibility refinement. Source locations and adaptations are recorded in `NOTEBOOK_PROVENANCE.md` and code comments.

Acceptance additionally requires the deformed support ordering and the support of each actual deposition path. Unsupported paths stop planning and block printer export. When the planner cannot find a valid field or reachable build direction, it reports that limitation and computes a support-location proposal in the original bed orientation. This finite search does not prove that no other support-free route exists.
