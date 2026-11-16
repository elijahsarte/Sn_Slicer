# Original notebook provenance

The original input is **`main.ipynb` in the project root**, SHA-256:

`7ed44af6bc1d840d6f0b526212c3e62f1663e38813a8073a619746298a01ce53`

The notebook file is unchanged. Sn Slicer does not execute notebook cells during
a slice. The latest-run investigation uses isolated numerical probes of the
original methods. Its source locations, scope and results are recorded in
`artifacts/latest-run-20261107T034250-f2086586`. The `Old` directory is excluded
from development, packaging, test discovery and application file access.

All cell numbers below are **zero-based notebook cell indices**. Line numbers are **one-based lines of that cell's source**, not lines in the notebook's JSON serialization. Each reused/adapted implementation also has a source comment at its point of use.

| Application location | Original location | Reuse and changes |
| --- | --- | --- |
| `notebook_math.plane_fit` | Cell 3, lines 1–18, `planeFit` | SVD plane fit; renamed; assertions replaced with validation |
| `notebook_math.tetrahedron_volume` | Cell 15, lines 1–7 | Determinant volume formula; formatting only |
| `notebook_math.barycentric_coordinates` | Cell 15, lines 9–33, `calc_barycentric_coordinates` | Replaced unsigned sub-volumes with a signed affine solve so exterior points are detectable |
| `notebook_math.project_point_onto_plane` | Cell 15, lines 35–39 | Projection function; formatting only |
| `field.RotationField` tetrahedralization | Cell 2, lines 23–31 | TetGen volume conversion with explicit limits and volume verification |
| `field.RotationField` adjacency | Cell 2, lines 52–71 | Weighted cell graph; face hashing replaces repeated neighbor queries |
| `field.RotationField` support directions | Cell 3, lines 20–118 | Shortest paths to supporting cells; generalized from radial scalar gradient to a three-dimensional rotation vector |
| `notebook_field.rotation_vectors` | Cell 2, lines 73–143; cell 3, lines 30–116; cell 4, lines 8–51 and 132–216 | Bed-rooted radial field uses exposed tetrahedral faces, paths to the base, steep-overhang compensation, and the notebook's quartic objective. Resolves degenerate directions explicitly and consistently orients the fitted gradient. Applies every requested smoothing iteration |
| `field.RotationField` attachment smoothing | Cell 4, lines 111–216, `optimize_rotations` | Curved chunk attachments retain the generalized vector field and quadratic smoothing system |
| `field.RotationField` deformation | Cell 7, lines 1–114, `calculate_deformation` | Centering matrix and rotation compatibility objective; sparse linear LSQR; supporting vertices fixed; cell inversions rejected |
| `notebook_field.refine_deformation` | Cell 7, lines 42–88 | Refines the full-strength candidate using the original squared Frobenius residual and sparse Jacobian. Exact attachment constraints and subsequent inversion/support checks are additional requirements. Reduced-strength candidates use the linear compatibility solve and must pass the same support checks |
| `field.RotationField.map_point` | Cell 17, lines 168–222 | Locate deformed tetrahedron and inverse-map barycentrically; no silent nearest-cell extrapolation or dropped deposition points |
| `field.RotationField` orientation interpolation | Cell 17, lines 19–58 and 219–220 | Shared-vertex averaging and barycentric interpolation; volume-weighted normals replace scalar rotations to avoid discontinuous orientation at cell boundaries |
| `field.RotationField.map_path` | Cell 17, lines 110–137 and 259–288 | Segment subdivision; geometric inverse-map chord error adds subdivision |
| `planner.Planner.run` extrusion | Cell 17, lines 60–72 and 246–251 | Jacobian volume-ratio compensation for inverse-deformed extrusion |
| `export.gcode` | Cell 18, lines 8–73 | Absolute joint coordinates, relative extrusion and inverse-time feed; generic configured joints replace the hardcoded polar conversion at lines 34–52 |
| `export.gcode` feed formula | Cell 17, lines 118–123 | `F = 60 / segment_seconds` |
| `chunks.decompose` attachment fit | Calls `plane_fit` above | Shared supporting surface becomes the chunk's local frame |

The original notebook's Colab setup, pickle/base64 state loading, visualization globals, manual Cura handoff, automatic priming, discarded negative-Z points and skipped unmapped extrusion moves are not used. This application makes the deform → conventional slice → inverse-deform pipeline executable through either its Python conventional engine or external PrusaSlicer/CuraEngine adapters.

This provenance records technical origin, not a claim of ownership or a new license for the supplied notebook. Review the original notebook's licensing before redistributing derivative code.
