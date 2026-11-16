# Chunk finding, classification, and instruction reuse

Names in the first column identify individual elements for future changes.
Layers in logs and reports are zero based. Distances are millimetres,
angles are degrees, and volume tolerances are cubic millimetres.

| Element | Exact current operation | Code and controls |
| --- | --- | --- |
| Connected bodies | Split the source into connected surface bodies, ordered by minimum Z. Reject a body whose minimum Z exceeds the source minimum Z by more than one layer height. | chunks.decompose, layer_height |
| Build-plane support transition | Intersect the local mesh at every deposition layer plane. The next section may extend beyond the preceding section buffered by delta_z*tan(max_overhang)+1e-5. Excess area above line_width² establishes the first transition. The bed-rooted first layer is treated as supported by the bed. | chunks._support_transition, layer_height, max_overhang, line_width |
| Recursive search bounds | Only attempt another automatic partition when chunking is enabled and depth is below the configured maximum. Unresolved branches remain whole field domains. | chunking, max_chunk_depth, default depth 3 |
| Supported-core construction | Extrude each island of the last supported section from split_height-0.01 through local_max_z+0.01. Version 5+ expands only the internal cutter by min(1e-5,chord_tolerance*1e-3); the source boundary stays fixed. Union these prisms with a lower slab, intersect for the core, subtract for the remainder. Retry the original unexpanded cut if small solids cannot be attached. | chunks.decompose, geometry.polygons, geometry.mesh_from_polygon, solid_boolean.boolean |
| Preliminary partition volume | Require core volume plus remainder volume to match the input within max(0.005*input_volume,1e-4). | chunks.decompose |
| Rooted-core selection | If the proposed core has several bodies, keep the unique body reaching within 1e-4 of the chunk's minimum Z. Move the other bodies to the remainder. Multiple candidate roots retain the whole original branch. | chunks.decompose |
| Attachment retention | A recursive core must retain every incoming attachment point within max(1e-4,chord_tolerance*0.1) of its surface. A failed attachment or stricter partition error above max(1e-4,input_volume*1e-6) retains the unsplit branch. | proximity.surface_contacts, chord_tolerance |
| Small-branch handling | Solids below minimum_chunk_volume are merged back into the core if connected. A disconnected merge retains the original domain. Only artifacts below max(1e-10,input_volume*1e-12) volume are discarded. | minimum_chunk_volume, default 1 |
| Shared attachment faces | Both a branch triangle's center and all three vertices must contact the parent's surface within min(1e-6,chord_tolerance*1e-3) in version 5+. Its outward normal must oppose the nearest parent face normal with dot product below -0.99999. Nonpositive-area faces are excluded. Earlier versions used max(1e-4,chord_tolerance*0.1) without this normal test. | proximity.surface_contacts, chunks.decompose |
| Attachment frame | Average shared-face centers and inward normals with triangle-area weights. Resolve a degenerate average using branch displacement or the largest face. Fit the contact plane with SVD and report maximum planarity error. This face becomes the branch's local bed. | chunks.decompose, math3d.frame, notebook_math.plane_fit |
| Exact partition coordinates | Retain the original part-coordinate branch boundary beside the local-coordinate copy, reducing round-trip errors during later Boolean tests. | Chunk.part_mesh, Chunk.to_part |
| Supported-core staging | Version 6 splits supported conventional cores at layer-aligned heights covering child attachments, rejecting cuts through any attachment span. Positive connected solids and volume conservation are mandatory. Print attached branches after the necessary core stage and before the next stage; preserve actual parent substrates, global infill parity and full-core skin context. | core_staging.stage_supported_cores, Chunk.after, Chunk.skin_context, layer_height |
| Domain eligibility | Independent preparation requires the built-in engine, at least two attached chunks, and at most 64 chunks. Every domain must be finite, closed, and positive-volume. | preparation.certify_chunks, backend |
| Rigid-frame eligibility | Require R.T*R within 1e-8 of identity and determinant at least 0.999999. Local and stored part-coordinate geometry must agree within 1e-8, with identical face indexing. | preparation.certify_chunks |
| Dependency eligibility | Every parent and explicit order dependency must occur before its dependent chunk. Every child must have at least three support points. Transformed points must lie on the declared parent within max(1e-4,chord_tolerance*0.2). Prerequisites include the transitive closure of both parent support and staged branch-completion dependencies. | preparation.certify_chunks, Chunk.parent, Chunk.after |
| Partition conservation and overlap | Require total chunk volume error and pairwise interior overlap at most max(1e-5,abs(source_volume)*1e-6). Contact without volume is allowed. A Boolean failure leaves independence unestablished. | preparation.certify_chunks, solid_boolean.boolean |
| Frame-transition eligibility | At least one parent-child attachment must change the local frame beyond 1e-7. Only chunks participating in such transitions are eligible for independent preparation. | preparation.certify_chunks |
| Immutable-input independence | Field construction, sectioning, walls, fill, and inverse mapping read only the fixed chunk, attachment and settings. Their preparation can run independently and is consumed in chunk order. This test does not establish machine-motion or material-history independence. | preparation.prepare_parallel, parallel_slicing, parallel_workers |
| Curvature evidence | Examine up to seven section heights in each of XY, XZ and YZ orientations, stopping when curvature is found. Classify exterior and hole rings. This is strategy evidence, with finite samples. | preparation.has_curvature |
| Contour classification | Simplify evidence by max(1e-7,chord_tolerance*0.15). A smooth run has at least four same-sign turns between 0.03° and 28°, totalling at least 12°. Turns at least 40° are persistent corners. Closed rings with at least 80% coherent turning and no sharp corner can be smoothed into fully rotary contours. Short mode runs can be merged up to smoothing_length. The original coordinates remain available for deposition. | contours.classify_contour, intent, smoothing, smoothing_length, chord_tolerance |
| Substrate classification | A contact surface is curved when its local Z range exceeds chord_tolerance. Reuse the local support-transition scan to determine whether the chunk requires build reorientation. | preparation.classify_chunk |
| Field selection | Select a rotation field when fields are enabled and either the substrate is curved, or curvature and an unsupported section occur with intent other than faceted. Otherwise use the identity mapping. A curved substrate with fields disabled raises a specific error. | preparation.classify_chunk, field_enabled, intent |
| Independent per-path decisions | After mapping, check actual deposited support, contour intent, rotary tangent following, varying build normals, IK candidates, joint interpolation, collision sweeps, and commanded material support. These checks previously ran again for every layer. | Planner._plan_path, MaterialSupport, Kinematics, CollisionWorld |

## Homogeneity after classification

homogeneity.homogeneous_regions runs after independent-chunk certification
and preparation.classify_chunk. It uses the same local chunk frame,
closed-positive-solid requirement, complete polygon sections, connected
islands, holes, and explicit numerical geometric tolerances.

It examines every interval between consecutive vertex heights, up to a
4096-plane bound. A triangle's projected lateral width is its XY double
area divided by its longest projected edge. Every active side face must
have width at most epsilon, where
epsilon=min(1e-6,chord_tolerance*1e-3,line_width*1e-4).
Neighbouring intervals are combined only when their sections retain the
same island and hole topology, mutually cover each other after buffering,
and have boundary Hausdorff distance at most 4*epsilon.

The completed interval must also contain every full projected side edge
within the reference boundary's 3*epsilon buffer. The triangle-width
bound covers the rest of each projected side triangle. Interior horizontal
faces must pass the same boundary-strip test, excluding shelves or hole
caps inside the region. This permits numerical artifacts from exact chunk
Booleans while recording a maximum section-boundary tolerance, ordinarily
0.000004 mm. A taper, changing hole, shelf, or branch beyond that tolerance
ends the region.

Boundary layers, a partial-height final layer, nonidentity fields, and
ambiguous geometry use ordinary planning. Sparse infill also excludes
the configured skin depth at each end of a homogeneous region.

For the original paused Stress 01 core, the reported regions were Z 0–4 mm,
Z 4–58 mm, and the square section at Z 58–60.5 mm. Version 6 stages that
core at Z 18.4, 30.4 and 42.4 mm before homogeneity analysis. Each stage
is analyzed in its own local frame, with the same complete-section test.

## Printer instruction cycle

instruction_shortcuts.InstructionShortcuts first plans two layers inside
an eligible interval. Two layers preserve alternating infill directions.
It plans a collision-checked closing travel so the cycle ends at its
initial joint state translated upward by two layer heights.

Before copying, the certificate verifies all of the following.

1. The configured chain has the recognized Cartesian or Cartesian plus
   spherical-wrist topology. The root frame is the part frame and the bed
   has no pitch or roll. Adding a fixed offset to Z translates the tool
   geometry and part-space commands by the same amount.
2. Complete mathematical sections normal to the chunk's local build axis
   agree within the recorded homogeneity tolerance. Canonical per-layer
   ordering makes geometry, roles, thickness, widths, volume scale and
   identity inverse mapping functions of the section, fixed settings and
   infill parity. The iterator jumps over copied layers; it does not construct
   and compare their paths. Explicit spatial intent overrides prevent reuse.
3. The complete range of translated joint coordinates stays within limits.
   The cycle includes any necessary closing travel and retraction state.
4. A single template verification contains the preceding translated cycle
   and adds the current cycle's material in command order. Every template
   sweep must be clear, and every extrusion must have direct contact.
   Collision clearance is tightened by 1e-6 mm and support tolerance is
   reduced by 1e-6 mm for the proof.
5. Swept component envelopes separate all older cycles and the fixed
   printed prefix by height. Moving and fixed machine components must stay
   separated throughout the full repeated height interval. If these
   bounds cannot establish separation, ordinary planning continues.
   Copied material must also remain below or above each fixed non-bed component.

After certification, vectorized Z translations copy joint commands, material
amounts and timings. A compact instruction_cycle record retains the source
and repetition count. Accepted collision spheres and support boxes are
translated and indexed in bulk for later nonhomogeneous planning. There is
no per-copy instruction logger, timing calculation, geometric deposition,
IK, route search, collision sweep or material-contact validation.
The live and replay view advance at chunk_complete, which installs the whole
chunk's paths together; template and copied moves are not individually animated.
Physical output still contains every required machine command.

This inherits the application's sampled collision resolution. It is not
a continuous physical-machine certification. Custom kinematics, bed tilt,
variable fields, unsupported cycle seams, or interval obstacles may prevent
instruction reuse even when the geometry is homogeneous. The report records
the reason through shortcut_declined. instruction_shortcut records an
accepted proof. Completed programs report shortcut_layers and
shortcut_instructions.
