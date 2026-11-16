# Geometry and planning model

## Frames and joints

`T_world_component(q) = T_world_parent(q) T_origin Π_axis Π_operation T_operation(q_axis)`.

A line rotation is `T(o) R(normalize(v), θ(q)) T(-o)`. All output is in joint coordinates; Cartesian coordinates of a part point are transformed by the actual moving bed frame. The TCP is `T_world_tool(q) p_tcp`. Reachability requires TCP position and the transformed build normal to meet configured tolerances. A curved XY contour additionally aligns its tangent, projected into the local build plane, with a tool-local direction perpendicular to tool-up (local Y for the default Z-up tool). This gives rotating-bed polar-like contour following without assuming a hardcoded printer topology.

The body displacement `d=TCP-target+L*tool_up` defines above/below and angle;
actual TCP error defines the third geometric quantity and can reach zero.
Feasible candidates are sorted by `(max(0,-d_z), atan2(||d_xy||,max(d_z,0)),
||TCP-target||, time_or_transform_count, transform_count)`. Fidelity tolerances
are hard constraints, with no leading fidelity bins. Only numerical zeros
(1e-9 mm / 1e-10 rad) are identified. Held-wrist poses compete with bed
alternatives. An attained zero geometric lower bound permits early acceptance;
nonideal alternatives from bounded clearance/numerical sources compete in one
order. The search uses deterministic seeds, equivalent turns and lookahead.
See `ALGORITHM_MATHEMATICS.md` for all pipeline equations and limitations.

Joint speeds and acceleration produce per-joint trapezoidal/triangular travel estimates. Simultaneous joints use the maximum joint time; sequential route legs are summed. If relevant speeds are missing, transform count is the route-ranking fallback. A default joint speed is still required for a finite G93 duration and is recorded as an estimate.

## Chunks and local beds

The decomposition starts with connected solids on the real bed. Sections identify expansion beyond the previous supported section. The supporting footprint immediately before that expansion is extruded above the transition, and the previously supported material below it is retained. This handles a wide foot that narrows into a thin stem before expanding again. Only the base-connected portion is eligible as the supported core; disconnected islands above gaps return to the remainder. The core prints before the remaining connected branches.

Shared boundary triangles locate each branch's attachment. Their area-weighted normal and centroid define a local frame, while the actual contact points are retained for curved-substrate constraints. Mesh booleans use Manifold; volume is checked, and meaningful small volumes are retained. Only numerical zero-volume artifacts are discarded with an explicit diagnostic. Splitting recurses to the configured limit.

This is a particular constructive decomposition algorithm, not a general theorem that every printable solid admits the chosen partitions. The result is an ordered dependency tree. Complex topology can require a different tree, which the present search does not exhaustively enumerate.

## Rotation field

The source is `main.ipynb`; exact locations are in `NOTEBOOK_PROVENANCE.md` and source comments.

1. TetGen creates tetrahedra. Their total volume must agree with the input solid; cavity filling is rejected.
2. Shared faces produce a weighted adjacency graph. Dijkstra paths lead to supporting cells.
3. Overhang cells receive rotation-vector targets oriented toward the support-path build direction.
4. Solve `min Σ w_i ||r_i-r*_i||² + λ Σ_(i,j) ||r_i-r_j||²` using a sparse Laplacian system.
5. With `N = I₄ - ¼11ᵀ`, solve `min_Q Σ_c ||NQ_c - R_c NP_c||²` by sparse least squares. Supporting vertices are constrained. Graph-like curved contacts can be flattened in the deformed domain.
6. Reject inverted or collapsed tetrahedra. Reduce field strength when necessary, recording the fidelity change; fail if no valid domain results.
7. Slice the deformed surface using the selected conventional engine.
8. Locate each deposition point in its deformed tetrahedron. Signed barycentric coordinates interpolate the original coordinates. Exterior points cause failure, never silent deletion.
9. For inverse Jacobian `J`, form cell normals using `normalize(J⁻ᵀ ẑ)`. Volume-weighted shared-vertex normals and barycentric orientation interpolation follow the notebook's shared-vertex orientation approach, avoiding jumps across tetrahedral faces. Both raw gradient normals and interpolated orientations are logged. Scale extrusion by `det(J)` in the notebook's volume-compensation convention. Check midpoint chord error and subdivide inverse paths.

The geometry map is piecewise affine by tetrahedron; the orientation field is continuously interpolated and normalized. The subsequent machine planner checks attainable normal/tangent fidelity and firmware interpolation, interpolating normals during subdivision. Mathematical logging records field targets, neighbors, deformed vertices, tetrahedra, inverse Jacobians and point coordinates when enabled.

## Motion and collision

Each instruction is evaluated against current deposited material. Machine components use conservative oriented boxes for mutual collision. Material collision uses analytic primitive distances, a conservative stepped cone and bounding boxes for custom meshes. Deposited line segments are covered by spheres whose radii include bead width, layer thickness and sample spacing; a spatial index accelerates queries. Only the immediate nozzle/material contact region is exempt. The arm/hotend and distant material are not exempt.

Travel candidates include direct travel, two lift heights along both tool-up and bed-normal, and parked reorientation. Lifting along bed-normal matters when a vertically raised head would move toward the tilted bed. If these fail, a deterministic bounded bidirectional configuration-space search (RRT-Connect) searches alternate travel waypoints. Collision-checked shortcuts reduce route length without changing endpoint quality. Every selected leg is sampled in joint and Cartesian displacement. Extrusion checks part-space deviation of intermediate firmware joint interpolation, adding subdivisions as necessary. No collision option disables these checks; the environment visibility toggle affects rendering only.

These are sampled checks, not a continuous swept-volume proof. The general expression language has no global derivative bound. Arbitrarily oscillatory transforms therefore require conservative user-chosen sample spacing and further independent validation.

## Event and replay architecture

The GUI runs on Qt's main thread. A `QThread` performs geometry and planning and sends plain event dictionaries through a queue. VTK objects used by the renderer are updated only on the GUI thread. Camera state is preserved during live actor updates. Pause/cancel is checked at work boundaries and during solver residual evaluations; a native library call already in progress may finish before cancellation takes effect.

Audit events have a schema, run ID, sequence, UTC timestamp, elapsed time, stage, severity, message and nested evaluation context. Optional math and visual payloads are independent. Exceptions retain the traceback and prior event. Journals stream to disk; GUI history is bounded. A crash hook also enables Python `faulthandler` for native faults.

Replay archives embed the model, original machine/settings and events. Seeking reconstructs the visual state from the event sequence. Data is JSON and non-pickle NumPy with archive size/schema checks. Complete programs are written only after all required path instructions succeed; cancellation/failure can still yield a partial diagnostic replay.

## State snapshots and resource limits (0.2)

`session.snlog` is a single SQLite file. Tables hold metadata, compressed events, named numerical state, ordered instructions, bead-occupancy updates and deduplicated arrays. State capture is independent of JSONL severity. It retains candidate rejection, inverse mapping, interpolation error, collision samples and optional internal solver residuals. A source-segment target is saved before its solve; each recursive subsegment records its own target/depth/budget. A selected instruction and its material update share the audit lock so explicit backups cannot split those two updates. Failure retains the pending target and scoped traceback. Meshes and field arrays are saved without pickle. SQLite backup produces a coherent one-file save, including unexportable partial work.

The GUI uses a temporary disk spool with integer offsets/timestamps rather than an unbounded queue or list of event dictionaries. Qt's abstract table model creates visible rows and keeps a bounded payload cache. The renderer appends to fixed-size batches, leaves completed batches unchanged, and evicts old batches at the configured display limit. Joint frames update once per rendered frame. Replay seeks and live drains process bounded time slices. The full plan and collision occupancy stay intact when old visual batches are unloaded.

Subdivision shares one work counter and deadline across a source segment. Normal and tangent interpolation both approach the endpoint as the segment is halved. A selected conventional fallback persists through the rest of the coherent contour, preventing a rotary retry on each child. Re-evaluation starts afresh at the next contour. Budget exhaustion is a diagnostic, never permission to omit geometry.

Dialog bodies scroll while their buttons remain pinned. Window sizes use the active screen's logical-pixel work area, including taskbar exclusion. Main panels are docks; narrow layouts collapse the summary and move evaluations below the viewport.
