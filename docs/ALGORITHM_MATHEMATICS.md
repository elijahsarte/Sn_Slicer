# Sn Slicer: mathematics, decisions, and what they establish

Source audit: 2026-11-14. This describes the production pipeline, including
the distinction between a proposed layer field and a verified machine motion.
Research scripts under `artifacts` are not the production algorithm.
Distances are mm, volumes mm³, joint angles degrees, and rotation-vector
calculations radians. Notebook cell numbers are zero based and cell source
lines one based; see [NOTEBOOK_PROVENANCE.md](NOTEBOOK_PROVENANCE.md).

## 1. The three geometric objectives

Let `q` denote all configured joints, `p` a target in part coordinates,
`B(q)` the world-from-part/bed transform, `N(q)` the world-from-tool transform,
`c` the configured tool-centre-point (TCP), and `u0` tool-up. Then

\[
 x(q)=N(q)[c,1]^T,\qquad y(q)=B(q)[p,1]^T,\qquad
 u(q)=R_N(q)u_0,\qquad e=x-y.
\]

Here and below homogeneous points are reduced to their three Cartesian
coordinates after multiplication. `x` is the **tip**, not the arm centre.
Tip accuracy is `||e||`; a deposited target ideally has `e=0`.

The physically useful direction from the deposition site toward the nozzle
body is `d=e+L u`, with `L>0`. The implementation historically chooses
`L=max(tool.geometry.height,tool.geometry.size[2],1)`; that is a reference
length, not an actual tip-to-target gap. The intended ordering is

\[
 H=\max(0,-d_z),\qquad
 A=\operatorname{atan2}(\sqrt{d_x^2+d_y^2},\max(d_z,0)),\qquad
 D=\|x-y\|,
\]

followed **only for geometrically equivalent solutions** by motion time or
transformation count. `A` is in `[0,π/2]`: above and vertical gives zero;
horizontal gives 90°; the separate `H` penalizes being below. This convention
does not depend on the XY quadrant. At exactly zero body displacement the
angle is defined as zero. A zero tip displacement alone has no direction,
which is why its vector cannot also measure whether the nozzle is upright.

These are lexicographic objectives, not a weighted sum: a faster motion must
not buy a worse nozzle position/direction. Machine limits, geometric fidelity,
material support, and collision avoidance restrict the feasible set first.
Satisfying an orientation tolerance is a constraint, not permission to prefer
a sideways head because it has a fractionally smaller numerical normal error.

**Audit finding before correction:** revision 2026-11-13.13 used
`(round(fidelity/tolerance,1),round(H,3),round(A,4),round(||d||,3),time)`.
It therefore put fidelity bins first, used body-reference distance instead of
tip error, and allowed candidate groups to terminate before comparing all
geometric alternatives. `||d||≈L` for every accurately deposited point; it
cannot be interpreted as zero tip-to-target distance.

For an exact side-build normal `n=(1,0,0)`, both of these can satisfy deposition
orientation: (a) hold the bed and rotate the head until `u=(1,0,0)`; (b) rotate
the bed by `R_y(-90°)` so `R_B n=(0,0,1)` and keep `u=(0,0,1)`. They have
equal zero tip error, but body angle 90° versus zero. Alternative (b) wins if
its complete motion passes collision and support checks. A 42.5° normal uses
the corresponding continuous rotation, not a rounded quarter turn.

## 2. Input coordinates and rigid transforms

`geometry.load_document` scales input coordinates by the requested scale,
centres XY when requested, and translates the lowest Z to the bed. The
stored source transform permits comparison in the same coordinates. Surface
triangles retain the original shape apart from these rigid/uniform-scale
operations and explicitly reported repairs.

For a translation `t`, `T(t)=[I,t;0,1]`. Rotation about unit axis `a` by `θ`
uses Rodrigues' formula

\[
R=I+\sin\theta[a]_\times+(1-\cos\theta)[a]_\times^2.
\]

Rotation about a line through `o` is `T(o) R T(-o)`. Component transforms are

\[
 T_k(q)=T_{parent(k)}(q)T_{origin,k}
          \prod_{axes\ on\ k}\prod_{operations}T_{operation}(q_i).
\]

Order matters: `Rx Ry Rz` is generally different from `Rz Ry Rx`. Transform
expressions are the configured functions of `q`; arbitrary custom chains
are not assumed equivalent to the recognized Cartesian machines.

A chunk frame `F=[a,b,n,o]` is orthonormal. The helper direction is chosen
away from parallel to `n`; `a=unit(helper×n)`, `b=n×a`. Local geometry is
`F⁻¹ p`; planned points and normals return using `F p` and `R_F n`.

## 3. Sections, unsupported regions, and independent chunks

`geometry.section` intersects triangles with a plane. Nested closed rings
form filled polygons under even/odd containment, retaining holes and islands.
For horizontal sections `S_k` separated by `Δz`, the permitted overhang
extension at angle `β` is the Minkowski buffer

\[
 \widehat S_{k-1}=S_{k-1}\oplus disk(\Delta z\tan\beta+10^{-5}).
\]

`chunks._support_transition` identifies expansion where
`area(S_k \ \widehat S_(k-1)) > line_width²`. The root's initial section
rests on the bed. This is a constructive partition heuristic, not a proof
that every possible printable decomposition has been considered.

The last supported footprint is extruded above that transition and united
with the lower slab. If `M` is the current solid and `C` this cutter, proposed
core and remainder are `M∩C` and `M\C`. Only the unique base-connected core
is retained. Disconnected upper islands return to the remainder. Every
incoming attachment must remain on its supporting surface; disconnected
small branches are not silently discarded. Manifold computes solid Booleans.
The preliminary volume tolerance is `max(.005 V,1e-4)`; final partition
and independence checks use the stricter documented tolerances.

Shared branch-parent triangles must have contacting centres and vertices,
and opposing normals (`n_branch·n_parent < -.99999`). Their area-weighted
centroid and inward normal are

\[
 o={\sum_f A_f c_f\over\sum_f A_f},\qquad
 n=unit\left(-\sum_f A_f n_f\right).
\]

For plane fitting, centre contact points, form `C=Σ(p_i-o)(p_i-o)^T`, and
take the eigenvector/singular vector with the smallest singular value. The
maximum absolute signed distance is the reported planarity error. This
adapts notebook cell 3 lines 1–18 through `notebook_math.plane_fit`.

`core_staging` partitions conventional cores at layer-aligned heights around
branch attachments. A cut may not cross an attachment span. The dependency
graph includes both physical parent support and explicit `after` constraints:
print enough core, its attached branches, then the next core stage. Paths
retain the full core's skin context and global alternating infill parity.

Independent preparation certifies closed positive solids, rigid frame
orthogonality (`||RᵀR-I||≤1e-8`, determinant at least .999999), attachments,
dependency order, conservation, and pairwise interior overlap. Volume and
overlap tolerances are `max(1e-5,1e-6 |V_source|)`. Independence here permits
parallel **geometry preparation**, not independent collision/material history.

## 4. Contour classification and choosing a field

At successive polyline vertices, the signed turn is
`atan2(cross2(edge_before,edge_after),dot(edge_before,edge_after))`.
Classification simplifies evidence within a fraction of chord tolerance;
it identifies persistent corners (at least 40°) and smooth same-sign turn
runs (at least four turns of .03–28°, totalling at least 12°). An 80%
coherent closed turn without sharp corners can be rotary. Smoothing may
merge short mode runs within `smoothing_length`; original coordinates remain
available. These finite tests classify intended motion, not solid equivalence.

`preparation.classify_chunk` chooses identity versus rotation-field mapping
using curvature, unsupported sections, curved substrate, field enablement,
and faceted/automatic intent. A curved attachment cannot just be treated as
a flat bed when fields are disabled. Field direction describes the local
**build/deposition normal**, not necessarily the exterior surface normal.

## 5. Tetrahedra and support graphs

For original tetrahedron vertices `P0..P3`, let
`E_P=[P1-P0,P2-P0,P3-P0]`. Its volume is `|det E_P|/6` (notebook cell 15
lines 1–7). Tetrahedral volume must match source volume within
`max(1e-4 V,1e-5)`; filled cavities are rejected. Native meshing runs in an
isolated bounded process. A meshing failure is a geometry failure.

Cell centres are `c_i=ΣP_ik/4`. The generalized field connects cells sharing
a triangular face, weighting graph edges by `||c_i-c_j||`. Dijkstra finds
shortest support paths from attachment cells. The radial notebook adaptation
uses **point-neighbour** paths, edge-neighbour gradient fits, and two-ring
point-neighbour initial smoothing; these graphs have different roles.
Unreachable cells are an explicit disconnected-field error.

## 6. Generalized rotation-vector field

For a support-path ancestor `a(i)`, a proposed build direction is
`v_i=unit(c_i-c_a(i))`. Downward exposed normals establish overhang when
`n_surface,z < -sin β`; re-entrant attachment domains also get targets.
The shortest rotation carrying `v_i` toward world/local Z has

\[
 a_i={v_i\times\hat z\over\|v_i\times\hat z\|},\quad
 \theta_i=\operatorname{atan2}(\|v_i\times\hat z\|,v_{i,z}),\quad
 r_i^*=a_i\min(\theta_i,\theta_{max}).
\]

At `v=-Z`, the cross product is zero but the rotation is π about X; at
`v=+Z` it is zero. Support seeds have target zero and weight 100; ordinary
unconstrained cells weight .05, overhang targets 1, re-entrant targets 10.
For graph Laplacian `L_g` and diagonal weights `W`, solve

\[
 \min_r\sum_i w_i\|r_i-r_i^*\|^2+
             \lambda\sum_{(i,j)}\|r_i-r_j\|^2,
 \qquad (W+\lambda L_g)r=Wr^*.
\]

Each vector component uses the sparse solve. Configured field multiplication
and the angle cap then apply. Rotation matrices are `exp([r_i]×)`.

## 7. Radial notebook field: a different, quartic objective

This adaptation is in `notebook_field.py`, attributed there to notebook
cells 2, 3, and 4. Let `ρ_i=unit((c_ix,c_iy,0))` and tangential axis
`a_i=(-ρ_iy,ρ_ix,0)` (X on the radial singularity). Exposed tetrahedron
faces provide outward normals; the most downward face supplies
`φ_i=acos(n_iz)`. Overhang requires `φ_i>π/2+β`.

Fit a plane to neighboring `(x,y,support_distance)` values, orient its
normal consistently, and project its XY direction onto `ρ_i` to obtain
signed gradient `g_i`. Degenerate neighborhoods use the support-root
direction. Apply the configured two-ring averaging iterations. A cell is
"in air" when the maximum centre Z on its support path exceeds its own Z
by more than a layer height. Its target magnitude is

\[
 m_i=|\pi/2+\beta-\phi_i|+
          2(\pi-\phi_i)\,1_{in\ air},\qquad
 t_i=clip(m_i g_i\,multiplier,-\theta_{max},\theta_{max}).
\]

Crucially the notebook supplies **squared residuals** to a least-squares
solver, so this branch minimizes

\[
 \sum_{(i,j)}\lambda^2(s_i-s_j)^4+
 \sum_{selected\ i}(s_i-t_i)^4,
 \qquad r_i=a_i s_i.
\]

It is not the quadratic system in section 6. Sparse Jacobian entries for
residual `λ(s_i-s_j)²` are `±2λ(s_i-s_j)`; target entries are `2(s_i-t_i)`.
Both branches propose a field; neither by itself chooses safe machine joints.

## 8. Deformation into a conventional slicing domain

Let `N4=I4-11ᵀ/4`. For each cell, centre its 4×3 vertex matrix and fit
new vertices `Q` to its rotated original shape:

\[
 \min_Q\sum_c\|N_4Q_c-(N_4P_c)R_c^T\|_F^2.
\]

This adapts notebook cell 7 lines 1–114. Exact supporting vertices are
eliminated from the sparse least-squares unknowns, not merely given a weak
penalty. Curved graph-like attachments can be flattened to Z=0 in the
temporary domain while original curved coordinates are retained for inverse
mapping. A cell whose four fixed vertices collapse is rejected before solving.
The full-strength notebook refinement instead minimizes the **fourth power**
of each Frobenius residual, matching cell 7 lines 42–88.

Additional production candidate: volume-weighted deformation-gradient energy

\[
 F_c=E_Q E_P^{-1},\qquad
 \min_Q\sum_c {|\det E_P|\over6}\|F_c-R_c\|_F^2.
\]

`deformation.py` assembles linear tetrahedral shape gradients for this solve.
Localized SLSQP repair minimizes `0.5 ||δ/movement_limit||²` subject to
each incident cell determinant ratio at least .051 and fixed contacts
unchanged; determinant derivatives are cofactors. Candidate inspection
requires finite coordinates and every ratio `det(E_Q)/det(E_P)>.05`.
Strength reductions and alternative geodesic proposals are bounded and
logged, followed by the same tests. Positive local determinants alone do
not prove global non-overlap, valid support, or machine reachability.

The geodesic alternative uses a shortest-path distance scalar from actual
attachment vertices; nonzero curved boundary heights are Dirichlet values,
not silently reset to zero. Optional graph smoothing fixes those values.
Its per-cell scalar gradient supplies a build direction; transverse
coordinates use the weighted gradient solve. It still needs all checks.

## 9. Conventional walls, skin, infill, and gaps

Layers have commanded top `z_k=min(z_min+(k+1)h,z_max-1e-6)` and actual
thickness `h_k=min(h,z_max-(z_min+kh))`. Identity domains normally sample
their mid-plane; field domains use top-plane sections. These are distinct
from the physical inverse-mapped standoff.

For section polygon `S`, wall centre `j` is the boundary of
`S⊖disk(w(j+1/2))`, implemented with mitred offsets. The modern fill
interior is `S⊖disk(w(walls-.05))`, giving slight perimeter bonding overlap.
Top/bottom skins and exposed terraces use density 1. Other fill uses `f`:
row spacing `w/f`, alternating X/Y by global layer parity. For `f=1`,
`rows=ceil(section_span/w)` and `spacing=section_span/rows≤w`; row centres
are half a spacing from the ends. Thus full infill means adjacent deposited
beads, not one solid polygon instruction. Rows are clipped to the full
polygon, including its holes, and ordered by nearby starts.

Gap fill takes intended solid minus union of existing buffered paths,
rasterizes a bounded patch at `min(w/16,chord_tolerance/2)`, and uses a
library medial axis as a **proposal**. For every accepted straight segment
`l`, exact GEOS clearance sets `w_l≤2 distance(l,patch_boundary)` and the
patch must cover the complete segment. Thin or oversized raster problems
are reported, not permission to omit missing material. Variable widths
transport through extrusion and material checks.

## 10. Analytic circle proposals and path interpolation

Circle fitting minimizes `Σ(||p_xy-c||-r)²`. Validation tests vertices AND
the nearest point on every source edge, not just vertices that happen to
lie on the same circle. Closed monotonically turning contours within the
configured tolerance may use analytic arcs. Maximum anchor angle for chord
error `ε` is `2 acos(1-min(ε/r,1))`; a full turn has at least four spans.

For axis `n`, radial start unit vector `a`, signed short span `θ`,
`p(u)=c+r[a cos(uθ)+(n×a)sin(uθ)]`, length `r|θ|`. Intended arcs remain
subject to actual joint-interpolation checks. Ordinary segment resampling
uses `ceil(length/segment_length)` subdivisions; roundoff-length paths below
`1e-8 mm` do not receive material.

## 11. Inverse tetrahedral mapping and normals

For warped point `s`, find candidate tetrahedra by AABB. Signed barycentrics
are `b_tail=E_Q⁻¹(s-Q0)`, `b0=1-Σb_tail`. Accept weights within numerical
containment tolerance; multiple strictly interior cells mean ambiguous
overlap, and no containing cell means outside. No nearest-cell extrapolation
or silent removal of extrusion points is used.

\[
 p=\sum_{k=0}^3 b_k P_k,\qquad
 J={\partial p\over\partial s}=E_P E_Q^{-1},\qquad
 v_{mult}=\det J.
\]

The scalar build coordinate is `φ(p)=s_z`. Its physical gradient is
`g=J⁻ᵀ zhat`, and a cell normal is `unit(g)`. Volume-weighted incident
cell normals form each vertex normal; interpolate them with `b` and normalize.
This continuous orientation adaptation is attributed to notebook cell 17
lines 19–58 and 219–220. It is not identical to the raw piecewise-constant
scalar gradient, so both are retained for diagnosis.

Midpoint inverse-map chord error must stay below chord tolerance. Also
bound height interpolation by `min(.03,.05h)` and physical bead underside
interpolation by a quarter of that bound. Recursive splitting is bounded;
unresolved mapping is a geometry failure. Genuine tiny one-sided spacing
jumps retain separate heights with a zero-length/zero-extrusion transition.

## 12. Physical spacing and extrusion

For point `p`, deposition normal `n`, and preceding scalar level `φ0`,
intersect ray `p-t n` with original tetrahedra. Inside cell `c`,

\[
 t_c={\phi_c(p)-\phi_0\over g_c\cdot n}.
\]

Keep positive intersections with valid signed barycentrics in the connected
in-solid ray interval starting at `p`; do not jump a void. The smallest
eligible hit gives physical height. At an overhang without a hit, local
`h/(g·n)` is only a proposal; bounded geometric gap/first-bed adjustments
still require actual earlier-material contact. Nonpositive spacing fails.

Filament area is `A_f=π(d_filament/2)²`. A conventional source segment
with length `l`, width `w`, and height `h` has `E0=lwh/A_f`. Notebook
inverse-volume compensation multiplies by `det J` (adjacent samples are
averaged by the planner). If executed joint motion has arc length
`l_exec` instead of intended endpoint/arc length `l_source`,

\[
 E_{command}=E_{source}\,{l_{exec}\over l_{source}},\qquad
 w_{actual}={E_{command}A_f\over l_{exec}h_{physical}}.
\]

The accepted command records physical bead height. Material support and
simulation use it; they do not assume every curved bead has nominal height.
Retractions repay their extrusion debt before creating any deposited volume.

## 13. Inverse kinematics and arbitrary angles

Normalize target normal `n`; project tangent into its perpendicular plane:
`t=unit(t_raw-n(n·t_raw))`. For rotary contour following define
`G=[t×n,t,n]`, an SO(3) frame. A recognized XYZ carriage + bed XYZ +
spherical wrist satisfies

\[
 R_{head}=R_{bed}G,\qquad XYZ=R_{bed}p-R_{head}c.
\]

Held-head solutions use `R_bed=R_head Gᵀ`; held-bed solutions compute
the head instead. Without heading constraint, a shortest rotation aligns
the normal while leaving yaw available. Euler representations include both
branches and every legal 360° winding; at gimbal lock the reference retains
a valid family. Limits and local continuation are checked. These are
continuous matrices, **not** a grid of allowed 90° rotations.

The stock six-axis machine has fixed upright head; solve `R_bed n=Z` and,
for rotary paths, `R_bed t=Y`. Arbitrary user chains use bounded SciPy
least squares with residual

\[
 [10(x-y),\ 10(u-R_Bn),\ 4(R_Bt-R_Nt_0),\
 10^{-5}(q-q_{current})/(q_{max}-q_{min})].
\]

Omit the tangent residual for conventional motion. This residual finds
**feasible candidates**; its least-squares norm is not the final geometric
preference. Position and normal/tangent angular errors must each satisfy
the configured tolerances. Seeds include current/home, legal winding
alternatives, quarter-turn exploratory starts, and deterministic random
starts. A finite numerical search is not a global IK impossibility proof.

## 14. Motion duration and route selection

For axis travel `s=|Δq|`, speed `v`, acceleration `a`, setup `τ`,

\[
 T_i=\begin{cases}0&s<10^{-7}\\
 s/v+\tau&\text{no acceleration supplied}\\
 2\sqrt{s/a}+\tau&s<v^2/a\\
 s/v+v/a+\tau&s\ge v^2/a.\end{cases}
\]

Simultaneous axes take `max_i T_i`; sequential route legs sum. Missing
speeds use number of changed axes for ranking and a documented fallback
speed for a finite command duration. A segment's commanded duration is at
least required joint time and deposition time. Inverse-time G-code uses
`F=60/seconds` (notebook cell 17 lines 118–123).

Travel proposals include direct motion, tool-up and bed-normal lifts,
withdrawal/park/reorient/approach, then deterministic bounded bidirectional
RRT-Connect in normalized joint space. Each extension and shortcut needs
collision checking. Route cost may break ties between geometrically equal
arrival poses; it must not move ahead of the geometric objectives.
Contour lookahead tests continuation/windings before starting extrusion.
During a nonprinting reorientation the nozzle is deliberately away from
the target; deposition objectives concern feasible deposition endpoints
and actual depositing motion, not a demand to extrude through that travel.

## 15. Collision mathematics and its precision limit

Two oriented boxes use the separating-axis theorem on 15 candidate axes:
the three axes of each box and nine pairwise cross products. They separate
when projected centre distance exceeds the sum of projected half extents
plus clearance. Joined components and explicit configured exclusions follow
the user's collision model; environment visibility never disables checks.

Deposited tracks have conservative collision-cover spheres spaced along
each segment, radius `sqrt((w/2)²+(h/2)²+(ds/2)²)`. A spatial forest of
KD trees accelerates exact sphere-neighbour queries. Primitive signed
distances (box, cylinder, sphere, conservative stepped cone, or custom-mesh
envelope) test machine versus those spheres in component coordinates.
Only the immediate configured nozzle-tip contact region is exempt; an arm
touching material or the bed is not exempt.

For joint interpolation `q(u)=q0+u(q1-q0)`, sweep count is at least the
ceiling of each joint displacement over its mm/degree resolution and
component-origin Cartesian displacement over mm resolution. Endpoint
collision rejection avoids wasted sweeps. Deposition additionally measures
`B(q(u))⁻¹x(q(u))` against the intended line/arc and interpolated normal.
It subdivides when necessary. These are sampled checks, not a universal
continuous swept-volume proof for arbitrary oscillatory custom expressions.

## 16. Actual material support and bridges

A bead is a planar capsule (segment Minkowski-summed with radius `w/2`
disk), extruded through physical height. With orthonormal tangent/side/up
axes `t,s,n`, body half-length `l/2`, radius `r`, half-height `h/2`, its
exact AABB half extent per coordinate is

\[
 (l/2)|t|+r\sqrt{t^2+s^2}+(h/2)|n|.
\]

For a new sample `p` with normal `n`, underside probe is `b=p-hn`.
Contact means an earlier bead contains some `v` such that
`|(b-v)·n|≤support_tolerance` and
`||(b-v)-n((b-v)·n)||≤h tan β+support_tolerance`, with the prior bead centre
on the allowed lower side. Bed contact also requires the finite bed footprint.
Exact capsule closest points are a fast sufficient test; fallback clips the
body and a 64-sided **inscribed** end-cap prism to the contact slab. Its
radial approximation deficit is `r(1-cos(π/64))`, never an enlarged bead.
Horizontal layers use exact variable-radius line distances with an STRtree.

Path samples are spaced by the support resolution; actual commanded FK
samples are checked again. A short unsupported span can bridge only for
eligible straight fill roles, with **both existing anchors**, arc length
no greater than `max_bridge_span`, and chord at least arc length minus
tolerance. Unsupported walls do not become permitted merely by calling
them bridges. Scaffolding proposals are diagnostics, not source-model paths.

## 17. Homogeneous-section proof and instruction reuse

`homogeneity.py` works in a chunk's primary build frame **after** chunk
classification. With
`ε=min(1e-6,chord_tolerance*1e-3,line_width*1e-4)`, it examines intervals
between mesh vertex heights. For each active side triangle, projected
lateral width is projected XY double area divided by longest projected
edge, bounded by ε. Complete sections must keep all islands/holes,
mutually cover after buffering, and have boundary Hausdorff distance at
most `4ε`. Entire projected side edges must stay in the reference boundary's
`3ε` strip; horizontal interior shelves/caps also get the strip test.
This excludes hidden taper, changing holes, and internal branch changes;
finite representative samples alone would not prove the invariant.

Eligible identity-field interiors repeat by `p↦p+k h Z`. Boundary/partial
layers and varying skin context remain ordinary. Alternating fill generally
needs a **two-layer** template. Canonical path anchors remove arrival-order
dependence. The machine certificate proves: recognized Z-equivariant
kinematics, a closed joint cycle translated by its two-layer height `H`,
joint interval limits for all copies, actual prior-cycle material contact,
sampled collision against previous/current cycle, and swept-envelope
separation from older material/fixed components. Tighter numerical margins
are used for the certificate. It does not extrapolate arbitrary machines.

Once proven, `q_copy=q_template+kH e_Z`, `p_copy=p_template+kH Z`; normals,
filament, and timing are unchanged under that symmetry. Compact recipes
store the template and translation count. Current execution still expands
commands and material occupancy; template certification and that expansion
are real costs. Reuse cannot
legitimately remove a varying-geometry or changing-obstacle constraint.

Revision 2026-11-13.15 also certifies a constant tilted bed. For chunk axis
`a=R_chunk Z`, fixed `R_bed`, and cycle height `H`, the exact symmetry is
`p_k=p+kHa`, `q_k=q+kH(R_bed a,0_rotary)`. It transports compact recipes,
occupancy, and support beads along that same vector. The separating-plane
proof projects onto `a` in part coordinates. Thus a side chunk over a bed
tilted 90° can reuse instructions without rotating its nozzle sideways.
Varying tilted-bed cycles still decline unless their symmetry is proved.

For a straight upright nonrotary move, the recognized local analytic family
can sometimes be pruned before enumeration: TCP lies on tool Z, build normal
is exactly aligned, and the home bed offers no different upright pose. All
remaining upright family members then have the same XYZ endpoint. Changing
Euler representation or head yaw cannot lower that translation time and adds
rotary work. This proof permits the held pose to be tried first; being merely
inside the orientation tolerance does not meet this condition.

### Whole-template affine certificate (revisions .21–.25)

For the recognized independent-wrist machine, straight constant-section
paths can now avoid even ordinary planning of the two template layers.
An actual collision-checked arrival first fixes upright rotations. The
complete template is constructed algebraically and remains speculative
until all of the following proofs succeed. Curved/tangent-following paths,
variable flow/width, fields, or an inconclusive proof retain ordinary planning.

At fixed rotations every component origin has the affine form
`c_j(q)=c_j(q0)+J_j (XYZ-XYZ0)`. Evaluate its constant translation Jacobian
from the proven topology, and bound each component box at template vertices.
Because straight joint interpolation is affine, these endpoint bounds enclose
the **entire** motion. For part-space component envelope `[l_j,u_j]` and
copy translation `v_j=H J_j R_bed a`, all K copies lie in

\[
 [l_j+\min(0,(K-1)v_j),\quad u_j+\max(0,(K-1)v_j)].
\]

Disjoint enclosing boxes prove clearance. Co-translating components keep
the same already-checked relative oriented-box pose. Other machine pairs
must have separated full envelopes. All joint coordinates over the copy
interval must lie within user limits. The nozzle always remains at or above
the cumulative **deposited** front; a nonprinting lift does not create material.
New material collision spheres lie at/below that front, so a component whose
lowest projection exceeds the front by maximum sphere radius plus clearance
cannot collide with them. Existing material uses its actual occupied bounds,
not an ideal parent solid.

The nozzle tip needs a narrower proof because its bounding box touches the
deposition plane. For the actual collision implementation's stepped cone,
let cylinder j have lower height `z_j≥0` and radius `r_j` relative to the
TCP. A material sphere radius `R`, clearance `c`, and centre at/below the
tip can collide only when `z_j≤R+c`; its distance from the TCP is bounded by

\[
 d_j(R)\le r_j+\sqrt{(R+c)^2-z_j^2}.
\]

The difference `d_j(R)-R` is nondecreasing where defined. Thus evaluating
`b=max_j d_j(R_max)-R_max` bounds every earlier radius. Require
`b<contact_allowance` with a tighter margin. This proves precisely the
existing **local tip** contact exception during deposition; no arm or distant
material is exempted. For travel length `L`, the same nearest-endpoint rule
holds continuously if `b+L/2<contact_allowance`. Longer travels receive their
ordinary sampled sweep against the real prefix, a conservative previous
cycle, and chronological current material. Only failing travels are rebuilt
once with checked lift/across/approach legs. Older cycles/fixed prefix must
be axially beyond the cone's reach on future copies. Non-apex or off-axis
TCP configurations do not receive this cone proof.

For support, intersect each **actual prior bead's inscribed capsule prism**
with the incoming slab `|n·(v-p0)|≤contact_tolerance`, keeping the usual
below-centre condition. Vertices of the clipped convex prism are retained
vertices and edge/plane intersections; project their convex hull into the
chunk plane. Union those projected polygons and buffer with the unchanged
overhang/contact allowance (slightly tightened). The finite bed contributes
its own footprint without lateral enlargement. This produces a conservative
entry-contact set `C0`.

Let `L0,L1` be the complete two template layer polylines and `F0,F1` their
inscribed circular bead footprints. For `r=h tan(β)+support_tolerance`, prove

\[
 L_0\subseteq C_0,\qquad
 L_1\subseteq F_0\oplus disk(r),\qquad
 L_0\subseteq F_1\oplus disk(r).
\]

These are full GEOS containment tests, not comparisons of sampled vertices.
They prove direct contact for all points and all repeated layers by induction.
Radii/heights/slab widths use tighter numerical margins and inscribed round
buffers, so the proof does not inflate an actual bead to manufacture support.
Holes, shelves and taper still terminate the earlier geometric homogeneity
proof. Full slabs inside that proven interval may participate from its first
layer; epsilon-offset/partial final layers remain ordinary.

The resulting instruction recipe copies both geometric and joint translations
without per-copy IK, contour construction, support queries or collision sweeps.
Actual numerical material/output data still need to be written. On the real
mushroom profile, four complete blocks each took about 0.6–0.7 seconds to
prepare/install, covering 80 of 85 layers; total terminal execution was about
12 seconds including ordinary boundaries, startup and diagnostic export.
Evidence is retained in `artifacts/golden-principle-20261113`.

## 18. Persistence and recovery invariants

Each accepted path checkpoint binds an instruction prefix, occupied material,
support bead dimensions, chunk/path cursor, settings/machine/source identity,
and prepared-geometry hash. SHA-256 makes changed inputs/cache provenance
detectable; it is not a geometry-equivalence test. SQLite transactions keep
commands/material/state boundaries coherent. Resume restores the committed
prefix and replays its actual material before continuing; it does not treat
an uncommitted half-command as complete. Compact repeated recipes expand
to the same joints/E/timing/physical-height records.

Terminal markers include process identity and job key. A dead terminal is
not assumed a successful run. Preserved diagnostic runs remain separate
from reproduced investigations and final printer exports.

## 19. Independent print reconstruction and fidelity

`simulation.py` executes actual joint commands and E, not source path
annotations. Adaptive FK traces produce deposited material. Physical height
is the recorded standoff when available; width follows
`w=positive_filament_volume/(executed_length*h)`. A flattened capsule with
circular joins is rasterized on a bounded lattice of pitch `δ`; its mesh
is an isosurface. This idealized bead model omits thermal flow, sag, and
elastic deflection. Source geometry is used only for the comparison grid
and reference mask, not to "correct" a badly executed print.

For occupied voxel set `P` and reference `M`,

\[
 IoU={|P\cap M|\over|P\cup M|},\quad
 coverage={|P\cap M|\over|M|},\quad
 excess={|P\setminus M|\over|P|},\quad V_P=|P|\delta^3.
\]

Six-neighbour morphology extracts shells; directed nearest-surface distances
use all resolved shell samples with exact bounded KD-tree queries, yielding
distance quantiles and symmetric maximum diagnostics. GPU morphology is an
optional mathematically identical library operation with CPU fallback; it
does not make unimplemented GPU geometry or IK claims. Grid discretization
sets measurement resolution. A partial prefix is explicitly partial.

## 19a. Sibling-front access and permitted quality loss

For ready siblings on the same parent, let s_i be the next section height in
the chunk's local build chart, h the nominal step, and s_min = min_i s_i.
Only siblings with s_i <= s_min + 0.51 h may advance. Parent and explicit
`after` dependencies must already be complete. Source build coordinates are
used rather than assuming every bent branch shares a world-Z plane.

For each eligible next layer i, privately add its mapped bead occupancy to
the current collision world W, inflated by the existing chord plus position
tolerances. On the next two layers of other siblings, test primary-axis
extrema and intermediate curve samples using exact machine IK. Test endpoint
clearance and a short withdrawal/arrival corridor where rigid topology is
recognized. The advisory lexicographic order is

\[
 (N_{blocked},N_{unresolved},-\min_w \max_{q\in C_w} m(q,W_i),
    \max(0,s_i-s_{min}),\ell_i,id_i).
\]

Here C_w contains tested clear endpoint/corridor poses, m is the capped
component-to-printed-sphere signed clearance after the existing local TCP
exception, and unresolved samples reflect the bounded computation allowance.
This chooses an ordering heuristic, never validates an extrusion. Proposed
plastic is never installed in the real world. Every actual move retains
collision sweeps, source-path fidelity, support checks and volume accounting.
Historical choices are journaled and forced up to the recovery boundary;
only after restoring actual material does dynamic scheduling resume.

Ordinary part-normal tolerance is tried first, including nonideal world
postures. An optional second tier permits a bounded angle delta from the
interpolated source normal (fresh default 12 degrees). All sampled normals
of the executed joint motion must satisfy the active limit. A separate
explicit user override raises it. This differs from world nozzle tilt:
an upside-down world posture may have zero part-normal error. For a degraded
normal the proposed bead height is h' = h/cos(delta), limited to 3h, filament
volume remains V, and its width is V/(arc_length*h'). Reassess actual contact;
there is no support/collision waiver. A clearer above-limit endpoint can
diagnose QUALITY_LIMIT without proving its travel or deposition feasible.

At a fixed relative deposition frame G, R_head = R_bed G. Common world
rotations leave G unchanged, so they cannot remove a collision between the
arm and bed/part at that exact relative frame. They can change world-fixed
obstacles and transit feasibility. A different unconstrained heading, a
permitted normal change or different already-printed material can change
relative clearance. Explicit bed-axis order permutations and head-first/
bed-first parked stages are therefore travel proposals, each fully swept.

## 20. Failure categories and what is not established

Geometry/meshing, field folding, inverse-map ambiguity, bounded candidate
search, IK, collision, support, and quality errors are different. A time or
work limit says the selected search did not finish within its bound, not
that no valid printer motion exists. No complete export is issued when a
required target was dropped or a check failed. Finite chunk heuristics,
field proposals, IK seeds and sampled collision checks do not constitute
a global optimality or manufacturing proof. A full-model claim requires
an actual complete run and reconstruction, beyond unit tests.

## Source map

| Mathematics / decisions | Production source |
| --- | --- |
| Input, sections, local frames | `geometry.py`, `math3d.py`, `solid_boolean.py` |
| Decomposition and order | `chunks.py`, `core_staging.py`, `preparation.py` |
| Sibling fronts / future access | `layer_schedule.py`, `planner.py` |
| Contour intent and circle fitting | `contours.py`, `circle_path.py` |
| Meshing and field construction | `meshing.py`, `meshing_worker.py`, `field.py`, `notebook_field.py` |
| Sparse/gradient/geodesic objectives | `field_operators.py`, `deformation.py`, `notebook_math.py` |
| Inverse spacing and paths | `field.py`, `field_spacing.py`, `field_normals.py` |
| Conventional beads | `conventional.py`, `gap_fill.py` |
| FK, IK, geometric ranking | `kinematics.py`, `wrist.py`, `planner.py` |
| Routing and collision | `routing.py`, `collision.py`, `planner.py` |
| Substrate / bridges | `support.py` |
| Symmetry and reuse | `homogeneity.py`, `instruction_shortcuts.py`, `instruction_blocks.py` |
| Transactions and restart | `audit.py`, `snapshot.py`, `recovery.py`, `terminal_recovery.py` |
| Command export and physical comparison | `export.py`, `simulation.py` |

Detailed numeric classification thresholds are also indexed in
[CHUNK_CLASSIFICATION.md](CHUNK_CLASSIFICATION.md). Notebook provenance is
recorded at the extraction sites and in [NOTEBOOK_PROVENANCE.md](NOTEBOOK_PROVENANCE.md).


### 2026-11-14.13 posture policy correction

Superseding the earlier bounded normal-quality policy: every tool-axis direction
on S^2 is admissible. Normal error delta in [0,pi] is diagnostic, not an exclusion.
Above/below and body angle remain soft lexicographic costs; physical collision,
reach, joint limits, positional fidelity and material support remain hard checks.
The proposed finite bead height is h min(3,1/max(abs(cos(delta)),1e-12)); volume
and width are recalculated and actual contact is checked. This is an envelope
proposal, not a validated model of deposition quality at extreme inclination.
Search samples small tilts and the full sphere under existing work/time bounds.
It does not prove the globally best collision-free orientation.
