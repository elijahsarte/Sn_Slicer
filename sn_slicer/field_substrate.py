"""Resolution-bounded prior-parent contact witnesses for curved attachments."""

from .performance import timed
import numpy as np
import trimesh
from shapely import contains_xy
from .audit import PlanningError
from .field_spacing import LayerSpacing, cell_index
from .geometry import polygons
from .math3d import unit


def _triangle_in_support_slab(triangle, point, normal, tolerance, radius):
    """Test an actual mesh triangle against the finite bead support region."""
    polygon = triangle-point
    for sign in (1., -1.):
        distances = sign*(polygon@normal)-tolerance
        if np.all(distances > 0.):
            return False
        if np.all(distances <= 0.):
            continue
        clipped = []
        for a, b, da, db in zip(polygon, np.roll(polygon, -1, axis=0),
                               distances, np.roll(distances, -1)):
            if (da <= 0.) != (db <= 0.):
                clipped.append(a+(b-a)*(da/(da-db)))
            if db <= 0.:
                clipped.append(b)
        if not clipped:
            return False
        polygon = np.asarray(clipped)

    # Orthogonal projection of the clipped triangle is convex. The origin
    # either lies within it or is closest to one of its boundary segments.
    projected = polygon-(polygon@normal)[:, None]*normal
    ends = np.roll(projected, -1, axis=0)
    edges = ends-projected
    area = float(np.sum(np.cross(projected, ends)@normal))
    crosses = np.cross(edges, -projected)@normal
    area_resolution = 16*np.finfo(float).eps*max(1., float(np.max(np.abs(projected)))**2)
    if ((area > area_resolution and np.all(crosses >= 0.))
            or (area < -area_resolution and np.all(crosses <= 0.))):
        return True
    squared_lengths = np.einsum("ij,ij->i", edges, edges)
    dot = np.einsum("ij,ij->i", projected, edges)
    amount = np.clip(np.divide(-dot, squared_lengths, out=np.zeros_like(dot),
                               where=squared_lengths > 0.), 0., 1.)
    nearest = projected+amount[:, None]*edges
    return bool(np.any(np.linalg.norm(nearest, axis=1) <= radius))


def _plane_contact(triangle, origin, normal):
    """Find the closest point on the actual triangle/plane intersection."""
    signed = (triangle-origin)@normal
    on_plane = np.abs(signed) <= 1e-10
    if on_plane.all():
        return trimesh.triangles.closest_point(triangle[None], origin[None])[0]
    hits = list(triangle[on_plane])
    for i, j in ((0, 1), (1, 2), (2, 0)):
        if not (on_plane[i] or on_plane[j]) and (signed[i] < 0.) != (signed[j] < 0.):
            hits.append(triangle[i]+(triangle[j]-triangle[i])*(signed[i]/(signed[i]-signed[j])))
    if not hits:
        return None
    if len(hits) == 1:
        return hits[0]
    a, b = hits[:2]
    edge = b-a
    length_sq = np.dot(edge, edge)
    return a if length_sq == 0. else a+np.clip(np.dot(origin-a, edge)/length_sq, 0., 1.)*edge


def _closest_polygon_offset(polygon):
    """Closest candidate to the origin on a convex, origin-relative face."""
    edges = np.roll(polygon,-1,axis=0)-polygon
    squares = np.einsum('ij,ij->i',edges,edges)
    dots = np.einsum('ij,ij->i',edges,polygon)
    fractions = np.clip(np.divide(-dots,squares,out=np.zeros_like(dots),where=squares>0.),0.,1.)
    closest = polygon+fractions[:,None]*edges
    near = closest[np.argmin(np.linalg.norm(closest,axis=1))]
    for i in range(1,len(polygon)-1):
        # Only use explicitly feasible barycentric combinations.
        basis = (polygon[i:i+2]-polygon[0]).T
        try:
            u,v = np.linalg.solve(basis.T@basis,-basis.T@polygon[0])
        except np.linalg.LinAlgError:
            continue
        if u>=0. and v>=0. and u+v<=1.:
            point = (1.-u-v)*polygon[0]+u*polygon[i]+v*polygon[i+1]
            if point@point < near@near:
                near = point
    return near


def _grazing_contact(triangle, top, normal, height, tolerance):
    """A point on the actual parent face in the saturated height band."""
    # In top-relative coordinates, |v.n| <= h and |v| = 3h imply
    # |cos(theta)| <= 1/3. Clip first so interpolation stays on the
    # triangle and in the axial slab even for long, oblique faces.
    polygon = triangle-top
    for sign in (1.,-1.):
        d = sign*(polygon@normal)-height
        if np.all(d>0.):
            return None
        if np.any(d>0.):
            clipped = []
            for i,b in enumerate(polygon):
                a = polygon[i-1]
                if (d[i-1]>0.) != (d[i]>0.):
                    clipped.append(a+(b-a)*(d[i-1]/(d[i-1]-d[i])))
                if d[i]<=0.:
                    clipped.append(b)
            polygon = np.asarray(clipped)

    # The maximum radius occurs at a vertex. The minimum occurs on
    # an edge or at the orthogonal projection into the face interior.
    radii = np.linalg.norm(polygon,axis=1)
    far = polygon[np.argmax(radii)]
    radius = 3*height
    if radii.max() < radius-tolerance:
        return None
    near = _closest_polygon_offset(polygon)
    if np.linalg.norm(near)>radius+tolerance:
        return None
    if np.linalg.norm(near)>=radius:
        return top+near
    if radii.max()<=radius:
        return top+far
    # The segment from the minimum to the maximum crosses the sphere.
    direction = far-near
    a,b,c = direction@direction,near@direction,near@near-radius**2
    if a<=0.:
        return None
    t = (np.sqrt(max(0.,b*b-a*c))-b)/a
    return top+near+t*direction if 0.<=t<=1. else None


def _tilted_parent_support(top, normal, height, tolerance, substrate, audit):
    """Propose real contact points whose tops stay at the original target."""
    from .quality import deposition_height

    def fits(point):
        vector = top-point
        length = float(np.linalg.norm(vector))
        if not 1e-12 < length <= 3*height+tolerance:
            return False
        deviation = np.degrees(np.arccos(np.clip((vector/length)@normal, -1., 1.)))
        return abs(length-deposition_height(height, deviation)) <= tolerance

    triangles, tree = substrate.triangles, substrate.triangles_tree
    # _plane_contact accepts vertices up to 1e-10 off the plane. Apply
    # tolerance to the full accepted length before projecting into it.
    axial_min = max(0., height - 1e-10)
    radius = np.sqrt((3*height + tolerance)**2 - axial_min**2)
    reach = radius*np.sqrt(np.maximum(0., 1.-normal**2))+1e-8
    for sign in (1., -1.):
        origin = top-sign*height*normal
        bounds = tuple(origin-reach)+tuple(origin+reach)
        faces = list(tree.intersection(bounds))
        if len(faces) > 64:
            centers = substrate.triangles_center[faces]
            # A long face can reach the contact disk even when its centroid
            # is far away. Use distance for ordering only.
            nearest = np.argsort(np.linalg.norm(centers-origin, axis=1), kind='stable')
            faces = [faces[i] for i in nearest]
        for face in faces:
            audit.checkpoint()
            point = _plane_contact(triangles[face], origin, normal)
            if point is not None and fits(point):
                return True
    # The ordinary planes omit the capped, grazing portion of the
    # deposition-height law. A broad-phase overlap is never a witness.
    extent = 3*height+tolerance+1e-8
    for face in tree.intersection(tuple(top-extent)+tuple(top+extent)):
        audit.checkpoint()
        triangle = triangles[face]
        point = _grazing_contact(triangle, top, normal, height, tolerance)
        if point is not None and fits(point):
            return True
        # A nearby face can miss both exact planes. In the unsaturated
        # branch, the length error is L * |a-h| / a for axial distance
        # a <= L. The axial band only screens candidates for the full test.
        offsets = triangle-top
        axial = offsets@normal
        if (np.max(np.abs(axial)) < height-tolerance or
                np.min(axial) > height+tolerance or np.max(axial) < -height-tolerance):
            continue
        if fits(top+_closest_polygon_offset(offsets)):
            return True
    return False


def _parent_inverse_rows(tree, inverse, base, points):
    """Batch exact point-box and barycentric checks in existing sample order."""
    lower, upper = points-1e-7, points+1e-7
    bulk = getattr(tree, 'intersection_v', None)
    if bulk is not None and len(points) > 0:
        batch_ids, counts = bulk(lower, upper)
    else:
        batch_ids, counts = None, ()

    def barycentric(ids, point):
        tail = np.einsum('nij,nj->ni', inverse[ids], point-base[ids])
        return np.column_stack((1-tail.sum(axis=1), tail))

    if batch_ids is not None and len(batch_ids) <= 32768:
        weights_batch = barycentric(batch_ids, np.repeat(points, counts.astype(np.intp), axis=0))
        slices = np.r_[0, np.cumsum(counts, dtype=np.intp)]
        rows = ((batch_ids[a:b], weights_batch[a:b]) for a, b in zip(slices[:-1], slices[1:]))
    else:
        ids = (np.fromiter(tree.intersection(tuple(a)+tuple(b)), dtype=int) for a, b in zip(lower, upper))
        rows = ((cell_ids, barycentric(cell_ids, point)) for cell_ids, point in zip(ids, points))

    for (ids, weights), lo, hi in zip(rows, lower, upper):
        minimum, maximum = weights.min(axis=1), weights.max(axis=1)
        valid = np.flatnonzero((minimum >= -1e-7) & (maximum <= 1+1e-7))
        if not len(valid) or np.count_nonzero((minimum > 1e-7) & (maximum < 1-1e-7)) > 1:
            yield None
            continue
        maximum_minimum = minimum[valid].max()
        tied = valid[minimum[valid] == maximum_minimum]
        winner = tied[0]
        if len(tied) > 1 and batch_ids is not None:
            # Keep the original single-query priority on exact boundaries.
            tie_rows = {ids[i]: i for i in tied}
            native_winner = next((tie_rows[i] for i in tree.intersection(tuple(lo)+tuple(hi)) if i in tie_rows), None)
            if native_winner is None:
                yield None
                continue
            winner = native_winner
        yield ids[winner], weights[winner]


@timed('support.parent_contact')
def _parent_contains(mesh, points, audit):
    """Recover an ill-conditioned ray query on a closed oriented parent.

    Called only for probes already farther than the contact tolerance from
    the surface. A numerically unresolved winding supplies no inside proof.
    """
    from .proximity import ray_membership
    return ray_membership(mesh, points, audit)


def _parent_miss_coordinates(point, normal, chart_to_chunk):
    """Report both rigid frames without changing the physical contact query."""
    chunk_point, chunk_normal = point, normal
    if chart_to_chunk is not None:
        rotation = chart_to_chunk[:3, :3]
        chunk_point = rotation @ point + chart_to_chunk[:3, 3]
        chunk_normal = rotation @ normal
    return dict(underside_in_chunk_mm=chunk_point, build_normal=chunk_normal,
                underside_in_chart_mm=point, build_normal_in_chart=normal)


def parent_witness(candidate, original, cells, jacobians, vertex_normals, substrate, settings, audit,
                   diagnostics=None, *, layer_domain=None, cell_inverse=None, build_gradient=None,
                   allow_tilt=False, chart_to_chunk=None):
    triangles = candidate[cells]
    spacing=min(settings.line_width,settings.layer_height)/2
    tolerance=min(.03,settings.layer_height*.05)
    slope = np.tan(np.deg2rad(settings.max_overhang))
    tree = inverse = layer_spacing = None
    from .proximity import SurfaceIndex
    surface_index = None

    def contact(probes):
        nonlocal surface_index
        points, normals, heights = zip(*probes)
        batch, normals = np.asarray(points), np.asarray(normals)
        if surface_index is None:
            surface_index = SurfaceIndex(substrate)
        closest, distance, _ = surface_index.closest_point(batch, filter_sphere=True)
        delta = closest-batch
        axial = np.einsum("ij,ij->i", delta, normals)
        lateral = np.linalg.norm(delta-axial[:, None]*normals, axis=1)
        finite = np.isfinite(distance)
        radii = np.asarray(heights)*slope+tolerance
        on_support = finite & (abs(axial) <= tolerance) & (lateral <= radii)
        missing = ~((finite & (distance <= tolerance)) | on_support)
        if not missing.any():
            return True
        remaining = np.flatnonzero(missing)
        sub_lo, sub_hi = substrate.bounds
        in_box = np.all((batch[remaining] >= sub_lo) & (batch[remaining] <= sub_hi), axis=1)
        inside = np.zeros(len(remaining), dtype=bool)
        if in_box.any():
            inside[in_box] = _parent_contains(substrate, batch[remaining[in_box]], audit)
        outside = remaining[~inside]
        triangles, tree = substrate.triangles, substrate.triangles_tree
        for i in outside:
            audit.checkpoint()
            point, normal, radius = batch[i], normals[i], radii[i]
            reach = tolerance*abs(normal)+radius*np.sqrt(np.maximum(0., 1.-normal**2))+1e-9
            face_ids = tree.intersection(tuple(point-reach)+tuple(point+reach))
            for count, j in enumerate(face_ids):
                if count and count % 32 == 0:
                    audit.checkpoint()
                if _triangle_in_support_slab(triangles[j], point, normal, tolerance, radius):
                    break
            else:
                if allow_tilt and _tilted_parent_support(point+normal*heights[i], normal, heights[i],
                                                        tolerance, substrate, audit):
                    if diagnostics is not None:
                        diagnostics['tilted_parent_witnesses'] = diagnostics.get('tilted_parent_witnesses', 0)+1
                    continue
                if diagnostics is not None:
                    diagnostics['first_parent_miss'] = {
                        **_parent_miss_coordinates(point, normal, chart_to_chunk),
                        'height_mm': heights[i],
                        'nearest_surface_distance_mm': distance[i], 'nearest_axial_separation_mm': axial[i],
                        'nearest_lateral_separation_mm': lateral[i], 'allowed_axial_mm': tolerance,
                        'allowed_lateral_mm': radius,
                    }
                return False
        return True

    @timed('support.parent_section')
    def check(z, thickness, excess):
        nonlocal tree, inverse, layer_spacing
        samples=[]
        for poly in polygons(excess):
            for ring in [poly.exterior,*poly.interiors]:
                xy=np.asarray(ring.coords)
                for a,b in zip(xy[:-1],xy[1:]):
                    count=max(1,int(np.ceil(np.linalg.norm(b-a)/spacing)))
                    samples.extend(a+np.linspace(0,1,count+1)[:,None]*(b-a))
            lo,bot,hi,top=poly.bounds
            if (hi-lo)*(top-bot)/spacing**2>100000:return False
            x,y=np.meshgrid(np.arange(lo,hi+spacing,spacing),np.arange(bot,top+spacing,spacing))
            xy=np.c_[x.ravel(),y.ravel()];samples.extend(xy[contains_xy(poly,xy[:,0],xy[:,1])])
        if not samples or len(samples)>100000:return False
        if tree is None:
            inverse = cell_inverse
            if inverse is None:
                edges = (triangles[:, 1:]-triangles[:, :1]).transpose(0, 2, 1)
                inverse = np.linalg.inv(edges)
            tree = cell_index(triangles)
            layer_spacing = LayerSpacing(original, candidate, cells, jacobians,
                                         gap_allowance=settings.chord_tolerance, domain=layer_domain,
                                         build_gradient=build_gradient)
        # Adjacent edges share endpoints. Deduplicate before inverse lookup
        # while preserving sample order; tilted retries count each witness.
        seen = set()
        if not allow_tilt:
            unique_samples = []
            for s in samples:
                key = (float(s[0]), float(s[1]))
                if key not in seen:
                    seen.add(key)
                    unique_samples.append(s)
            samples = unique_samples
        for start in range(0, len(samples), 64):
            block = samples[start:start+64]
            points = np.column_stack((block, np.full(len(block), z)))
            probes = []
            for source, match in zip(points, _parent_inverse_rows(tree, inverse, triangles[:, 0], points)):
                audit.checkpoint()
                if match is None:
                    return False
                cell, weights = match
                point = weights @ original[cells[cell]]
                blend = weights @ vertex_normals[cells[cell]]
                if np.linalg.norm(blend) < 1e-12:
                    return False
                normal = unit(blend)
                try:
                    height = layer_spacing.height(point, normal, source, thickness)
                except PlanningError as exc:
                    if exc.code != 'FIELD_LAYER_HEIGHT':raise
                    return False
                probes.append((point-normal*height, normal, height))
            if probes and not contact(probes):
                return False
        return True
    return check
