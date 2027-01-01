"""Physical bead heights from exact piecewise-affine preceding-layer intersections."""
from collections import OrderedDict

import numpy as np
from rtree import index

from .audit import PlanningError
from .performance import timed


@timed('field.cell_index')
def cell_index(triangles):
    """Bulk-build the same R-tree from vectorized tetrahedron bounds."""
    return cell_bounds_index(triangles.min(axis=1), triangles.max(axis=1))


def cell_bounds_index(lower, upper):
    """Use the native array loader when both Rtree and libspatialindex expose it."""
    properties = index.Property(dimension=3)
    if len(lower) and hasattr(index, 'IndexArrayHandle'):
        # Native loader shares the two coordinate strides. Give both buffers
        # identical layout even for sliced, reversed or single-row inputs.
        lo = np.require(lower, dtype=np.float64, requirements=['C', 'A'])
        hi = np.require(upper, dtype=np.float64, requirements=['C', 'A'])
        if lo.strides == hi.strides and lo.shape == hi.shape == (len(lo), 3):
            ids = np.arange(len(lo), dtype=np.int64)
            return index.Index((ids, lo, hi), properties=properties)
    bounds = np.column_stack((lower, upper)).tolist()
    return index.Index(((i, box, None) for i, box in enumerate(bounds)), properties=properties)


class LayerDomain:
    """Immutable source-space geometry shared by proposals of one chart."""

    def __init__(self, original, cells):
        self.base = original[cells[:, 0]]
        edges = (original[cells[:, 1:]]-self.base[:, None]).transpose(0, 2, 1)
        self.inverse = np.linalg.inv(edges)
        self.index = cell_index(original[cells])
        extent = original.max(axis=0)-original.min(axis=0)
        self.diameter = float(np.linalg.norm(extent))
        # A barycentric value as low as -1e-7 permits a location just
        # outside a face's coordinate box. Include that numerical band in
        # the short query, within the original full ray search bounds.
        self.prefix_padding = 1e-7+4e-7*extent


class LayerSpacing:
    def __init__(self, original, warped, cells, jacobians, support_plane=None, support_adjustment=0., gap_allowance=0.,
                 *, domain=None, build_gradient=None, overhang_gap=None, shear_chart=None):
        self.support_plane=support_plane
        self.support_adjustment=support_adjustment
        self.minimum_build=float(warped[:,2].min())
        self.gap_allowance=gap_allowance
        # Optional exact analytic chart parameters for an accepted affine
        # height shear.  None keeps the original piecewise-affine spacing.
        self.shear_chart=shear_chart
        # Optional upper bound for an air gap that a bead can span along its
        # normal when the previous-layer plane is reached beyond an overhang.
        # None keeps the original chord-tolerance-only gap rule.
        self.overhang_gap=overhang_gap
        if domain is None:
            domain = LayerDomain(original, cells)
        self.base, self.inverse, self.index = domain.base, domain.inverse, domain.index
        self.diameter, self.prefix_padding = domain.diameter, domain.prefix_padding
        self.z = warped[cells[:, 0], 2]
        if build_gradient is None:
            build_gradient = np.linalg.solve(jacobians.transpose(0, 2, 1),
                                            np.broadcast_to([[[0.], [0.], [1.]]], (len(cells), 3, 1)))[..., 0]
        self.gradient = build_gradient
        self.cache = OrderedDict()

    def _ray(self, point, normal, target, lower, upper, length, *, prefix_only=False):
        candidates = np.fromiter(self.index.intersection(tuple(lower)+tuple(upper)), dtype=int)
        g = self.gradient[candidates]
        base = self.base[candidates]
        inverse = self.inverse[candidates]
        offset = point-base
        denom = g @ normal
        z = self.z[candidates]+np.sum(g*offset, axis=1)
        t = np.divide(z-target, denom, out=np.full(len(candidates), np.nan), where=np.abs(denom)>1e-12)
        possible = np.flatnonzero((t>1e-9) & (t<=length))
        valid = np.zeros(len(candidates), dtype=bool)
        if len(possible):
            hits = point-t[possible, None]*normal
            tail = np.einsum('nij,nj->ni', inverse[possible], hits-base[possible])
            bary = np.column_stack((1-tail.sum(axis=1), tail))
            valid[possible] = (bary.min(axis=1)>=-1e-7) & (bary.max(axis=1)<=1+1e-7)
        # Connectivity can only remove prefix hits. Full rays still need
        # the intervals for local spacing and gap checks even on a miss.
        if prefix_only and not valid.any():
            return None
        containing = np.einsum('nij,nj->ni', inverse, offset)
        weights = np.column_stack((1-containing.sum(axis=1), containing))
        directions = np.einsum('nij,j->ni', inverse, normal)
        directions = np.column_stack((-directions.sum(axis=1), directions))
        # Do not jump through a void to a later component of an isosurface.
        # Intersect all four signed barycentric half-spaces with the ray,
        # then retain only its connected in-solid interval beginning at P.
        parallel = np.abs(directions)<=1e-12
        crossing = np.divide(weights+1e-9, directions, out=np.zeros_like(weights), where=~parallel)
        lo = np.maximum(0, np.where(directions < -1e-12,crossing,-np.inf).max(axis=1))
        hi = np.minimum(length, np.where(directions > 1e-12,crossing,np.inf).min(axis=1))
        intervals = np.flatnonzero((lo<=hi) & ~np.any(parallel & (weights < -1e-9),axis=1))
        intervals = intervals[np.argsort(lo[intervals])]
        reachable = 0.
        for i in intervals:
            if lo[i]>reachable+1e-7:break
            reachable=max(reachable,float(hi[i]))
        return t, valid, reachable, weights, denom, lo, hi, intervals

    def _shear_reach(self, point, normal, lower, upper, length):
        """Connected original-solid intervals along point - t * normal."""
        candidates = np.fromiter(self.index.intersection(tuple(lower)+tuple(upper)), dtype=int)
        if not len(candidates):
            return [], 0., np.empty((0, 2)), np.empty(0)
        base = self.base[candidates]
        inverse = self.inverse[candidates]
        containing = np.einsum('nij,nj->ni', inverse, point-base)
        weights = np.column_stack((1-containing.sum(axis=1), containing))
        directions = np.einsum('nij,j->ni', inverse, normal)
        directions = np.column_stack((-directions.sum(axis=1), directions))
        parallel = np.abs(directions)<=1e-12
        crossing = np.divide(weights+1e-9, directions, out=np.zeros_like(weights), where=~parallel)
        lo = np.maximum(0, np.where(directions < -1e-12, crossing, -np.inf).max(axis=1))
        hi = np.minimum(length, np.where(directions > 1e-12, crossing, np.inf).min(axis=1))
        intervals = np.flatnonzero((lo<=hi) & ~np.any(parallel & (weights < -1e-9), axis=1))
        intervals = intervals[np.argsort(lo[intervals])]
        reachable = 0.
        connected = []
        for i in intervals:
            if lo[i]>reachable+1e-7:
                break
            reachable = max(reachable, float(hi[i]))
            connected.append(i)
        return connected, reachable, np.column_stack((lo[intervals], hi[intervals])), intervals

    def _shear_height(self, point, normal, source, thickness, target):
        from .shear_chart import analytic_gradient, _warped_height_component
        chart = self.shear_chart
        gradient, determinant = analytic_gradient(point, chart)
        denom = float(gradient @ normal)
        if denom <= 1e-12 or not np.isfinite(denom):
            raise PlanningError('FIELD_LAYER_HEIGHT', 'The mapped layer has no positive normal spacing', point=point)
        local = float(thickness / denom)
        p, q, c = chart['p'], chart['q'], chart['c']
        start, end = chart['ramp_start_mm'], chart['ramp_end_mm']
        span = end - start

        def plane_height(t):
            z = point[2] - t * normal[2]
            h = p * (point[0] - t * normal[0]) + q * (point[1] - t * normal[1]) - c
            value, _, _ = _warped_height_component(z, h, start, span)
            return value - target

        first = plane_height(0.)
        root = None
        if first > 0.:
            low = 0.
            high = local if local > 0. else float(thickness)
            value = plane_height(high)
            limit = max(self.diameter, high)
            while value > 0. and high < limit:
                low = high
                high = min(limit, high * 2.)
                value = plane_height(high)
            if value <= 0.:
                for _ in range(50):
                    middle = .5 * (low + high)
                    if plane_height(middle) > 0.:
                        low = middle
                    else:
                        high = middle
                root = .5 * (low + high)
        prefix = max(4*thickness, 2*self.gap_allowance, .001)
        length = self.diameter
        end_point = point - length * normal
        lower = np.minimum(point, end_point) - 1e-7
        upper = np.maximum(point, end_point) + 1e-7
        result = None
        intervals_all = None
        if root is not None and root <= prefix:
            short_end = point - prefix * normal
            short_lower = np.maximum(lower, np.minimum(point, short_end) - self.prefix_padding)
            short_upper = np.minimum(upper, np.maximum(point, short_end) + self.prefix_padding)
            connected, reachable, _, _ = self._shear_reach(point, normal, short_lower, short_upper, prefix)
            if root <= reachable + 1e-7:
                result = root
        if result is None:
            connected, reachable, intervals, ids = self._shear_reach(point, normal, lower, upper, length)
            intervals_all = intervals
            if root is not None and root <= reachable + 1e-7:
                result = root
        if result is None:
            allowed_gap = max(self.gap_allowance, 0. if self.overhang_gap is None else float(self.overhang_gap))
            if root is not None and allowed_gap > 0:
                # Out-of-solid length from the start up to the candidate hit.
                spans = intervals_all if intervals_all is not None else np.empty((0, 2))
                missing = 0.; cursor = 0.
                for a, b in spans:
                    if a >= root:
                        break
                    missing += max(0., min(float(a), root) - cursor)
                    cursor = max(cursor, min(float(b), root))
                missing += max(0., root - cursor)
                if abs(root - local) <= allowed_gap and missing <= allowed_gap:
                    result = root
            if result is None:
                result = local
        if self.support_plane is not None and target <= self.minimum_build + 1e-7 and normal[2] > 1e-8:
            bed_height = (point[2] - self.support_plane) / normal[2]
            if bed_height > 0 and abs(bed_height - result) <= self.support_adjustment:
                result = float(bed_height)
        return float(result)

    def height(self, point, normal, source, thickness):
        target = float(source[2]-thickness)
        # Rounding source.z - thickness can give the same target for
        # distinct thicknesses. The overhang fallback uses thickness itself.
        key = np.concatenate((point, normal, [target, thickness])).tobytes()
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if self.shear_chart is not None:
            result = self._shear_height(np.asarray(point, dtype=float),
                                        np.asarray(normal, dtype=float), source, thickness, target)
            self.cache[key] = result
            if len(self.cache)>4096:
                self.cache.popitem(last=False)
            return result
        end = point-self.diameter*normal
        lower = np.minimum(point, end)-1e-7
        upper = np.maximum(point, end)+1e-7
        prefix = max(4*thickness, 2*self.gap_allowance, .001)
        result = None
        if prefix < self.diameter*.75:
            short_end = point-prefix*normal
            short_lower = np.maximum(lower, np.minimum(point, short_end)-self.prefix_padding)
            short_upper = np.minimum(upper, np.maximum(point, short_end)+self.prefix_padding)
            short = self._ray(point, normal, target, short_lower, short_upper, prefix, prefix_only=True)
            if short is not None:
                t, valid, reachable, *_ = short
                connected = valid & (t <= reachable+1e-7) & (t < prefix-1e-7)
                if connected.any():
                    result = float(t[connected].min())
        if result is None:
            t, unrestricted, reachable, weights, denom, lo, hi, intervals = self._ray(
                point, normal, target, lower, upper, self.diameter)
            valid = unrestricted & (t <= reachable+1e-7)
            if valid.any():
                result = float(t[valid].min())
        if result is None:
            # A boundary overhang can have no intersection within the solid.
            # Its local normal spacing remains a proposal, subject to actual
            # deposited-material contact checks; a missing hit proves nothing.
            inside = (weights.min(axis=1)>=-1e-7) & (weights.max(axis=1)<=1+1e-7)
            positive = inside & (denom>1e-12)
            if not positive.any():
                raise PlanningError('FIELD_LAYER_HEIGHT', 'The mapped layer has no positive normal spacing', point=point)
            result = float(thickness/denom[np.flatnonzero(positive)[0]])
            allowed_gap=max(self.gap_allowance,0. if self.overhang_gap is None else float(self.overhang_gap))
            if allowed_gap>0:
                # A bead can span a small overhang beyond the target boundary.
                # Keep an exact preceding-layer intersection only when both its
                # total out-of-solid ray length and deviation from the local
                # spacing proposal fit the configured bound. The chord bound is
                # the default; a containing field may pass a layer-height bound
                # so a bead can reach the preceding layer across an overhang.
                # Real earlier-material contact is still required by Planner.
                gaps=[];reach=0.
                for i in intervals:
                    if lo[i]>reach+1e-7:gaps.append((reach,float(lo[i])))
                    reach=max(reach,float(hi[i]))
                # A grazing plane hit can pass the barycentric hit tolerance
                # without opening a new solid interval. Include the uncovered
                # tail beyond the last interval, clipped to each hit below.
                if reach < self.diameter:
                    gaps.append((reach,self.diameter))
                for hit in np.sort(t[unrestricted]):
                    if abs(hit-result)>allowed_gap:continue
                    missing=sum(max(0.,min(float(hit),b)-a) for a,b in gaps if hit>a)
                    if missing<=allowed_gap:
                        result=float(hit);break
        if self.support_plane is not None and target<=self.minimum_build+1e-7 and normal[2]>1e-8:
            # The bed exists outside the object's footprint too. A ray leaving
            # the source boundary need not lose its physical bed contact. Only
            # propose a first-layer correction within the geometry tolerance;
            # the planner still checks the real finite bed and material flow.
            bed_height=(point[2]-self.support_plane)/normal[2]
            if bed_height>0 and abs(bed_height-result)<=self.support_adjustment:
                result=float(bed_height)
        self.cache[key] = result
        if len(self.cache)>4096:
            self.cache.popitem(last=False)
        return result
