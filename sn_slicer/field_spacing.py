"""Physical bead heights from exact piecewise-affine preceding-layer intersections."""
from collections import OrderedDict

import numpy as np
from rtree import index

from .audit import PlanningError


class LayerSpacing:
    def __init__(self, original, warped, cells, jacobians, support_plane=None, support_adjustment=0., gap_allowance=0.):
        self.support_plane=support_plane
        self.support_adjustment=support_adjustment
        self.minimum_build=float(warped[:,2].min())
        self.gap_allowance=gap_allowance
        self.base = original[cells[:, 0]]
        edges = (original[cells[:, 1:]]-self.base[:, None]).transpose(0, 2, 1)
        self.inverse = np.linalg.inv(edges)
        self.z = warped[cells[:, 0], 2]
        self.gradient = np.linalg.solve(jacobians.transpose(0, 2, 1),
                                       np.broadcast_to([[[0.], [0.], [1.]]], (len(cells), 3, 1)))[..., 0]
        lo, hi = original[cells].min(axis=1), original[cells].max(axis=1)
        self.index = index.Index(((i, tuple(a)+tuple(b), None) for i, (a, b) in enumerate(zip(lo, hi))),
                                 properties=index.Property(dimension=3))
        self.diameter = float(np.linalg.norm(original.max(axis=0)-original.min(axis=0)))
        self.cache = OrderedDict()

    def height(self, point, normal, source, thickness):
        target = float(source[2]-thickness)
        key = np.concatenate((point, normal, [target])).tobytes()
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        end = point-self.diameter*normal
        candidates = np.array(list(self.index.intersection(tuple(np.minimum(point, end)-1e-7)
                                                            +tuple(np.maximum(point, end)+1e-7))), dtype=int)
        g = self.gradient[candidates]
        denom = g @ normal
        z = self.z[candidates]+np.sum(g*(point-self.base[candidates]), axis=1)
        t = np.divide(z-target, denom, out=np.full(len(candidates), np.nan), where=np.abs(denom)>1e-12)
        hits = point-t[:, None]*normal
        tail = np.einsum('nij,nj->ni', self.inverse[candidates], hits-self.base[candidates])
        bary = np.column_stack((1-tail.sum(axis=1), tail))
        valid = (t>1e-9) & (t<=self.diameter) & (bary.min(axis=1)>=-1e-7) & (bary.max(axis=1)<=1+1e-7)
        containing = np.einsum('nij,nj->ni', self.inverse[candidates], point-self.base[candidates])
        weights = np.column_stack((1-containing.sum(axis=1), containing))
        directions = np.einsum('nij,j->ni', self.inverse[candidates], normal)
        directions = np.column_stack((-directions.sum(axis=1), directions))
        # Do not jump through a void to a later component of an isosurface.
        # Intersect all four signed barycentric half-spaces with the ray,
        # then retain only its connected in-solid interval beginning at P.
        parallel = np.abs(directions)<=1e-12
        crossing = np.divide(weights+1e-9, directions, out=np.zeros_like(weights), where=~parallel)
        lo = np.maximum(0, np.where(directions < -1e-12,crossing,-np.inf).max(axis=1))
        hi = np.minimum(self.diameter, np.where(directions > 1e-12,crossing,np.inf).min(axis=1))
        intervals = np.flatnonzero((lo<=hi) & ~np.any(parallel & (weights < -1e-9),axis=1))
        reachable = 0.
        for i in intervals[np.argsort(lo[intervals])]:
            if lo[i]>reachable+1e-7:break
            reachable=max(reachable,float(hi[i]))
        unrestricted=valid.copy()
        valid &= t<=reachable+1e-7
        if valid.any():
            result = float(t[valid].min())
        else:
            # A boundary overhang can have no intersection within the solid.
            # Its local normal spacing remains a proposal, subject to actual
            # deposited-material contact checks; a missing hit proves nothing.
            inside = (weights.min(axis=1)>=-1e-7) & (weights.max(axis=1)<=1+1e-7)
            positive = inside & (denom>1e-12)
            if not positive.any():
                raise PlanningError('FIELD_LAYER_HEIGHT', 'The mapped layer has no positive normal spacing', point=point)
            result = float(thickness/denom[np.flatnonzero(positive)[0]])
            if self.gap_allowance>0:
                # A bead can span a small overhang beyond the target boundary.
                # Keep an exact preceding-layer intersection only when both its
                # total out-of-solid ray length and deviation from the local
                # spacing proposal fit the configured geometric error bound.
                # Real earlier-material contact is still required by Planner.
                gaps=[];reach=0.
                for i in intervals[np.argsort(lo[intervals])]:
                    if lo[i]>reach+1e-7:gaps.append((reach,float(lo[i])))
                    reach=max(reach,float(hi[i]))
                for hit in np.sort(t[unrestricted]):
                    if abs(hit-result)>self.gap_allowance:continue
                    missing=sum(max(0.,min(float(hit),b)-a) for a,b in gaps if hit>a)
                    if missing<=self.gap_allowance:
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
