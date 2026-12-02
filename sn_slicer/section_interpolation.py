"""Exact piecewise-affine horizontal sections and closed-domain raster intervals.

A triangular solid has fixed crossing-edge connectivity between consecutive
vertex heights. Interpolate *mesh edges*, not matched vertices of two sampled
polygons: a shelf, new hole, or split must never be bridged by a loft. At an
event plane or inconclusive topology use the existing section implementation.
"""
from collections import OrderedDict

import numpy as np
from shapely.geometry import GeometryCollection, Polygon, LineString
from shapely.errors import GEOSException
from trimesh.constants import tol

from .geometry import section, polygons
from .performance import timed


class SectionInterpolator:
    def __init__(self, mesh, audit=None):
        self.mesh, self.audit = mesh, audit
        self.cache = OrderedDict()
        self.hits = self.builds = self.declines = 0
        self.enabled = (not mesh.metadata.get('native_section') and mesh.is_volume
                        and np.isfinite(mesh.vertices).all())
        if self.enabled:
            self.xyz = np.asarray(mesh.vertices)
            self.levels = np.unique(self.xyz[:, 2])
            self.edges = np.asarray(mesh.edges_unique)
            self.face_edges = np.asarray(mesh.faces_unique_edges)
            z = self.xyz[mesh.faces, 2]
            self.low, self.high = z.min(axis=1), z.max(axis=1)
            # Exact plane endpoints, not a user-configured approximation.
            self.eps = max(float(tol.merge), 32*np.finfo(float).eps*max(1., float(np.abs(self.xyz).max())))

    def _fallback(self, height):
        self.declines += 1
        return section(self.mesh, height)

    def _slab(self, i):
        if self.audit is not None:
            self.audit.checkpoint()
        lo, hi = self.levels[i:i+2]
        middle = lo+(hi-lo)/2
        active = self.face_edges[(self.low < middle)&(self.high > middle)]
        if not len(active):
            return None
        z = self.xyz[self.edges[active], 2]
        crosses = (z.min(axis=2)<middle)&(z.max(axis=2)>middle)
        if not np.all(crosses.sum(axis=1)==2):
            return None
        segments = active[crosses].reshape(-1, 2)
        # Each edge crossing is one topological vertex. Closed degree-two
        # cycles are required; never stitch by proximity or fill an open loop.
        adj = {}
        for a,b in segments.tolist():
            if a == b:
                return None
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        if any(len(v)!=2 or v[0]==v[1] for v in adj.values()):
            return None
        visited, rings = set(), []
        for first in adj:
            if first in visited:
                continue
            ids = [first]; visited.add(first)
            prev, cur = first, adj[first][0]
            while cur != first:
                if cur in visited:
                    return None
                visited.add(cur); ids.append(cur)
                a,b = adj[cur]
                prev,cur = cur, b if a==prev else a
            if len(ids)<3:
                return None
            rings.append(np.array(ids,dtype=np.intp))
        # Pack endpoints once. Every ring vertex is evaluated analytically at
        # arbitrary height in this slab, with no interpolation across events.
        packed = np.concatenate(rings)
        a,b = self.xyz[self.edges[packed]].transpose(1,0,2)
        dz = b[:,2]-a[:,2]
        if np.any(dz==0):
            return None
        offsets = np.r_[0,np.cumsum([len(r) for r in rings])]
        return a, b-a, dz, offsets

    @timed('contours.interpolated_section')
    def __call__(self, height):
        h=float(height)
        if not self.enabled or not np.isfinite(h):
            return self._fallback(h)
        i=int(np.searchsorted(self.levels,h,side='right'))-1
        if i<0 or i+1>=len(self.levels) or min(h-self.levels[i],self.levels[i+1]-h)<=self.eps:
            return self._fallback(h)
        if i in self.cache:
            slab=self.cache[i]; self.cache.move_to_end(i); self.hits+=1
        else:
            slab=self._slab(i); self.cache[i]=slab; self.builds+=1
            if len(self.cache)>8:self.cache.popitem(last=False)
            if self.audit is not None and slab is not None:
                self.audit.emit('shortcut_section_interval','Compiled a continuous closed mesh-section interval',level='DEBUG',
                                data={'bottom_mm':float(self.levels[i]),'top_mm':float(self.levels[i+1]),
                                      'rings':len(slab[3])-1,'crossing_edges':len(slab[0])})
        if slab is None:
            return self._fallback(h)
        a,d,dz,offsets=slab
        xy=a[:,:2]+((h-a[:,2])/dz)[:,None]*d[:,:2]
        result=GeometryCollection()
        try:
            for l,r in zip(offsets[:-1],offsets[1:]):
                ring=Polygon(xy[l:r])
                if not ring.is_valid or ring.area<=self.eps**2:
                    return self._fallback(h)
                result=result.symmetric_difference(ring)
            if not result.is_valid or result.is_empty:
                return self._fallback(h)
        except GEOSException:
            return self._fallback(h)
        return result


def _line_pieces(g):
    if g.is_empty:return []
    if g.geom_type in ('LineString','LinearRing'):return [np.asarray(g.coords)]
    return [a for child in getattr(g,'geoms',()) for a in _line_pieces(child)]


@timed('contours.boundary_raster')
def raster_rows(region, centers, horizontal, *, audit=None):
    """Interpolate endpoints between the closed boundary sides, with parity.

    Each row is a disjoint union of filled intervals. Odd/even crossings
    include exterior rings, holes and islands; a travel is never promoted to
    extrusion across a hole. Near vertices use exact GEOS clipping (including
    coincident boundary segments). Batches limit temporary matrix size.
    """
    centers=np.asarray(centers,dtype=float)
    if region.is_empty:return [[] for _ in centers]
    xmin,ymin,xmax,ymax=region.bounds
    def clip(v):
        line=LineString([(xmin-1,v),(xmax+1,v)]) if horizontal else LineString([(v,ymin-1),(v,ymax+1)])
        return _line_pieces(line.intersection(region))
    rings=[np.asarray(r.coords,dtype=float) for p in polygons(region) for r in (p.exterior,*p.interiors)]
    if not rings or not region.is_valid or not np.isfinite(centers).all():
        return [clip(v) for v in centers]
    along, across=(0,1) if horizontal else (1,0)
    a=np.concatenate([r[:-1] for r in rings]); b=np.concatenate([r[1:] for r in rings])
    eps=64*np.finfo(float).eps*max(1.,float(np.abs(a).max()),float(np.abs(b).max()))
    levels=np.unique(a[:,across]); lo=np.minimum(a[:,across],b[:,across]); hi=np.maximum(a[:,across],b[:,across])
    slope=np.divide(b[:,along]-a[:,along],b[:,across]-a[:,across],out=np.zeros(len(a)),where=b[:,across]!=a[:,across])
    result=[]; batch=max(1,min(256,500_000//len(a)))
    for first in range(0,len(centers),batch):
        if audit is not None:audit.checkpoint()
        values=centers[first:first+batch]
        active=(lo[None,:]<values[:,None])&(hi[None,:]>values[:,None])
        for v,mask in zip(values,active):
            j=np.searchsorted(levels,v)
            if ((j<len(levels) and abs(levels[j]-v)<=eps) or (j and abs(levels[j-1]-v)<=eps)):
                result.append(clip(v));continue
            crossings=np.sort(a[mask,along]+(v-a[mask,across])*slope[mask])
            if len(crossings)%2 or not np.isfinite(crossings).all() or np.any(np.diff(crossings)<=eps):
                result.append(clip(v));continue
            spans=[]
            for l,r in crossings.reshape(-1,2):
                points=np.empty((2,2));points[:,along]=[l,r];points[:,across]=v;spans.append(points)
            result.append(spans)
    return result
