"""Exact-clearance repairs and component ordering on a periodic section.

The raster skeleton is a proposal, not a proof that no printable strip exists.
A segment contained in the eroded residual admits a continuous bead of the
corresponding radius. All candidate widths are checked against the original
vector boundary. No bridge is invented across an empty angular interval.
"""
from math import pi
import numpy as np
from shapely.affinity import translate
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union, polylabel
from .geometry import polygons


def _lines(g):
    if g.is_empty:return []
    if g.geom_type in ('LineString','LinearRing'):return [g]
    return [p for child in getattr(g,'geoms',[]) for p in _lines(child)]


def periodic_footprints(paths, period, width):
    return unary_union([LineString(p+np.array([k*period,0.])).buffer((width if w is None else w)/2,quad_segs=16)
                        for p,_,w in paths for k in (-1,0,1)])


def _vector_gap_candidate(patch, minimum, width, min_length):
    # Erosion identifies possible centerline positions independently of any
    # raster phase. Numerical padding is outward-safe, not a width relaxation.
    core=patch.buffer(-minimum/2*(1+1e-9),quad_segs=16)
    best=None
    for island in polygons(core):
        if island.is_empty:continue
        # Long-axis and coordinate-axis scans, through several interior points.
        rect=np.asarray(island.minimum_rotated_rectangle.exterior.coords)
        edges=np.diff(rect,axis=0);lengths=np.linalg.norm(edges,axis=1)
        dirs=[np.array([1.,0.]),np.array([0.,1.])]
        if lengths.max()>1e-12:
            u=edges[lengths.argmax()]/lengths.max();dirs.extend([u,np.array([-u[1],u[0]])])
        centers=[island.representative_point(),island.centroid]
        if island.area>1e-10:centers.append(polylabel(island,tolerance=max(1e-6,minimum*.005)))
        reach=np.linalg.norm(np.subtract(island.bounds[2:],island.bounds[:2]))+minimum
        for center in centers:
            a=np.array(center.coords[0]);
            for direction in dirs:
                for seg in _lines(island.intersection(LineString([a-reach*direction,a+reach*direction]))):
                    if seg.length<min_length:continue
                    # Only straight continuous segments; original residual is
                    # the independent certificate, not the erosion polygon.
                    seg=LineString([seg.coords[0],seg.coords[-1]])
                    clearance=seg.distance(patch.boundary)
                    w=min(width,2*clearance*(1-1e-10))
                    if w<minimum*(1-1e-8) or not patch.covers(seg):continue
                    # Prefer maximum useful swept area, with deterministic ties.
                    score=w*seg.length+pi*w*w/4
                    if best is None or score>best[0]:best=(score,seg,w)
    return best


def repair_periodic_gaps(target, paths, period, settings, audit):
    """Fill vector-certifiable gaps left by the raster proposal.

    Return the exact residual in the center cell for the caller's unchanged
    printable-gap screen. Bounded iterations fail closed if coverage is still
    insufficient. Preserve variable bead widths in every footprint.
    """
    width=settings.line_width;minimum=width*settings.gap_min_width_ratio
    min_length=settings.minimum_deposition_segment_mm
    footprints=periodic_footprints(paths,period,width)
    residual=target.difference(footprints)
    added=0
    for _ in range(128):
        audit.checkpoint()
        if residual.buffer(-minimum*.49).is_empty:break
        # Recover true periodic connectivity before testing clearance. The
        # center-cell boundary is artificial, not a solid edge.
        periodic=unary_union([translate(residual,xoff=k*period) for k in (-1,0,1)])
        best=None
        for patch in polygons(periodic):
            if patch.bounds[2]<0 or patch.bounds[0]>period:continue
            if patch.buffer(-minimum*.49).is_empty:continue
            candidate=_vector_gap_candidate(patch,minimum,width,min_length)
            if candidate is None:continue
            score,seg,w=candidate
            # Translate the entire segment into the canonical winding, not
            # its endpoints independently (which would create a long chord).
            xy=np.asarray(seg.coords);xy-=np.floor(xy.mean(axis=0)[0]/period)*np.array([period,0.])
            if xy[-1,0]<xy[0,0]:xy=xy[::-1].copy()
            beads=unary_union([LineString(xy+np.array([k*period,0.])).buffer(w/2,quad_segs=16) for k in (-1,0,1)])
            gain=residual.intersection(beads).area
            if gain>1e-10 and (best is None or gain>best[0]):best=(gain,xy,w,beads)
        if best is None:break
        _,xy,w,beads=best;paths.append((xy,'wall',float(w)));residual=residual.difference(beads);added+=1
    if added:audit.emit('annular_vector_gap_repaired','Filled a printable periodic gap using exact continuous clearance',data={'paths':added,'remaining_area_mm2':float(residual.area)})
    return residual


def angular_component_order(paths, target, period):
    """Complete each disconnected island before moving to the next azimuth.

    Merge seam-adjacent polygons using periodic connectivity. For a connected
    ring, retain the existing wall/row order. Do not rotate, split or reverse
    closed paths and never reorder the radial layer dependency.
    """
    parts=polygons(target)
    if len(parts)<2:return paths
    parents=list(range(len(parts)))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    left=[i for i,p in enumerate(parts) if p.bounds[0]<=1e-7]
    right=[i for i,p in enumerate(parts) if p.bounds[2]>=period-1e-7]
    for i in left:
        for j in right:
            if parts[i].distance(translate(parts[j],xoff=-period))<=1e-7:parents[root(j)]=root(i)
    groups={}
    for i,p in enumerate(parts):groups.setdefault(root(i),[]).append(p)
    if len(groups)<2:return paths
    order=sorted(groups,key=lambda i:min(p.bounds[0] for p in groups[i]))
    rank={i:j for j,i in enumerate(order)}
    def key(item):
        p=item[0];q=Point(float(p[0,0]%period),float(p[0,1]));
        # A seam endpoint can be represented on either side.
        i=min(range(len(parts)),key=lambda i:min(parts[i].distance(translate(q,xoff=k*period)) for k in (-1,0,1)))
        return rank[root(i)]
    return sorted(paths,key=key)
