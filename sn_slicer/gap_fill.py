"""Library medial axes propose gap paths; exact GEOS clearance bounds widths.

New code, not extracted from main.ipynb. This pass generates geometry only;
ordinary kinematics, support and collision validation still apply downstream.
"""
import numpy as np
from shapely import contains_xy
from shapely.errors import GEOSException
from shapely.geometry import LineString
from shapely.ops import unary_union

from .audit import PlanningError
from .geometry import polygons
from .math3d import PATH_POSITION_EPSILON


MAX_GAP_PATCH_AXIS_PIXELS = 1_000_000
MAX_GAP_PATCH_PIXELS = 2_000_000
MAX_GAP_SECTION_PIXELS = 10_000_000


def _chains(skeleton):
    sites=set(map(tuple,np.argwhere(skeleton)))
    graph={p:set() for p in sites}
    for y,x in sites:
        for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
            q=(y+dy,x+dx)
            if q not in sites:continue
            if dy and dx and ((y,x+dx) in sites or (y+dy,x) in sites):continue
            graph[(y,x)].add(q);graph[q].add((y,x))
    edges={tuple(sorted((p,q))) for p,near in graph.items() for q in near}
    starts=sorted(p for p in graph if len(graph[p])!=2)+sorted(graph)
    for start in starts:
        for next_site in sorted(graph[start]):
            edge=tuple(sorted((start,next_site)))
            if edge not in edges:continue
            chain=[start,next_site];edges.remove(edge)
            while len(graph[chain[-1]])==2 and chain[-1]!=start:
                options=graph[chain[-1]]-{chain[-2]}
                other=next(iter(options));edge=tuple(sorted((chain[-1],other)))
                if edge not in edges:break
                edges.remove(edge);chain.append(other)
            yield np.asarray(chain)


def gap_paths(target,existing,settings,audit):
    """Return XY chains and constant-per-segment widths inside intended solid."""
    from skimage.morphology import medial_axis
    width=settings.line_width;minimum=width*settings.gap_min_width_ratio
    lines=[LineString(p.points[:,:2]) for p in existing if len(p.points)>1]
    repaired=False
    try:
        footprints=[line.buffer(width/2,quad_segs=16) for line in lines]
        residual=target.difference(unary_union(footprints)) if footprints else target
    except GEOSException as original:
        # Buffering a nearly self-touching polyline can return an invalid
        # polygon. The swept disk along it is the union of the disks swept
        # along each straight edge. Subtract these convex capsules in turn.
        residual=target
        try:
            for line in lines:
                coords=np.asarray(line.coords)
                for start,end in zip(coords[:-1],coords[1:]):
                    audit.checkpoint()
                    if np.array_equal(start,end):
                        continue
                    capsule=LineString([start,end]).buffer(width/2,quad_segs=16)
                    residual=residual.difference(capsule)
        except GEOSException as exc:
            raise PlanningError('GAP_FOOTPRINT_TOPOLOGY','Could not resolve the deposited path footprints in this section.',
                                initial_error=str(original), capsule_error=str(exc)) from exc
        repaired=True
        audit.emit('gap_footprint_recovery','Rebuilt gap clearance from individual deposition segments',
                   data={'paths':len(lines),'original_error':str(original)})
    pitch=min(width/16,settings.chord_tolerance*.5)
    output=[];pixel_count=0;output_points=0
    for patch in polygons(residual):
        audit.checkpoint()
        if patch.area<minimum**2*.5:continue
        narrow=patch.buffer(-minimum*.49).is_empty
        # A residual strip narrower than one bead may still receive one
        # minimum-width bead when that complete bead footprint lies inside the
        # intended solid target.  A target narrower than the bead is skipped.
        if narrow and target.buffer(-minimum*.5).is_empty:continue
        xmin,ymin,xmax,ymax=patch.bounds
        with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
            dimensions=np.ceil(np.array([ymax-ymin,xmax-xmin])/pitch)+4
        if (not np.isfinite(dimensions).all()
                or np.any(dimensions>MAX_GAP_PATCH_AXIS_PIXELS)
                or np.prod(dimensions)>MAX_GAP_PATCH_PIXELS):
            if narrow:continue  # Optional narrow slivers must not fail the layer.
            raise PlanningError('GAP_PIXEL_LIMIT','An adaptive gap exceeds the bounded raster budget',dimensions=dimensions,pitch_mm=pitch)
        shape=dimensions.astype(int);pixels=int(np.prod(shape))
        if pixel_count+pixels>MAX_GAP_SECTION_PIXELS:
            if narrow:continue  # Keep the mandatory gap raster budget authoritative.
            raise PlanningError('GAP_PIXEL_LIMIT','Adaptive gaps exceed the total section raster budget',pixels=pixel_count)
        pixel_count+=pixels
        origin=np.array([xmin,ymin])-1.5*pitch
        ys=origin[1]+np.arange(shape[0])*pitch;xs=origin[0]+np.arange(shape[1])*pitch
        mask=contains_xy(patch,xs[None,:],ys[:,None])
        skeleton,distance=medial_axis(mask,return_distance=True,rng=0)
        skeleton &= 2*distance*pitch >= (minimum*.15 if narrow else minimum)
        if np.count_nonzero(skeleton)>50000:
            raise PlanningError('GAP_SKELETON_LIMIT','An adaptive gap exceeds the skeleton work budget')
        for chain in _chains(skeleton):
            xy=origin+chain[:,::-1]*pitch
            if len(xy)<2:continue
            # GEOS simplification is only a proposal. Every retained segment
            # gets an exact continuous clearance test against the true patch.
            simplified=np.asarray(LineString(xy).simplify(settings.chord_tolerance*.5).coords)
            # Retain width changes on straight axes: an endpoint's clearance
            # must not determine the bead width along an entire long rib.
            dense=[]
            for a,b in zip(simplified[:-1],simplified[1:]):
                count=max(1,int(np.ceil(np.linalg.norm(b-a)/(width*.25))))
                dense.extend(a+np.linspace(0,1,count,endpoint=False)[:,None]*(b-a))
            simplified=np.vstack([*dense,simplified[-1]])
            points=[];widths=[]
            for a,b in zip(simplified[:-1],simplified[1:]):
                line=LineString([a,b]);clearance=float(line.distance(patch.boundary))
                if repaired:
                    # Bound the finished bead against the original continuous
                    # toolpath radii as well as the polygonal proposal.
                    clearance=min(clearance, line.distance(target.boundary),
                                  min(previous.distance(line) for previous in lines)-width/2)
                value=min(width,2*clearance*(1-1e-10))
                if narrow and value<minimum*(1-1e-8):
                    # Use one minimum-width bead only when the full bead
                    # footprint is contained in the intended target.  The
                    # residual strip cannot widen the part outside its solid.
                    if target.covers(line.buffer(minimum*.5,quad_segs=32)):
                        value=minimum
                if (not target.covers(line.buffer(minimum*.5,quad_segs=32))
                        or value<minimum*(1-1e-8) or line.length<PATH_POSITION_EPSILON):
                    if widths:output.append((np.asarray(points),np.asarray(widths)))
                    points=[];widths=[];continue
                if not points:points=[a]
                before=points[-1]-points[-2] if widths else np.zeros(2)
                after=b-points[-1]
                if (not repaired and widths and abs(widths[-1]-value)<1e-10 and np.dot(before,after)>0
                        and abs(before[0]*after[1]-before[1]*after[0])<1e-12*min(np.linalg.norm(before),np.linalg.norm(after))
                        and patch.covers(LineString([points[-2],b]))
                        and 2*LineString([points[-2],b]).distance(patch.boundary)>=min(value,widths[-1])):
                    points[-1]=b
                    widths[-1]=min(widths[-1],value)
                else:points.append(b);widths.append(value)
            if widths:output.append((np.asarray(points),np.asarray(widths)))
            output_points+=len(simplified)
            if output_points>100000:
                raise PlanningError('GAP_PATH_LIMIT','Adaptive gap proposals exceed the section point budget',points=output_points)
    # A chain shorter than the chord resolution is a sub-resolution dot: it
    # adds no meaningful material and can leave a tiny unsupported bead on a
    # newly appeared corner. Drop such decorative fragments before audit.
    output = [(points, widths) for points, widths in output
              if float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1))) >= settings.chord_tolerance]
    audit.emit('adaptive_gap_fill','Prepared variable-width paths inside omitted solid regions',
        data={'paths':len(output),'residual_area_mm2':float(residual.area),'pixel_count':pixel_count,
              'raster_pitch_mm':pitch,'minimum_width_mm':minimum,'maximum_width_mm':width},
        math={'proposal':'scikit-image medial_axis, deterministic rng=0',
              'acceptance':'w_segment <= 2*distance(entire segment, exact residual boundary); residual covers segment; a narrow residual strip may use one minimum-width bead only when its complete footprint is covered by the intended target',
              'volume':'V_segment=segment_length*layer_thickness*w_segment',
              'paths':[{'xy':p,'widths':w} for p,w in output]})
    return output
