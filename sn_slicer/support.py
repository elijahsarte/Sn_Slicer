"""Deposition support checked against material already placed in part coordinates."""

from .performance import timed
from dataclasses import dataclass

import numpy as np
import trimesh
from shapely import STRtree, contains_xy, points as geometry_points, distance as geometry_distance, multipoints, convex_hull
from shapely.geometry import MultiPoint,Point,LineString

from .audit import PlanningError
from .geometry import section
from .math3d import transform_points, unit


_BOX_CORNERS=np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])
_BOX_EDGES=np.array([(a,b) for a in range(8) for b in range(a+1,8)
                     if np.count_nonzero(_BOX_CORNERS[a]!=_BOX_CORNERS[b])==1])
_CAP_ANGLES=np.r_[np.linspace(-np.pi/2,np.pi/2,33),np.linspace(-np.pi/2,np.pi/2,33)+np.pi]
_CAP_SIGNS=np.r_[np.ones(33),-np.ones(33)]
_CAP_IDS=np.arange(66)
_CAP_EDGES=np.vstack((np.c_[_CAP_IDS,(_CAP_IDS+1)%66],
                      np.c_[_CAP_IDS+66,(_CAP_IDS+1)%66+66],np.c_[_CAP_IDS,_CAP_IDS+66]))


def _slab_lateral_distances(centers,axes,halves,point,normal,tolerance,capsule=False):
    """Batch the existing clipped-prism geometry; no envelope is enlarged."""
    count=len(centers)
    if not count:return np.empty(0)
    if capsule:
        xy=np.stack((halves[:,0,None]*_CAP_SIGNS+halves[:,1,None]*np.cos(_CAP_ANGLES),
                     halves[:,1,None]*np.sin(_CAP_ANGLES)),axis=2)
        low=np.concatenate((xy,-np.broadcast_to(halves[:,None,2:3],(count,66,1))),axis=2)
        high=np.concatenate((xy,np.broadcast_to(halves[:,None,2:3],(count,66,1))),axis=2)
        local=np.concatenate((low,high),axis=1);edges=_CAP_EDGES
    else:local=_BOX_CORNERS[None,:,:]*halves[:,None,:];edges=_BOX_EDGES
    vertices=np.einsum('nvi,nji->nvj',local,axes)+(centers-point)[:,None,:]
    axial=vertices@normal;selected=[vertices];valid=[np.abs(axial)<=tolerance+1e-12]
    a,b=edges.T;denominator=axial[:,b]-axial[:,a]
    for plane in (-tolerance,tolerance):
        fractions=np.divide(plane-axial[:,a],denominator,out=np.full_like(denominator,np.nan),where=np.abs(denominator)>1e-14)
        valid.append((fractions>=0.)&(fractions<=1.))
        selected.append(vertices[:,a]+fractions[:,:,None]*(vertices[:,b]-vertices[:,a]))
    selected=np.concatenate(selected,axis=1);valid=np.concatenate(valid,axis=1)
    first=unit(np.cross(normal,np.eye(3)[np.argmin(abs(normal))]));second=np.cross(normal,first)
    rows,columns=np.nonzero(valid)
    if not len(rows):return np.full(count,np.inf)
    projected=selected[rows,columns]@np.column_stack((first,second))
    groups=multipoints(projected,indices=rows,out=np.full(count,None,dtype=object))
    distances=geometry_distance(convex_hull(groups),Point(0.,0.))
    return np.where(np.isfinite(distances),distances,np.inf)


def bead_extent(axes,half):
    """Exact AABB of a flat extrusion with circular end joins."""
    return (half[..., 0, None]*np.abs(axes[..., :, 0])
            + half[..., 1, None]*np.sqrt(axes[..., :, 0]**2+axes[..., :, 1]**2)
            + half[..., 2, None]*np.abs(axes[..., :, 2]))


def _capsule_projection(components, halves):
    return (halves[:, 0]*abs(components[:, 0])
            + halves[:, 1]*np.linalg.norm(components[:, :2], axis=1)
            + halves[:, 2]*abs(components[:, 2]))


def _possible_slab_contacts(centers, axes, halves, point, normal, axial, extent, radius, tolerance):
    """Reject only capsules separated from the finite contact cylinder."""
    offsets = centers-point
    lateral = offsets-axial[:, None]*normal
    distances = np.linalg.norm(lateral, axis=1)
    # Cover both the clipping epsilon and roundoff at the model's scale.
    pad = 1e-12+64*np.finfo(float).eps*(np.linalg.norm(offsets, axis=1)+halves.sum(axis=1)+radius)
    axis_overlap = np.abs(axial) <= extent+tolerance+pad
    direction = np.divide(lateral, distances[:, None], out=np.zeros_like(lateral), where=distances[:, None] > 0.)
    projected = np.einsum('nji,nj->ni', axes, direction)
    alignment = abs(direction@normal)
    projected_distance = abs(np.einsum('ni,ni->n', offsets, direction))
    return axis_overlap & (projected_distance <= _capsule_projection(projected, halves)+radius+tolerance*alignment+pad)


def _capsule_slab_lateral_distance(center,axes,half,point,normal,tolerance):
    """Conservative inscribed round-cap prism, with a bounded radial deficit.

    The common nearest-point test below is analytic. This fallback only adds
    witnesses inside the real capsule: 64 circle sides have radial deficit
    r*(1-cos(pi/64)), never an expanded support envelope.
    """
    right=np.linspace(-np.pi/2,np.pi/2,33);left=right+np.pi
    angles=np.r_[right,left]
    xy=np.c_[np.r_[np.full(33,half[0]),np.full(33,-half[0])]+half[1]*np.cos(angles),half[1]*np.sin(angles)]
    count=len(xy);local=np.vstack((np.c_[xy,np.full(count,-half[2])],np.c_[xy,np.full(count,half[2])]))
    vertices=local@axes.T+(center-point);axial=vertices@normal
    ids=np.arange(count);next_id=(ids+1)%count
    edges=np.vstack((np.c_[ids,next_id],np.c_[ids+count,next_id+count],np.c_[ids,ids+count]))
    selected=[vertices[np.abs(axial)<=tolerance+1e-12]];a,b=edges.T;denominator=axial[b]-axial[a]
    for plane in (-tolerance,tolerance):
        t=np.divide(plane-axial[a],denominator,out=np.full(len(a),np.nan),where=np.abs(denominator)>1e-14)
        valid=(t>=0.)&(t<=1.)
        selected.append(vertices[a[valid]]+t[valid,None]*(vertices[b[valid]]-vertices[a[valid]]))
    clipped=np.vstack(selected)
    if not len(clipped):return float('inf')
    first=unit(np.cross(normal,np.eye(3)[np.argmin(abs(normal))]));second=np.cross(normal,first)
    return float(MultiPoint(np.c_[clipped@first,clipped@second]).convex_hull.distance(Point(0.,0.)))


def _build_planar_tree(layer):
    count = len(layer['centerlines'])
    layer['tree'] = STRtree(layer['centerlines'])
    layer['array'] = np.asarray(layer['centerlines'], dtype=object)
    radii = np.asarray(layer['radii'], dtype=float)
    layer['radii_array'] = radii
    layer['radii_prefix_max'] = np.maximum.accumulate(radii) if len(radii) else radii
    layer['built_count'] = count
    return layer['tree']


def _planar_tree(layer):
    if layer.get('tree') is None or layer.get('built_count', 0) != len(layer['centerlines']):
        return _build_planar_tree(layer)
    return layer['tree']


def _planar_layer_view(layer, limit):
    """Return an up-to-date STRtree prefix plus any unindexed tail up to limit.

    Rebuilding only when the append-only tail grows beyond a bounded fraction
    turns repeated per-segment layer checks from O(N^2) into O(N log N) while
    preserving exact segment identities and frozen prefix limits.
    """
    total = len(layer['centerlines'])
    built = layer.get('built_count', 0)
    if layer.get('tree') is None or built > total:
        _build_planar_tree(layer)
        built = len(layer['centerlines'])
    elif total - built > max(128, min(512, built // 4)):
        _build_planar_tree(layer)
        built = len(layer['centerlines'])
    indexed = min(limit, built)
    tail_count = max(0, limit - indexed)
    if indexed:
        half_width = layer['radii_array'][:indexed]
        max_width = float(layer['radii_prefix_max'][indexed - 1])
    else:
        half_width = np.empty(0, dtype=float)
        max_width = 0.0
    tail_lines = np.asarray(layer['centerlines'][indexed:limit], dtype=object) if tail_count else None
    tail_radii = np.asarray(layer['radii'][indexed:limit], dtype=float) if tail_count else None
    return layer['tree'], layer['array'], indexed, half_width, max_width, tail_lines, tail_radii


def _box_slab_lateral_distance(center,axes,half,point,normal,tolerance):
    """Exact lateral distance to an oriented box clipped by an axial slab.

    The vertices of a clipped box are retained box corners and intersections of
    its twelve edges with either slab plane. Their projected convex hull is
    exactly the projection of the clipped convex solid. This tests existence
    of a contact witness; an unconstrained nearest 3D point cannot do so.
    """
    vertices=(_BOX_CORNERS*half)@axes.T+(center-point)
    axial=vertices@normal
    selected=[vertices[np.abs(axial)<=tolerance+1e-12]]
    a,b=_BOX_EDGES.T;denominator=axial[b]-axial[a]
    for plane in (-tolerance,tolerance):
        t=np.divide(plane-axial[a],denominator,out=np.full(len(a),np.nan),where=np.abs(denominator)>1e-14)
        valid=(t>=0.)&(t<=1.)
        selected.append(vertices[a[valid]]+t[valid,None]*(vertices[b[valid]]-vertices[a[valid]]))
    clipped=np.vstack(selected)
    if not len(clipped):return float('inf')
    basis=np.eye(3)[np.argmin(np.abs(normal))]
    first=unit(np.cross(normal,basis));second=np.cross(normal,first)
    projected=np.c_[clipped@first,clipped@second]
    return float(MultiPoint(projected).convex_hull.distance(Point(0.,0.)))


@dataclass
class SupportedPath:
    bridges: list
    samples: int
    anchors: list


def _unsupported_runs(supported):
    missing = np.flatnonzero(~supported)
    return [(int(group[0]), int(group[-1])) for group in
            np.split(missing, np.flatnonzero(np.diff(missing) > 1)+1) if len(group)]


def _path_location(context):
    if 'first_instruction' in context:
        return f"Saved instructions {context['first_instruction']:,}–{context['last_instruction']:,}"
    location = [context['chunk']] if context.get('chunk') else []
    if context.get('layer', -1) >= 0:
        location.append(f"layer {context['layer']+1}")
    if context.get('contour', -1) >= 0:
        location.append(f"path {context['contour']+1}")
    return ', '.join(location) or 'Deposition path'


def _new_spatial_index(entries=None):
    # Native R-tree remains the production default. A caller can explicitly
    # supply a compatible read-only index for independently audited fixtures.
    from rtree import index as spatial_index
    props=spatial_index.Property(dimension=3)
    return spatial_index.Index(properties=props) if entries is None else spatial_index.Index(entries,properties=props)


class MaterialSupport:
    """Sample bead undersides against prior oriented beads and the real bed.

    Same-layer material can anchor a short, explicitly bounded infill bridge.
    It cannot support an endlessly extending wall or a floating contour.
    """
    def __init__(self, settings, bed_mesh, *, bead_index=None):
        self.settings = settings
        self.bed = section(bed_mesh, -1e-5) if bed_mesh is not None else None
        self.index = _new_spatial_index() if bead_index is None else bead_index
        self.beads = []
        self._geometry_cache={'owner':id(self.beads),'count':0,'arrays':None}
        self.substrates = []
        self.tolerance = min(.03, settings.layer_height*.05)
        self.spacing = min(settings.line_width, settings.layer_height)/2
        self.planar_layers = {}
        self._contacts_cache = None
        self.bulk_loading = False
        self._bead_limit = None
        self._planar_limits = None

    def geometry_arrays(self,indices,checkpoint=None):
        """Exact array copies of append-only beads, preserving frozen prefixes.

        Pack each bead once rather than rebuilding its three arrays for every
        nearby tool pose. Power-of-two capacity bounds allocation/copy work;
        frozen views share storage but can never query a future bead id.
        """
        indices=np.asarray(indices,dtype=np.intp)
        limit=len(self.beads) if self._bead_limit is None else self._bead_limit
        if indices.ndim!=1 or (len(indices) and (indices.min()<0 or indices.max()>=limit)):
            raise ValueError('Bead array query leaves the permitted material prefix')
        if not len(indices):return np.empty((0,3)),np.empty((0,3,3)),np.empty((0,3))
        # A private edge trial shares the immutable, already-packed prefix.
        # Only its private suffix is gathered, so every speculative re-arrival
        # need not repack hundreds of thousands of accepted beads.
        prefix=getattr(self,'_geometry_prefix',None)
        if prefix is not None:
            owner,boundary=prefix
            old=indices<boundary
            if old.all():return owner.geometry_arrays(indices,checkpoint)
            if not old.any():return tuple(np.asarray(a) for a in zip(*(self.beads[int(i)] for i in indices)))
            result=(np.empty((len(indices),3)),np.empty((len(indices),3,3)),np.empty((len(indices),3)))
            for target,values in zip(result,owner.geometry_arrays(indices[old],checkpoint)):target[old]=values
            for target,values in zip(result,zip(*(self.beads[int(i)] for i in indices[~old]))):target[~old]=values
            return result
        cache=self._geometry_cache
        if cache['owner']!=id(self.beads) or cache['count']>len(self.beads):
            cache={'owner':id(self.beads),'count':0,'arrays':None};self._geometry_cache=cache
        required=len(self.beads);arrays=cache['arrays'];count=cache['count']
        if arrays is None or len(arrays[0])<required:
            capacity=max(64,1<<(required-1).bit_length())
            new=(np.empty((capacity,3)),np.empty((capacity,3,3)),np.empty((capacity,3)))
            if arrays is not None:
                for target,old in zip(new,arrays):target[:count]=old[:count]
            cache['arrays']=arrays=new
        for first in range(count,required,4096):
            if checkpoint is not None:checkpoint()
            last=min(required,first+4096);beads=self.beads[first:last]
            for array,part in zip(arrays,zip(*beads)):array[first:last]=np.asarray(part)
            cache['count']=last
        return tuple(array[indices] for array in arrays)

    def frozen(self):
        """Read-only earlier-material view, independent of path subdivision.

        Share the append-only bead/index storage, but filter every query by
        its original prefix. Copy only eight optional planar-cache records.
        New deposits remain collision obstacles without becoming substrate
        for the wall/fill path currently being constructed.
        """
        import copy
        result=copy.copy(self)
        result._bead_limit=len(self.beads) if self._bead_limit is None else self._bead_limit
        result.planar_layers={key:dict(layer) for key,layer in self.planar_layers.items()}
        result._planar_limits={key:len(layer['radii']) if self._planar_limits is None else self._planar_limits[key]
                               for key,layer in result.planar_layers.items()}
        result.substrates=list(self.substrates)
        return result

    def add(self, start, end, normal, thickness, width=None):
        if self._bead_limit is not None:raise ValueError('Cannot deposit into a frozen support reference')
        direction = np.asarray(end)-start
        length = np.linalg.norm(direction)
        if length < 1e-8:
            return
        tangent = direction/length
        up = np.asarray(normal)-tangent*np.dot(normal, tangent)
        if np.linalg.norm(up) < 1e-8 or not np.isfinite(up).all():
            raise PlanningError('SUPPORT_BUILD_NORMAL', 'A deposition move has no resolved transverse bead direction.')
        up = unit(up)
        if tangent.shape == (3,) and tangent.dtype == np.float64:
            x,y,z=up; a,b,c=tangent
            sideways=np.array((y*c-z*b,z*a-x*c,x*b-y*a))
        else:
            sideways=np.cross(up,tangent)
        if tangent.shape == (3,) and tangent.dtype == np.float64:
            axes=np.empty((3,3));axes[:,0]=tangent;axes[:,1]=sideways;axes[:,2]=up
        else:
            axes = np.column_stack((tangent, sideways, up))
        half = np.array([length/2, (self.settings.line_width if width is None else width)/2, thickness/2])
        center = (np.asarray(start)+end)/2-up*thickness/2
        if not self.bulk_loading:
            extent = bead_extent(axes, half)
            self.index.insert(len(self.beads), tuple(center-extent)+tuple(center+extent))
        self.beads.append((center, axes, half))
        if self.bulk_loading:return
        if np.array_equal(up, [0., 0., 1.]) and start[2] == end[2]:
            # Horizontal flattened capsules admit exact centerline distances
            # plus radius. No polygonal approximation to circular joins.
            # Index accepted material, never the source solid's ideal outline.
            a, b = np.asarray(start)[:2], np.asarray(end)[:2]
            key=(float(start[2]),float(thickness));layer=self.planar_layers.get(key)
            if layer is None:
                layer={'centerlines': [], 'radii': [], 'tree': None, 'built_count': 0};self.planar_layers[key]=layer
            layer['centerlines'].append(LineString([a,b]));layer['radii'].append(float(half[1]))
            if len(self.planar_layers) > 8:
                self.planar_layers.pop(next(iter(self.planar_layers)))

    def finish_bulk_load(self):
        if self._bead_limit is not None:raise ValueError('Cannot rebuild a frozen support reference')
        if self.beads:
            def entries():
                for first in range(0, len(self.beads), 4096):
                    centers, axes, halves = map(np.asarray, zip(*self.beads[first:first+4096]))
                    extents = bead_extent(axes, halves)
                    boxes = np.concatenate((centers-extents, centers+extents), axis=1)
                    for index, box in enumerate(boxes, first):
                        yield index, box, None
            replacement=_new_spatial_index(entries())
            self.index.close();self.index=replacement
        self.planar_layers.clear()
        self.bulk_loading=False

    def _contact_neighbourhoods(self, probes, normals, radii):
        """Yield exact R-tree AABB hits in bounded batches."""
        extent = (radii[:, None]*np.sqrt(np.maximum(0., 1-normals*normals))
                  + self.tolerance*np.abs(normals) + 1e-12)
        low, high = probes-extent, probes+extent
        bulk = getattr(self.index, 'intersection_v', None)
        for start in range(0, len(low), 64):
            lows, highs = low[start:start+64], high[start:start+64]
            if bulk is None or len(lows) < 4:
                for a, b in zip(lows, highs):
                    yield list(self.index.intersection(tuple(a)+tuple(b)))
            else:
                ids, counts = bulk(lows, highs)
                offset = 0
                for count in counts:
                    end = offset+int(count)
                    yield ids[offset:end]
                    offset = end

    def visible_planar_layers(self):
        """Only unrestricted prefixes can use anonymous cached centerlines."""
        if getattr(self, '_bead_range', None) is not None or getattr(self, '_bead_ranges', None) is not None:
            return ()
        return self.planar_layers.items()

    def _visible_ids(self, ids):
        if (self._bead_limit is None
                and getattr(self, '_bead_range', None) is None
                and getattr(self, '_bead_ranges', None) is None):
            return ids
        if self._bead_limit is not None:
            ids = [j for j in ids if j < self._bead_limit]
        interval = getattr(self, '_bead_range', None)
        if interval is not None:
            ids = [j for j in ids if interval[0] <= j < interval[1]]
        intervals = getattr(self, '_bead_ranges', None)
        if intervals is not None:
            ids = [j for j in ids if any(start <= j < end for start, end in intervals)]
        return ids

    @timed('support.contacts')
    def contacts(self, points, normals, thickness, anchors=False):
        points, normals = np.asarray(points), unit(np.asarray(normals))
        heights = np.broadcast_to(thickness, (len(points),))
        cache = self._contacts_cache
        cache_key = None
        if cache is not None and len(points) == 1:
            cache_key = (points[0].tobytes(), normals[0].tobytes(),
                         float(heights[0]), bool(anchors))
            hit = cache.get(cache_key)
            if hit is not None:
                return hit.copy()
        probes = points-normals*heights[:, None]*(.5 if anchors else 1.)
        supported = np.zeros(len(points), dtype=bool)
        if self.bed is not None:
            supported |= ((probes[:, 2] >= -self.tolerance) & (probes[:, 2] <= self.tolerance)
                          & contains_xy(self.bed, probes[:, 0], probes[:, 1]))
        allowance = heights*np.tan(np.deg2rad(self.settings.max_overhang))
        if not anchors:
            vertical = np.all(normals == [0., 0., 1.], axis=1)
            if vertical.any():
                z_vals = probes[vertical, 2]
                z_min, z_max = float(z_vals.min()), float(z_vals.max())
                for (top, height), layer in self.visible_planar_layers():
                    if top + self.tolerance < z_min or top - height/2 - self.tolerance > z_max:
                        continue
                    limit=len(layer['radii']) if self._planar_limits is None else self._planar_limits.get((top,height),0)
                    if not limit:continue
                    eligible = (~supported & vertical & (probes[:, 2] >= top-height/2-self.tolerance)
                                & (probes[:, 2] <= top+self.tolerance))
                    if not eligible.any():
                        continue
                    tree, array, indexed, half_width, max_width, tail_lines, tail_radii = _planar_layer_view(layer, limit)
                    selected = np.flatnonzero(eligible)
                    # Bounded batches; dwithin finds every potentially qualifying
                    # variable-radius segment before exact analytic distance.
                    for start in range(0, len(selected), 512):
                        batch = selected[start:start+512]
                        radii = allowance[batch]+self.tolerance
                        queries=geometry_points(probes[batch,:2])
                        if indexed:
                            matches=tree.query(queries,predicate='dwithin',distance=radii+max_width)
                            matches=matches[:,matches[1]<indexed]
                            if matches.shape[1]:
                                distances=geometry_distance(queries[matches[0]],array[matches[1]])
                                valid=distances<=radii[matches[0]]+half_width[matches[1]]
                                supported[batch[matches[0,valid]]]=True
                        if tail_lines is not None:
                            rem = np.flatnonzero(~supported[batch])
                            if len(rem) >= 4:
                                from shapely import get_coordinates
                                coords = get_coordinates(tail_lines).reshape(-1, 2, 2)
                                sa, sb = coords[:, 0, :], coords[:, 1, :]
                                ab = sb - sa
                                len2 = np.sum(ab * ab, axis=1)
                                rem_xy = probes[batch[rem], :2]
                                apx = rem_xy[:, 0:1] - sa[None, :, 0]
                                apy = rem_xy[:, 1:2] - sa[None, :, 1]
                                dot = apx * ab[None, :, 0] + apy * ab[None, :, 1]
                                u = np.clip(np.divide(dot, len2[None, :], out=np.zeros_like(dot), where=len2[None, :] > 0.), 0., 1.)
                                dx = apx - u * ab[None, :, 0]
                                dy = apy - u * ab[None, :, 1]
                                d = np.sqrt(dx * dx + dy * dy)
                                lim = radii[rem, None] + tail_radii[None, :]
                                sure = np.any(d <= lim - 1e-11, axis=1)
                                maybe = (~sure) & np.any(d <= lim + 1e-11, axis=1)
                                if sure.any():
                                    supported[batch[rem[sure]]] = True
                                if maybe.any():
                                    m_rem = rem[maybe]
                                    md = geometry_distance(queries[m_rem, None], tail_lines[None, :])
                                    supported[batch[m_rem]] |= np.any(md <= radii[m_rem, None] + tail_radii[None, :], axis=1)
                            elif len(rem):
                                rem_queries = queries[rem]
                                rem_radii = radii[rem]
                                distances = geometry_distance(rem_queries[:, None], tail_lines[None, :])
                                supported[batch[rem]] |= np.any(distances <= rem_radii[:, None] + tail_radii[None, :], axis=1)
        pending = np.flatnonzero(~supported)
        if not len(pending):
            if cache_key is not None:
                cache[cache_key] = supported.copy()
            return supported
        radii = np.full(len(pending), self.settings.line_width/2) if anchors else allowance[pending]
        radii += self.tolerance
        neighborhoods = self._contact_neighbourhoods(probes[pending], normals[pending], radii)
        for i, radius, ids in zip(pending, radii, neighborhoods):
            p, n = probes[i], normals[i]
            ids = self._visible_ids(ids)
            if len(ids):
                centers,axes,halves = self.geometry_arrays(ids)
                local = np.einsum('nji,nj->ni', axes, p-centers)
                # Exact Euclidean closest points on capsule x height-interval.
                middle=np.zeros((len(local),2));middle[:,0]=np.clip(local[:,0],-halves[:,0],halves[:,0])
                offset=local[:,:2]-middle;length=np.linalg.norm(offset,axis=1)
                fraction=np.minimum(1.,np.divide(halves[:,1],length,out=np.ones(len(length)),where=length>1e-15))
                close_local=np.empty((len(local),3));close_local[:,:2]=middle+fraction[:,None]*offset
                close_local[:,2]=np.clip(local[:,2],-halves[:,2],halves[:,2])
                closest = centers+np.einsum('nij,nj->ni', axes, close_local)
                delta = p-closest
                axial = delta @ n
                lateral = np.linalg.norm(delta-axial[:, None]*n, axis=1)
                # A bead's centre is not its supporting surface. Centre-side
                # rejection changed contact when an identical solid was split
                # or coalesced. Reject only if its ENTIRE capsule prism lies
                # above the contact slab; exact witnesses still decide below.
                projection=np.einsum('nji,j->ni',axes,n)
                extent = _capsule_projection(projection, halves)
                center_axial = (centers-p) @ n
                below = center_axial-extent <= self.tolerance
                valid = (np.abs(axial) <= self.tolerance) & (lateral <= radius) & (below | anchors)
                supported[i] = np.any(valid)
                if not supported[i]:
                    # A tilted box can cross the contact slab even though its
                    # unconstrained nearest point lies above/below that slab.
                    # Preserve the same axial/lateral limits and below rule;
                    # solve the actual contact-existence problem on fallback.
                    possible = _possible_slab_contacts(centers, axes, halves, p, n, center_axial,
                                                       extent, radius, self.tolerance)
                    candidates=np.flatnonzero((below | anchors) & possible)
                    for offset in range(0,len(candidates),64):
                        batch=candidates[offset:offset+64]
                        bc, ba, bh = centers[batch], axes[batch], halves[batch]
                        box=_slab_lateral_distances(bc,ba,bh,p,n,self.tolerance)
                        if np.any(box<=radius):supported[i]=True;break
                        t_vec = ba[:, :, 0]
                        cap_r = np.hypot(bh[:, 1], bh[:, 2])
                        pad = 1e-9 + 64 * np.finfo(float).eps * (np.linalg.norm(bc - p, axis=1) + bh.sum(axis=1) + radius)
                        c_pos = bc + bh[:, 0:1] * t_vec - p
                        ax_p = c_pos @ n
                        lat_p = np.linalg.norm(c_pos - ax_p[:, None] * n, axis=1)
                        c_neg = bc - bh[:, 0:1] * t_vec - p
                        ax_n = c_neg @ n
                        lat_n = np.linalg.norm(c_neg - ax_n[:, None] * n, axis=1)
                        lim_ax = cap_r + self.tolerance + pad
                        lim_lat = cap_r + radius + self.tolerance + pad
                        cap_mask = ((np.abs(ax_p) <= lim_ax) & (lat_p <= lim_lat)) | ((np.abs(ax_n) <= lim_ax) & (lat_n <= lim_lat))
                        if cap_mask.any():
                            caps=_slab_lateral_distances(bc[cap_mask],ba[cap_mask],bh[cap_mask],p,n,self.tolerance,capsule=True)
                            if np.any(caps<=radius):supported[i]=True;break
        for mesh in self.substrates:
            missing = np.flatnonzero(~supported)
            if not len(missing):
                break
            bounds = mesh.bounds
            pts = probes[missing]
            margins = allowance[missing] + self.tolerance + 1e-12
            near = np.all((pts >= bounds[0] - margins[:, None]) & (pts <= bounds[1] + margins[:, None]), axis=1)
            if not near.any():
                continue
            target_idx = missing[near]
            target_pts = pts[near]
            # Chunk tests explicitly assume completed parent solids.
            closest, distance, _ = trimesh.proximity.closest_point(mesh, target_pts)
            delta=target_pts-closest
            axial=np.sum(delta*normals[target_idx],axis=1)
            lateral=np.linalg.norm(delta-axial[:,None]*normals[target_idx],axis=1)
            contact=(np.abs(axial)<=self.tolerance) & (lateral<=allowance[target_idx]+self.tolerance)
            supported[target_idx] |= contact
            inside_candidates = target_idx[~contact]
            if len(inside_candidates):
                ipts = probes[inside_candidates]
                in_box = np.all((ipts >= bounds[0] - 1e-12) & (ipts <= bounds[1] + 1e-12), axis=1)
                if in_box.any():
                    from .proximity import ray_membership
                    supported[inside_candidates[in_box]] |= ray_membership(mesh, ipts[in_box], None)
        if cache_key is not None:
            cache[cache_key] = supported.copy()
        return supported

    def normal_proposals(self,point,reference,height,limit=24,audit=None):
        """Compatibility list view of the lazily checked geometric witnesses."""
        from itertools import islice
        return list(islice(self.iter_normal_proposals(point,reference,height,audit=audit),max(0,limit)))

    def iter_normal_proposals(self,point,reference,height,audit=None,admissible=None):
        """Construct normals from actual earlier-bead section witnesses.

        For h'=h/abs(n.ref), an underside witness S satisfies
        (P-S).ref=+/-h. Intersect inscribed bead boxes with both planes,
        propose n=unit(P-S), and recheck contact with the actual bead model.
        This finite search supplements (never excludes) the full pose domain.
        No source solid or future bead is used as printed material.
        """
        from shapely.ops import nearest_points
        from .quality import deposition_height
        point=np.asarray(point);reference=unit(reference)
        radius=3*height+self.settings.line_width+self.tolerance
        ids=list(self.index.intersection(tuple(point-radius)+tuple(point+radius)))
        ids = self._visible_ids(ids)
        # Rtree traversal order changes when a recovered prefix is bulk loaded.
        # Stable append-only ids break geometric distance ties, so identical
        # material produces the same bounded witness proposal stream.
        ids=sorted(ids,key=lambda i:(np.linalg.norm(self.beads[i][0]-point),i))[:128]
        helper=np.array([1.,0.,0.]) if abs(reference[0])<.8 else np.array([0.,1.,0.])
        a=unit(np.cross(reference,helper));basis=np.column_stack((a,np.cross(reference,a)))
        seen=set()
        for index in ids:
            if audit is not None:audit.checkpoint()
            center,axes,half=self.beads[index]
            corners=center+(_BOX_CORNERS*half)@axes.T
            for sign in (1.,-1.):
                origin=point-sign*height*reference;distances=(corners-origin)@reference
                vertices=list(corners[np.abs(distances)<1e-9])
                for lo,hi in _BOX_EDGES:
                    if distances[lo]*distances[hi]<0:
                        u=distances[lo]/(distances[lo]-distances[hi])
                        vertices.append(corners[lo]+u*(corners[hi]-corners[lo]))
                if not vertices:continue
                vertices=np.asarray(vertices);hull=MultiPoint((vertices-origin)@basis).convex_hull
                close=nearest_points(Point(0.,0.),hull)[1]
                witnesses=[origin+basis@np.asarray(close.coords[0]),vertices.mean(axis=0),*vertices]
                for witness in witnesses:
                    delta=point-witness;length=np.linalg.norm(delta)
                    if length<1e-8 or length>3*height+self.tolerance:continue
                    normal=delta/length;key=tuple(np.round(normal,9))
                    if key in seen:continue
                    seen.add(key);error=np.degrees(np.arccos(np.clip(normal@reference,-1.,1.)))
                    if admissible is not None and not admissible(normal):continue
                    proposed=deposition_height(height,error)
                    if self.contacts(np.array([point]),np.array([normal]),proposed)[0]:
                        yield normal

    def copy_material(self, first, offsets):
        """Bulk-load translated accepted beads, retaining their exact union."""
        if self._bead_limit is not None:raise ValueError('Cannot deposit into a frozen support reference')
        source = self.beads[first:]
        if not source:
            return
        centers = np.asarray([b[0] for b in source])
        offsets=np.asarray(offsets,dtype=float)
        if offsets.ndim==1:offsets=np.c_[np.zeros((len(offsets),2)),offsets]
        if offsets.ndim!=2 or offsets.shape[1]!=3 or not np.isfinite(offsets).all():
            raise ValueError('Invalid bead translation vectors')
        for shift in offsets:
            self.beads.extend((center, axes, half) for center, (_, axes, half)
                              in zip(centers+shift, source))
        # This cache is optional; the complete exact oriented-box union below
        # remains authoritative for future, differently oriented chunks.
        self.planar_layers.clear()
        def entries():
            for i, (center, axes, half) in enumerate(self.beads):
                extent = bead_extent(axes,half)
                yield i, tuple(center-extent)+tuple(center+extent), None
        replacement = _new_spatial_index(entries())
        self.index.close()
        self.index = replacement

    def _blocked(self, code, samples, ups, valid, thickness, role, audit, data, explanation):
        failed = np.flatnonzero(~valid)
        index = failed[0]
        thickness = float(np.broadcast_to(thickness,(len(samples),))[index])
        point, up = samples[index], unit(ups[index])
        underside = point-up*thickness
        lateral = thickness*np.tan(np.deg2rad(self.settings.max_overhang))+self.tolerance
        details = {
            **data, "role": role, "unsupported_samples": len(failed),
            "first_unsupported_sample": int(index)+1, "coordinate_frame": "part (bed-fixed) XYZ",
            "first_bead_top_mm": point, "first_bead_underside_mm": underside, "build_direction": up,
            "contact_height_tolerance_mm": self.tolerance, "lateral_overhang_allowance_mm": lateral,
            "max_overhang_degrees": self.settings.max_overhang,
            "bed_height_delta_mm": float(underside[2]) if self.bed is not None else None,
            "inside_bed_footprint": bool(contains_xy(self.bed, *underside[:2])) if self.bed is not None else None,
            "earlier_bead_boxes": len(self.beads) if self._bead_limit is None else self._bead_limit,
            "support_material_scope": "live" if self._bead_limit is None else "before_source_path",
            "assumed_test_substrates": len(self.substrates),
            "supports_proven_necessary": False,
        }
        closest_text = ""
        if np.array_equal(up, [0., 0., 1.]):
            nearest = []
            for (top, height), layer in self.visible_planar_layers():
                if self._planar_limits is not None:
                    limit=self._planar_limits.get((top,height),0)
                    if not limit:continue
                    layer={'centerlines':layer['centerlines'][:limit],'radii':layer['radii'][:limit],'tree':None}
                if top-height/2-self.tolerance <= underside[2] <= top+self.tolerance:
                    tree=_planar_tree(layer);query=geometry_points(*underside[:2])
                    _, distances = tree.query_nearest(query,
                                                              return_distance=True, all_matches=False)
                    if len(distances):
                        ids=tree.query(query,predicate='dwithin',distance=float(distances[0])+max(layer['radii'])+1e-9)
                        gaps=geometry_distance(query,layer['array'][ids])-np.asarray(layer['radii'])[ids]
                        nearest.append((float(max(0.,gaps.min())), top))
            if nearest:
                gap, top = min(nearest)
                details["closest_horizontal_bead"] = {"footprint_distance_mm": gap, "bead_top_mm": top}
                closest_text = f" The closest earlier horizontal bead in that height band is {gap:.3f} mm away laterally."
        x, y, z = underside
        location = _path_location(data)
        motion = " in the commanded joint motion" if code == 'UNSUPPORTED_MOTION' else ""
        message = (f"{location} ({role or 'deposition'}): {details['unsupported_samples']} of {len(samples)} bead samples"
                   f"{motion} have no accepted support. First bead underside at ({x:.3f}, {y:.3f}, {z:.3f}) mm"
                   f" in part coordinates. No qualifying bed or earlier-material contact within {self.tolerance:.3f} mm"
                   f" along the build direction and {lateral:.3f} mm across it.{closest_text} {explanation}")
        points = samples[failed[:64]]
        if audit is not None:
            audit.emit('deposition_support', message, level='ERROR', data=details,
                       math={"underside": "P - h*n", "axial_gap_limit_mm": self.tolerance,
                             "lateral_gap_limit": "h*tan(max_overhang) + contact_tolerance",
                             "bridge_rule": "eligible fill, two pre-existing contacts, bounded span and chord error"},
                       visual={"unsupported_points": points})
        raise PlanningError(code, message, points=points, **details)

    @timed('support.path')
    def check_path(self, points, normals, thickness, role, audit, context=None):
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        samples, ups, distances, sampled_heights = [], [], [], []
        heights=np.broadcast_to(thickness,(len(points),))
        cumulative = 0.
        for a, b, na, nb, length, ha, hb in zip(points[:-1], points[1:], normals[:-1], normals[1:], lengths,heights[:-1],heights[1:]):
            count = max(1, int(np.ceil(length/self.spacing)))
            t = np.linspace(0, 1, count+1)
            samples.extend(a+t[:, None]*(b-a))
            ups.extend(na+t[:, None]*(nb-na))
            distances.extend(cumulative+t*length)
            sampled_heights.extend(ha+t*(hb-ha))
            cumulative += length
        samples, ups, distances = np.asarray(samples), unit(np.asarray(ups)), np.asarray(distances)
        sampled_heights=np.asarray(sampled_heights)
        if len(samples) >= 16:
            # Adjacent intervals often repeat the same endpoint. Query each
            # bit-identical (position, normal, height) once, then restore the
            # original sample sequence for bridge spans and diagnostics.
            rows = np.column_stack((samples, ups, sampled_heights))
            keys = rows.view(np.dtype((np.void, rows.strides[0]))).ravel()
            _, unique, repeated = np.unique(keys, return_index=True, return_inverse=True)
            supported = self.contacts(samples[unique], ups[unique], sampled_heights[unique])[repeated]
        else:
            supported = self.contacts(samples, ups, sampled_heights)
        direct_contacts = int(supported.sum())
        bridges = []
        anchor_sites = []
        bridge_policy = ("role_ineligible" if role not in ('infill', 'solid', 'external') else
                         "disabled" if self.settings.max_bridge_span <= 0 else "eligible")
        if bridge_policy == "eligible" and not supported.all():
            # Only the endpoints of the path used this secondary contact test.
            anchored = self.contacts(samples[[0, -1]], ups[[0, -1]], sampled_heights[[0,-1]], anchors=True)
            # A bridge needs material at both ends before the path is printed.
            supported[0] |= anchored[0]
            supported[-1] |= anchored[-1]
            anchor_sites = [samples[i] for i, contact in zip((0, -1), anchored) if contact]
            for first, last in _unsupported_runs(supported):
                lo, hi = first-1, last+1
                if lo < 0 or hi == len(samples):
                    continue
                span = distances[hi]-distances[lo]
                chord = np.linalg.norm(samples[hi]-samples[lo])
                if span <= self.settings.max_bridge_span and chord >= span-self.tolerance:
                    bridges.append((samples[lo], samples[hi]))
                    supported[first:last+1] = True
        data = {"samples": len(samples), "role": role, "direct_contact_samples": direct_contacts,
                "sample_spacing_mm": self.spacing, "layer_thickness_mm": thickness,
                "max_bridge_span_mm": self.settings.max_bridge_span, "bridges": bridges, **(context or {})}
        if not supported.all():
            rejected = []
            runs = _unsupported_runs(supported)
            for first, last in runs[:8]:
                lo, hi = max(0, first-1), min(len(samples)-1, last+1)
                span = float(distances[hi]-distances[lo])
                chord = float(np.linalg.norm(samples[hi]-samples[lo]))
                if bridge_policy != "eligible":
                    reason = bridge_policy
                elif first == 0 or last == len(samples)-1:
                    reason = ("missing_both_anchors" if first == 0 and last == len(samples)-1 else
                              "missing_start_anchor" if first == 0 else "missing_end_anchor")
                else:
                    reason = "span_exceeds_limit" if span > self.settings.max_bridge_span else "path_not_straight"
                rejected.append({"reason": reason, "first_sample": first+1, "last_sample": last+1,
                                 "start_anchor_present": first > 0, "end_anchor_present": last < len(samples)-1,
                                 "span_mm": span, "chord_mm": chord})
            first = rejected[0]
            limit = f"{self.settings.max_bridge_span:g} mm"
            span = f"{first['span_mm']:.3f} mm"
            explanations = {
                "role_ineligible": f"{role.capitalize()} paths cannot use the straight-fill bridge rule.",
                "disabled": "Bridging is disabled in the slicing settings.",
                "missing_both_anchors": f"The {span} span lacks a material anchor at either end.",
                "missing_start_anchor": f"The first {span} of the path has no start anchor for a bridge.",
                "missing_end_anchor": f"The final {span} of the path has no end anchor for a bridge.",
                "span_exceeds_limit": f"The first unsupported span is {span}, above the {limit} bridge limit.",
                "path_not_straight": f"The first {span} unsupported span is too curved for a straight bridge.",
            }
            data.update(assessment=data.get("assessment", "planned_path"), bridge_policy=bridge_policy,
                        rejected_spans=rejected, rejected_span_count=len(runs))
            explanation = explanations[first['reason']]
            if bridge_policy == "eligible":
                # Endpoint anchors use a different plane and lateral limit
                # from ordinary underside contact. Mirror contacts(anchors=True).
                missing = {}
                for name, i in (("start", 0), ("end", -1)):
                    if supported[i]:
                        continue
                    axis = unit(ups[i])
                    probe = samples[i] - axis * sampled_heights[i] * .5
                    radius = self.settings.line_width / 2 + self.tolerance
                    missing[name] = dict(point_mm=probe, build_direction=axis,
                                         lateral_limit_mm=radius, axial_limit_mm=self.tolerance)
                    explanation += (f" The {name} anchor probe at "
                                    f"({probe[0]:.3f}, {probe[1]:.3f}, {probe[2]:.3f}) mm "
                                    f"uses an earlier-bead lateral limit of {radius:.3f} mm.")
                if missing:
                    data['missing_bridge_anchors'] = missing
            self._blocked('UNSUPPORTED_DEPOSITION', samples, ups, supported, sampled_heights, role, audit,
                          data, explanation)
        audit.emit('deposition_support', 'Deposition substrate checked', level='DEBUG',
                   data={**data, "unsupported_samples": 0},
                   math={"rule": "bead underside contacts bed or earlier material within layer-height overhang allowance; short straight fill bridges require two existing anchors"})
        return SupportedPath(bridges, len(samples), anchor_sites)

    @timed('support.motion_check')
    def check_motion(self, points, normals, thickness, path, *, role="", audit=None, context=None, contour=-1):
        valid = self.contacts(points, normals, thickness)
        for start, end in path.bridges:
            edge = end-start
            fractions = np.clip((points-start) @ edge/np.dot(edge, edge), 0, 1)
            valid |= np.linalg.norm(points-start-fractions[:, None]*edge, axis=1) <= self.tolerance
        for point in path.anchors:
            valid |= np.linalg.norm(points-point, axis=1) <= self.tolerance
        if not valid.all():
            data = {"samples": len(points), "assessment": "commanded_joint_motion",
                    "layer_thickness_mm": thickness, "approved_bridges": len(path.bridges),
                    "contour": contour, **(context or {})}
            self._blocked('UNSUPPORTED_MOTION', points, normals, valid, thickness, role, audit, data,
                          "The executed samples leave the approved contact or bridge region.")


@timed('support.proposal')
def support_proposal(mesh, settings, audit, bed_mesh=None, failure=None):
    """Mark overhang faces and propose bed-vertical supports, ray-clipped to solids.

    This is a support-location proposal for re-slicing in the original bed
    orientation. The complete assembly still needs motion/collision planning.
    """
    mask = (mesh.face_normals[:, 2] < -np.sin(np.deg2rad(settings.max_overhang)))
    mask &= mesh.triangles_center[:, 2] > settings.layer_height*.1
    faces = np.flatnonzero(mask)
    contacts = []
    patches = []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    adjacent = mesh.face_adjacency
    adjacent = adjacent[np.all(mask[adjacent], axis=1)]
    graph = coo_matrix((np.ones(len(adjacent)), (adjacent[:, 0], adjacent[:, 1])), shape=(len(mesh.faces), len(mesh.faces)))
    _, labels = connected_components(graph, directed=False)
    spacing = settings.support_spacing
    for number, index in enumerate(faces):
        if number % 128 == 0:
            audit.checkpoint()
        triangle = mesh.triangles[index]
        low, high = triangle.min(axis=0), triangle.max(axis=0)
        x = np.arange(np.ceil(low[0]/spacing), np.floor(high[0]/spacing)+1)*spacing
        y = np.arange(np.ceil(low[1]/spacing), np.floor(high[1]/spacing)+1)*spacing
        if len(x)*len(y) > 100_000 or len(contacts) > 200_000:
            raise PlanningError('SUPPORT_RESOLUTION', 'Support proposal exceeds its sampling budget. Increase support spacing.')
        xx, yy = np.meshgrid(x, y)
        xy = np.column_stack((xx.ravel(), yy.ravel()))
        e = (triangle[1:]-triangle[0]).T
        weights = np.linalg.solve(e[:2], (xy-triangle[0, :2]).T).T
        inside = (weights.min(axis=1) >= -1e-8) & (weights.sum(axis=1) <= 1+1e-8)
        points = triangle[0]+weights[inside] @ e.T
        selected = points if len(points) else [triangle.mean(axis=0)]
        contacts.extend(selected)
        patches.extend([labels[index]]*len(selected))
    if contacts:
        # Tiny STL triangles may all miss the regular grid. Keep one true
        # contact per grid cell and connected overhang patch, rather than
        # adding an almost coincident pillar for every triangle.
        candidates = np.asarray(contacts)
        bins = np.floor(candidates[:, :2]/spacing+.5).astype(np.int64)
        distance = np.linalg.norm(candidates[:, :2]-bins*spacing, axis=1)
        selected = {}
        for i in np.argsort(distance, kind='stable'):
            selected.setdefault((*bins[i], patches[i]), candidates[i])
        contacts = np.asarray(list(selected.values()))
    else:
        contacts = np.empty((0, 3))
    bottoms = contacts.copy()
    bottoms[:, 2] = 0
    for start in range(0, len(contacts), 128):
        audit.checkpoint()
        origins = contacts[start:start+128]-[0, 0, 1e-4]
        locations, rays, _ = mesh.ray.intersects_location(origins, np.tile([0., 0, -1.], (len(origins), 1)), multiple_hits=False)
        if len(locations):
            bottoms[start+rays, 2] = np.maximum(0, locations[:, 2])
    keep = contacts[:, 2]-bottoms[:, 2] > settings.layer_height*.1
    unanchored = np.empty((0, 3))
    if bed_mesh is not None:
        footprint = section(bed_mesh, -1e-5)
        invalid = (bottoms[:, 2] <= 1e-5) & ~contains_xy(footprint, bottoms[:, 0], bottoms[:, 1])
        unanchored = contacts[invalid & keep]
        keep &= ~invalid
    contacts, bottoms = contacts[keep], bottoms[keep]
    radius = min(.6, spacing/3)
    columns = []
    for low, high in zip(bottoms, contacts):
        column = trimesh.creation.cylinder(radius=radius, height=high[2]-low[2], sections=8)
        column.apply_translation((low+high)/2)
        columns.append(column)
    scaffold = trimesh.util.concatenate(columns) if columns else trimesh.Trimesh()
    bed_count = int(np.count_nonzero(bottoms[:, 2] <= 1e-5))
    summary = {"columns": len(contacts), "bed_plane_anchors": bed_count,
               "model_surface_anchors": len(contacts)-bed_count, "unanchored_locations": len(unanchored),
               "candidate_exterior_faces": len(faces), "overhang_limit_degrees": settings.max_overhang,
               "spacing_mm": spacing, "requires_reslicing": True, "supports_proven_necessary": False,
               "basis": "downward exterior faces in original bed orientation; anchors from vertical ray intersections"}
    message = (f"Original-orientation exterior scan: {len(contacts)} candidate columns from {len(faces)} faces"
               f" beyond the {settings.max_overhang:g}° overhang limit."
               f" {bed_count} start at the bed plane and {len(contacts)-bed_count} on the model surface.")
    if len(unanchored):
        message += f" {len(unanchored)} more sites fall outside the bed footprint."
    witness_points = None
    if failure is not None:
        summary["trigger"] = failure.code
        if "first_bead_underside_mm" in failure.details:
            witness = failure.details["first_bead_underside_mm"]
            height_limit = failure.details["contact_height_tolerance_mm"]
            tip_distances = contacts-witness
            near = ((np.linalg.norm(tip_distances[:, :2], axis=1) <= radius) &
                    (np.abs(tip_distances[:, 2]) <= height_limit))
            covered = int(near.sum())
            inside = bool(mesh.contains(np.asarray([witness]))[0]) if mesh.is_watertight else None
            summary["first_blocked_contact"] = {"underside_mm": witness, "nearby_column_tips": covered,
                                                 "xy_search_radius_mm": radius, "height_tolerance_mm": height_limit,
                                                 "inside_nominal_solid": inside}
            witness_points = failure.details["points"]
            if inside:
                message += " The first blocked contact lies inside the nominal solid, where actual fill still needs to provide a contact."
            if covered:
                message += f" {covered} candidate tips near the first blocked contact still need validation."
            else:
                message += " No candidate tip near the first blocked contact. Inspect that path's contact or bridge report."
    if len(contacts):
        message += " Re-slice the supported assembly to verify deposition and clearance."
    report = {**summary, "orientation": "original bed frame, vertical support columns",
              "contacts": contacts, "anchors": bottoms, "face_indices": faces,
              "unanchored_contacts": unanchored,
              "vertices": scaffold.vertices, "faces": scaffold.faces}
    audit.set_state('support_proposal', report)
    visual = {"support_proposal": report, "unsupported_surface": {"vertices": mesh.vertices, "faces": mesh.faces[faces]}}
    if witness_points is not None:
        visual["unsupported_points"] = witness_points
    audit.emit('support_proposal', message, level='WARNING', data=summary, visual=visual)
    return report


def verify_program_support(program, settings, audit, reference=None):
    """Verify material ordering from saved joint and extrusion commands."""
    from .config import Machine
    from .geometry import geometry_mesh
    from .kinematics import Kinematics
    from .simulation import _part_poses

    machine = Machine.model_validate(program.machine)
    kin = Kinematics(machine)
    bed = next(c for c in machine.components if c.name == machine.bed)
    bed_mesh = geometry_mesh(bed.geometry)
    support = MaterialSupport(settings, bed_mesh)
    q, debt, pending, spans = kin.home.copy(), 0., [], []
    checked = 0

    def check_pending():
        nonlocal checked
        if not pending:
            return
        points, normals, heights, roles, indices = zip(*pending)
        points, normals = np.asarray(points), np.asarray(normals)
        height = np.asarray(heights)
        support.check_path(points, normals, height, roles[-1], audit,
                           {"first_instruction": indices[0]+1, "last_instruction": indices[-1]+1,
                            "assessment": "saved_joint_commands"})
        for start, end, normal, thickness, width in spans:
            support.add(start, end, normal, thickness, width)
        checked += len(set(indices))
        pending.clear(); spans.clear()

    try:
        for index, command in enumerate(program.instructions):
            audit.checkpoint()
            end = np.asarray(command.joints, dtype=float)
            kin.check_limits(end)
            e = command.extrusion
            if e <= 0:
                debt -= e
                volume = 0.
            else:
                repay = min(debt, e)
                debt -= repay
                volume = (e-repay)*np.pi*(machine.filament_diameter/2)**2
            if volume > 1e-12:
                fractions = np.linspace(repay/e, 1., max(2, int(np.ceil(np.max(np.abs(end-q)/np.where(kin.rotary, 1., support.spacing))))+1))
                poses = _part_poses(kin, q+fractions[:, None]*(end-q))
                points, normals = np.array([p[0] for p in poses]), np.array([p[1] for p in poses])
                lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
                if lengths.sum() < 1e-9:
                    raise PlanningError('UNSUPPORTED_STATIONARY_EXTRUSION', 'Stationary material placement needs a separate support assessment.', instruction=index+1)
                thickness = getattr(command,'bead_height',None)
                if thickness is None:thickness=settings.layer_height
                if not np.isfinite(thickness) or thickness<=0:
                    raise PlanningError('INVALID_PATH_THICKNESS','Invalid saved physical bead height',instruction=index+1)
                width = volume/(lengths.sum()*thickness)
                role = getattr(command, 'role', 'external')
                pending.extend((point, normal, thickness, role, index) for point, normal in zip(points, normals))
                spans.extend((a, b, n, thickness, width) for a, b, n in zip(points[:-1], points[1:], normals[1:]))
            else:
                check_pending()
            q = end
        check_pending()
        result = {"checked": True, "version": 1, "deposition_commands": checked, "sample_spacing_mm": support.spacing,
                  "max_bridge_span_mm": settings.max_bridge_span}
    except PlanningError as exc:
        result = {"checked": False, "version": 1, "deposition_commands": checked, "reason": exc.code,
                  "message": str(exc), "details": exc.details, "instruction": pending[0][-1]+1 if pending else index+1}
        if reference is not None and exc.code == "UNSUPPORTED_DEPOSITION":
            proposal = support_proposal(reference, settings, audit, bed_mesh, failure=exc)
            result["proposed_columns"] = proposal["columns"]
    audit.set_state('program_support_check', result)
    audit.emit('program_support_check', 'Saved program passed deposition support checks' if result['checked'] else result["message"],
               level='INFO' if result['checked'] else 'ERROR', data=result)
    return result
