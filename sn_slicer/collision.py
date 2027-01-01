from __future__ import annotations

from .performance import timed

from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from math import hypot

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .geometry import geometry_mesh
from .math3d import PATH_POSITION_EPSILON, transform_points, unit


def box_overlap(a_center, a_axes, a_half, b_center, b_axes, b_half, margin=0):
    """15-axis separating-axis test for two oriented boxes (conservative meshes)."""
    r = a_axes.T @ b_axes
    ar = np.abs(r)+1e-10
    t = a_axes.T @ (b_center-a_center)
    ah, bh = a_half+margin, b_half+margin
    if (np.abs(t) > ah+ar @ bh).any():
        return False
    if (np.abs(t @ r) > bh+ah @ ar).any():
        return False
    # The remaining nine separating axes use scalar arithmetic. Convert once
    # rather than repeatedly allocating NumPy scalar objects in the inner loop.
    if any(a.dtype != np.float64 for a in (ah, bh, t, r, ar)):
        # Preserve the historical arithmetic of unusual non-float64 callers.
        for i in range(3):
            for j in range(3):
                ra = ah[(i+1)%3]*ar[(i+2)%3, j]+ah[(i+2)%3]*ar[(i+1)%3, j]
                rb = bh[(j+1)%3]*ar[i, (j+2)%3]+bh[(j+2)%3]*ar[i, (j+1)%3]
                value = abs(t[(i+2)%3]*r[(i+1)%3, j]-t[(i+1)%3]*r[(i+2)%3, j])
                if value > ra+rb:
                    return False
        return True
    ah, bh, t, r, ar = ah.tolist(), bh.tolist(), t.tolist(), r.tolist(), ar.tolist()
    for i, u, v in ((0,1,2), (1,2,0), (2,0,1)):
        for j, k, l in ((0,1,2), (1,2,0), (2,0,1)):
            ra = ah[u]*ar[v][j]+ah[v]*ar[u][j]
            rb = bh[k]*ar[i][l]+bh[l]*ar[i][k]
            value = abs(t[v]*r[u][j]-t[u]*r[v][j])
            if value > ra+rb:
                return False
    return True


def cone_distance(points, geometry, *, tip_cut=0.):
    """Exact signed Euclidean distance to a closed circular cone/frustum.

    Rotational symmetry reduces the minimization to the radial/axial plane.
    The sloping edge and circular end disks are continuous, not tessellated.
    tip_cut is measured axially from the apex, not a sampling interval.
    """
    local=np.atleast_2d(points)-np.asarray(geometry.offset)
    h,r=geometry.height,geometry.radius
    z=local[:,2]+h
    rho=np.hypot(local[:,0],local[:,1])
    cut=float(tip_cut)
    if not 0. <= cut < h:raise ValueError('Invalid cone tip cut')
    r0=r*cut/h
    dr,dz=r-r0,h-cut
    t=np.clip(((rho-r0)*dr+(z-cut)*dz)/(dr*dr+dz*dz),0.,1.)
    side=np.hypot(rho-r0-t*dr,z-cut-t*dz)
    bottom=np.hypot(np.maximum(rho-r0,0.),z-cut)
    top=np.hypot(np.maximum(rho-r,0.),z-h)
    distance=np.minimum(side,np.minimum(bottom,top))
    inside=(z>=cut)&(z<=h)&(rho<=r*z/h)
    return np.where(inside,-distance,distance)


def cone_contact_cut(machine, geometry, local_contact):
    """Finite outlet-sized tip region, only at an intended contact.

    A point-only exemption cannot maintain positive clearance arbitrarily
    close to a touching apex. Protect the entire remaining continuous cone.
    No cut on unidentified tool tips.
    """
    if local_contact is None or geometry.kind!='cone':return 0.
    apex=np.asarray(geometry.offset)-np.array([0.,0.,geometry.height])
    tcp=np.asarray(machine.tcp)
    if not np.allclose(tcp,apex,atol=1e-9,rtol=0.) or not np.allclose(unit(machine.tool_up),[0.,0.,1.],atol=1e-9,rtol=0.):return 0.
    if np.linalg.norm(np.asarray(local_contact)-tcp)>machine.contact_allowance:return 0.
    return min(machine.contact_allowance, machine.nozzle_diameter*.5*geometry.height/geometry.radius,geometry.height*.5)


@lru_cache(maxsize=64)
def _axial_cover(kind, radius, height):
    aspect = height/max(2*radius, 1e-12)
    count = 8 if kind == 'cone' else int(np.clip(np.ceil(aspect), 1, 8))
    planes = np.linspace(-height if kind == 'cone' else -height/2,
                         0. if kind == 'cone' else height/2, count+1)
    axial = (planes[:-1]+planes[1:])/2
    radial = radius*np.arange(1, count+1)/count if kind == 'cone' else np.full(count, radius)
    return axial, np.hypot(radial, np.diff(planes)/2)



@lru_cache(maxsize=128)
def _local_shape_cover(kind, radius, height, offset):
    if kind == 'sphere':
        centers, radii = np.asarray(offset)[None,:], np.array([radius])
    else:
        axial, radii = _axial_cover(kind, radius, height)
        centers = np.zeros((len(axial),3))
        centers[:,2] = axial
        centers += np.asarray(offset)
    centers.flags.writeable = False
    radii.flags.writeable = False
    return centers, radii


def signed_shape_distance(points, geometry, bounds):
    """Analytic primitive distances; custom meshes use a conservative AABB."""
    if geometry.kind == "cone":
        return cone_distance(points,geometry)
    points = np.atleast_2d(points)-np.asarray(geometry.offset)
    if geometry.kind == "sphere":
        return np.linalg.norm(points, axis=1)-geometry.radius
    if geometry.kind == "cylinder":
        radial = np.linalg.norm(points[:, :2], axis=1)-geometry.radius
        axial = np.abs(points[:, 2])-geometry.height/2
        return np.sqrt(np.maximum(radial, 0)**2+np.maximum(axial, 0)**2)+np.minimum(np.maximum(radial, axial), 0)
    if geometry.kind == "box":
        half, center = np.asarray(geometry.size)/2, np.zeros(3)
    else:
        half, center = (bounds[1]-bounds[0])/2, bounds.mean(axis=0)-geometry.offset
    q = np.abs(points-center)-half
    return np.linalg.norm(np.maximum(q, 0), axis=1)+np.minimum(q.max(axis=1), 0)


def _shape_collisions(points, geometry, bounds, threshold, *, tip_cut=0.):
    if geometry.kind=='cone':
        return cone_distance(points,geometry,tip_cut=tip_cut)<threshold
    return signed_shape_distance(points,geometry,bounds)<threshold


def _within_bounds(points, bounds, radii):
    """Necessary sphere/component contact; every shape lies in its local box."""
    if points.ndim==2 and points.shape[1]==3 and len(points)>=32:
        mask=(points[:,0]>=bounds[0,0]-radii)&(points[:,0]<=bounds[1,0]+radii)
        for i in (1,2):
            if not mask.any():break
            mask &= (points[:,i]>=bounds[0,i]-radii)&(points[:,i]<=bounds[1,i]+radii)
        return mask
    return np.all((points >= bounds[0]-radii[:, None]) & (points <= bounds[1]+radii[:, None]), axis=1)


def _ball_query_union(groups):
    """Return the sorted union of integer point IDs from one tree."""
    nonempty = [ids for ids in groups if len(ids)]
    if not nonempty:
        return np.empty(0, dtype=np.intp)
    if len(nonempty) == 1:
        # One ball already visits each tree index at most once.
        return np.sort(nonempty[0])
    joined = np.concatenate(nonempty, dtype=np.intp)
    if len(joined) >= 256:
        first, last = int(joined.min()), int(joined.max())
        span = last-first+1
        if span <= min(8*len(joined), 2_000_000):
            # Mark a bounded dense range once. Scanning it emits the same
            # sorted IDs as unique(), including all distinct coincident beads.
            marked = np.zeros(span, dtype=bool)
            marked[joined-first] = True
            return np.flatnonzero(marked)+first
    return np.unique(joined)


def _large_sphere_hits(points, radii, large, centers, cover_radii):
    """Test the few exceptional radii against the same enclosing balls."""
    offsets = points[large, None, :]-centers[None, :, :]
    distances = np.linalg.norm(offsets, axis=2)
    return large[np.any(distances <= cover_radii+radii[large, None], axis=1)]


@dataclass(frozen=True)
class _BlockBounds:
    lower: np.ndarray
    upper: np.ndarray
    maximum_radius: float
    padding_radius: float
    large_indices: np.ndarray | None


@dataclass
class CollisionResult:
    clear: bool
    reason: str = ""
    pair: tuple[str, str] | None = None
    fraction: float = 1.0
    samples: int = 0
    _sphere_clear: bool = field(default=False, repr=False, compare=False)


class CollisionWorld:
    """Conservative component envelopes and deposited-bead occupancy.

    Sweeps are sampled in joint and Cartesian space. This is deliberately
    reported as resolution-bounded checking, not continuous-time certification.
    """
    def __init__(self, kinematics, settings, audit, component_meshes=None):
        self.kinematics, self.settings, self.audit = kinematics, settings, audit
        self._sweep_blocked = OrderedDict()
        self.machine = kinematics.machine
        self.components = [c for c in self.machine.components if c.collision and c.geometry.kind != "none"]
        self._collision_pairs = tuple((a,b) for i,a in enumerate(self.components)
                                      for b in self.components[i+1:]
                                      if b.name not in a.ignore_collisions_with
                                      and a.name not in b.ignore_collisions_with
                                      and a.parent != b.name and b.parent != a.name)
        saved = component_meshes or {}
        self.meshes = {}
        for component in self.components:
            mesh = saved.get(component.name)
            self.meshes[component.name] = (trimesh.Trimesh(mesh["vertices"], mesh["faces"], process=False)
                                           if mesh is not None else geometry_mesh(component.geometry))
        self.bounds = {n: m.bounds for n, m in self.meshes.items()}
        # A rendered cone is tessellated for the viewport; analytic collision
        # bounds must enclose the configured solid, independent of that mesh.
        for component in self.components:
            g=component.geometry
            if g.kind=='cone':
                self.bounds[component.name]=np.asarray(g.offset)+np.array([[-g.radius,-g.radius,-g.height],[g.radius,g.radius,0.]])
        self._box_geometry = {n: (b.mean(axis=0),(b[1]-b[0])/2) for n,b in self.bounds.items()}
        self.centers, self.radii = [], []
        self._sweep_occupancy = (self.centers, self.radii)
        self._sweep_clear = OrderedDict()
        self.tree = None
        self._indexed = 0
        self._points = np.empty((0, 3))
        self._radii = np.empty(0)
        self._index_blocks = {}
        self._block_extrema = {}
        self.index_build_points = 0
        self._deposit_index = 0
        self.record_deposits = True
        self.assumed_solids = []
        self.material_bounds = None
        self.maximum_bead_radius = 0.
        self.material_geometry = None
        self.material_geometry_sphere_count = -1

    def register_material_geometry(self,material):
        """Caller certifies this live bead model covers ALL current deposits.

        Any later sphere-only deposit invalidates the count automatically;
        hypothetical forecasts/foreign occupancy keep the original checker.
        """
        if material._bead_limit is not None:
            raise ValueError('Collision geometry requires all live material, not a frozen support prefix')
        self.material_geometry=material
        self.material_geometry_sphere_count=len(self.centers)

    def has_material_geometry(self):
        return (self.material_geometry is not None and not self.assumed_solids
                and not self.material_geometry.bulk_loading
                and self.material_geometry_sphere_count==len(self.centers))

    def _include_material(self, centers, radii):
        radii = np.asarray(radii)
        extents = radii[:, None] if radii.ndim else radii
        bounds = np.array([(centers-extents).min(axis=0), (centers+extents).max(axis=0)])
        if self.material_bounds is None:
            self.material_bounds = bounds
        else:
            self.material_bounds[0] = np.minimum(self.material_bounds[0], bounds[0])
            self.material_bounds[1] = np.maximum(self.material_bounds[1], bounds[1])
        self.maximum_bead_radius = max(self.maximum_bead_radius, float(np.max(radii)))

    def assume_solid(self, mesh, name):
        """Testing-only substrate: cover its surface and retain solid interior.

        Triangle-covering spheres are conservative, including between samples;
        no previously sliced paths are invented for the prerequisite object.
        The usual bounded motion-sweep resolution still applies.
        """
        vertices, faces = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces,
                            max_edge=max(.4, self.settings.line_width), max_iter=14)
        triangles = vertices[faces]
        centers = triangles.mean(axis=1)
        radii = np.linalg.norm(triangles-centers[:, None], axis=2).max(axis=1)
        self.centers.extend(centers); self.radii.extend(radii)
        self._include_material(centers, radii)
        self.assumed_solids.append((name, mesh))
        self.audit.set_state("assumed_substrate/"+name, {"vertices": mesh.vertices, "faces": mesh.faces, "centers": centers, "radii": radii})
        self.audit.emit("assumed_substrate", "Known prerequisite solid installed for isolated test", data={"chunk": name, "surface_envelopes": len(centers)},
                        visual={"substrate": {"vertices": mesh.vertices, "faces": mesh.faces}, "chunk": name})

    def deposit(self, start, end):
        length = np.linalg.norm(np.asarray(end)-start)
        if length < PATH_POSITION_EPSILON:
            return
        spacing = min(self.settings.line_width, self.settings.layer_height)
        count = max(1, int(np.ceil(length/spacing)))
        ds = length/count
        radius = np.sqrt((self.settings.line_width/2)**2+(self.settings.layer_height/2)**2+(ds/2)**2)
        first = len(self.centers)
        for fraction in (np.arange(count)+0.5)/count:
            self.centers.append(np.asarray(start)+(np.asarray(end)-start)*fraction)
            self.radii.append(radius)
        self._include_material(np.asarray(self.centers[first:]), radius)
        if self.record_deposits:
            self.audit.record_material(self._deposit_index, {"start": start, "end": end, "centers": np.asarray(self.centers[first:]), "radius": radius})
        self._deposit_index += 1

    def deposit_many(self, starts, ends, *, height=None, width=None):
        """Identical sphere samples/radii, assembled as one NumPy operation."""
        starts,ends=np.asarray(starts,dtype=float),np.asarray(ends,dtype=float)
        edges=ends-starts;lengths=np.linalg.norm(edges,axis=1)
        valid=lengths>=PATH_POSITION_EPSILON
        if not valid.all():
            starts,edges,lengths=starts[valid],edges[valid],lengths[valid]
        return self._deposit_valid_edges(starts,edges,lengths,height=height,width=width)

    def _deposit_valid_edges(self, starts, edges, lengths, *, height=None, width=None):
        """Internal kernel for already filtered float64 edges and their norms."""
        if not len(lengths):return
        height=self.settings.layer_height if height is None else height
        width=self.settings.line_width if width is None else width
        spacing=min(self.settings.line_width,self.settings.layer_height)
        # A segment no longer than the spacing always emits one sphere.
        # Above this bound retain the original integer/roundoff decision.
        counts=None if lengths.max()<=spacing else np.maximum(1,np.ceil(lengths/spacing).astype(int))
        if counts is None or counts.max() == 1:
            centers = starts+edges*.5
            ds = lengths
            sites = slice(None)
        else:
            sites=np.repeat(np.arange(len(counts)),counts)
            bases=np.repeat(np.r_[0,np.cumsum(counts[:-1])],counts)
            fractions=(np.arange(len(sites))-bases+.5)/counts[sites]
            centers=starts[sites]+edges[sites]*fractions[:,None]
            ds=lengths/counts
        # Retain the original conservative envelope when a volume-corrected
        # bead is narrower; enlarge it when the actual bead is taller/wider.
        radii=np.sqrt((max(self.settings.line_width,width)/2)**2+(max(self.settings.layer_height,height)/2)**2+(ds/2)**2)[sites]
        self.centers.extend(centers);self.radii.extend(radii)
        self._include_material(centers,radii)
        if self.record_deposits:
            self.audit.record_material(self._deposit_index,{'kind':'polyline_occupancy','centers':centers,'radii':radii,
                                                            'starts':starts,'ends':starts+edges})
        self._deposit_index+=len(lengths)

    def _index_pending(self):
        points=np.asarray(self.centers[self._indexed:]);radii=np.asarray(self.radii[self._indexed:])
        offset=0
        # A binomial forest: disjoint power-of-two blocks. A point participates
        # in only logarithmically many merges rather than every 128-point flush.
        while offset<len(points):
            level=(len(points)-offset).bit_length()-1;size=1<<level
            p=points[offset:offset+size].copy();r=radii[offset:offset+size].copy();offset+=size
            while level in self._index_blocks:
                previous=self._index_blocks.pop(level)
                self._block_extrema.pop(level,None)
                p=np.vstack((previous[0],p));r=np.r_[previous[1],r];level+=1
            # Large chronological occupancy blocks are rebuilt repeatedly. A
            # sliding-midpoint tree avoids repeated median selection; larger
            # leaves reduce splitting overhead without dropping any points.
            # Exact ball queries (eps=0) retain the same candidate identities.
            tree=(cKDTree(p,leafsize=32,balanced_tree=False,compact_nodes=False)
                  if len(p)>=4096 else cKDTree(p))
            self._index_blocks[level]=(p,r,tree)
            # Six extrema of this entire continuous occupied-material block
            # safely reject remote machine geometry before querying any beads.
            # Extrema are an acceleration, never a collision certificate.
            margin=float(np.max(r,initial=0.))
            query_radius, large = margin, None
            if len(r) >= 256:
                exceptional = r > margin*.5
                count = np.count_nonzero(exceptional)
                if 0 < count <= min(128, len(r)//8):
                    large = np.flatnonzero(exceptional)
                    query_radius = float(r[~exceptional].max())
            # Keep center extrema separate from the radius. Comparing
            # (x + cover) with (p - margin) can miss an inclusive KD hit
            # through cancellation even after one outward rounding step.
            self._block_extrema[level] = _BlockBounds(p.min(axis=0), p.max(axis=0), margin,
                                                     query_radius, large)
            self.index_build_points+=len(p)
        self._indexed=len(self.centers)

    def copy_material(self, first, offsets):
        """Translate the accepted template occupancy, without re-deposition."""
        centers = np.asarray(self.centers[first:], dtype=float)
        radii = np.asarray(self.radii[first:], dtype=float)
        if not len(centers):
            return
        offsets=np.asarray(offsets,dtype=float)
        if offsets.ndim==1:offsets=np.c_[np.zeros((len(offsets),2)),offsets]
        if offsets.ndim!=2 or offsets.shape[1]!=3 or not np.isfinite(offsets).all():
            raise ValueError('Invalid material translation vectors')
        for shift in offsets:
            self.audit.checkpoint()
            translated = centers+shift
            self.centers.extend(translated)
            self.radii.extend(radii)
            self._include_material(translated, radii)
        self.audit.record_material(self._deposit_index, {'kind': 'translated_occupancy',
                                   'template_centers': centers, 'template_radii': radii,
                                   'offsets': offsets})
        self._deposit_index += 1

    def _nearby(self, center, radius, *, material_padding=False):
        if len(self.centers)-self._indexed >= 128 or (not self._index_blocks and self.centers):self._index_pending()
        chunks=[];sizes=[]
        for level in sorted(self._index_blocks,reverse=True):
            bounds=self._block_extrema.get(level)
            if bounds is not None:
                reach = radius + bounds.maximum_radius
                if np.any((bounds.lower-center > reach) | (center-bounds.upper > reach)):
                    continue
            points,radii,tree=self._index_blocks[level]
            padding = (bounds.padding_radius if bounds is not None else self.maximum_bead_radius) if material_padding else 0.
            indices=tree.query_ball_point(center,radius+padding)
            if material_padding and bounds is not None and bounds.large_indices is not None:
                large = _large_sphere_hits(points, radii, bounds.large_indices, np.asarray([center]), radius)
                indices = _ball_query_union((indices, large))
            if len(indices):
                chunks.append(points[indices])
                sizes.append(radii[indices])
        if len(self.centers) > self._indexed:
            tail = np.asarray(self.centers[self._indexed:])
            tail_radii = np.asarray(self.radii[self._indexed:])
            mask = np.linalg.norm(tail-center, axis=1) <= radius+(tail_radii if material_padding else 0.)
            if mask.any():chunks.append(tail[mask]);sizes.append(tail_radii[mask])
        if len(chunks)==1:
            return chunks[0], sizes[0]
        return ((np.concatenate(chunks),np.concatenate(sizes)) if chunks else (np.empty((0,3)),np.empty(0)))

    def _nearby_many(self, centers, radius, *, material_padding=False):
        """Exact union of KD ball queries, preserving bead identity."""
        centers=np.asarray(centers)
        radius=np.broadcast_to(radius,(len(centers),))
        if len(centers)==1:return self._nearby(centers[0],float(radius[0]),material_padding=material_padding)
        if len(self.centers)-self._indexed>=128 or (not self._index_blocks and self.centers):self._index_pending()
        chunks=[];sizes=[]
        for level in sorted(self._index_blocks,reverse=True):
            bounds=self._block_extrema.get(level)
            block_centers, block_radius = centers, radius
            if bounds is not None:
                # Compare coordinate separation to the same sum of radii
                # as the point queries, including exceptional large beads.
                reach = radius[:, None] + bounds.maximum_radius
                intersecting = np.flatnonzero(((bounds.lower-centers <= reach)
                                               & (centers-bounds.upper <= reach)).all(axis=1))
                if not len(intersecting):
                    continue
                if len(intersecting) != len(centers):
                    block_centers, block_radius = centers[intersecting], radius[intersecting]
            points,radii,tree=self._index_blocks[level]
            # The union below already sorts the result. Sorting every
            # individual KD-tree result repeats that work.
            padding = (bounds.padding_radius if bounds is not None else self.maximum_bead_radius) if material_padding else 0.
            groups=tree.query_ball_point(block_centers, block_radius+padding, return_sorted=False)
            if material_padding and bounds is not None and bounds.large_indices is not None:
                large = _large_sphere_hits(points, radii, bounds.large_indices, block_centers, block_radius)
                groups = (*groups, large)
            indices = _ball_query_union(groups)
            if len(indices):
                chunks.append(points[indices])
                sizes.append(radii[indices])
        if len(self.centers)>self._indexed:
            tail=np.asarray(self.centers[self._indexed:])
            tail_radii = np.asarray(self.radii[self._indexed:])
            band = radius+(tail_radii[:,None] if material_padding else 0.)
            mask=np.any(np.linalg.norm(tail[:,None,:]-centers[None,:,:],axis=2)<=band,axis=1)
            if mask.any():chunks.append(tail[mask]);sizes.append(tail_radii[mask])
        if len(chunks)==1:
            return chunks[0], sizes[0]
        return ((np.concatenate(chunks),np.concatenate(sizes)) if chunks else (np.empty((0,3)),np.empty(0)))

    def _component_nearby(self, center, axes, half, extra=0.):
        """Cover a slender oriented box by up to eight enclosing slab balls.

        Every box point belongs to a slab and its enclosing ball. Inflating
        each ball by the maximum bead radius + clearance therefore retains
        every sphere that can intersect the box. This is broad phase only.
        """
        half=np.asarray(half);longest=int(np.argmax(half))
        cross=float(np.linalg.norm(half[list(((1,2),(0,2),(0,1))[longest])]))
        if cross<=1e-12 or half[longest]<=2*cross:
            return self._nearby(center,np.linalg.norm(half)+self.machine.clearance+extra+1e-8,
                                material_padding=True)
        count=min(8,int(np.ceil(half[longest]/cross)))
        spacing=2*half[longest]/count
        offsets=-half[longest]+(np.arange(count)+.5)*spacing
        centers=np.asarray(center)+offsets[:,None]*axes[:,longest]
        radius=np.hypot(cross,half[longest]/count)+self.machine.clearance+extra+1e-8
        return self._nearby_many(centers,radius,material_padding=True)

    def _shape_nearby(self,geometry,frame,bounds,extra=0.):
        """Conservative primitive covers; final shape distances are unchanged."""
        if not self.centers:
            return np.empty((0,3)), np.empty(0)
        kind=geometry.kind
        if kind in ('sphere','cylinder','cone'):
            centers, radii = _local_shape_cover(kind, geometry.radius, geometry.height, tuple(geometry.offset))
        else:
            return self._component_nearby(transform_points(frame,bounds.mean(axis=0)),frame[:3,:3],(bounds[1]-bounds[0])/2,extra)
        return self._nearby_many(transform_points(frame,centers),radii+self.machine.clearance+extra+1e-8,
                                 material_padding=True)

    def _shape_nearby_groups(self,geometry,frame,bounds,extra=0.):
        """Yield individual enclosing cover balls for exact incremental checks."""
        kind=geometry.kind
        centers,radii=_local_shape_cover(kind,geometry.radius,geometry.height,tuple(geometry.offset))
        world=transform_points(frame,centers)
        order=np.argsort(-radii)
        for i in order:
            yield world[i:i+1],radii[i:i+1]+self.machine.clearance+extra+1e-8

    @timed('collision.pose')
    def check_pose(self, pose, contact=None, *, _sphere_prefix=None, only=None):
        self.kinematics.check_limits(pose.q)
        sphere_clear = True
        if _sphere_prefix is not None:
            points = np.asarray(self.centers[_sphere_prefix:]).reshape(-1, 3)
            radii_tail = np.asarray(self.radii[_sphere_prefix:])
        # Material-free or physically joined components often require no
        # envelope construction at all. Build only the boxes actually checked.
        boxes = {}
        frames = None
        def box_for(component):
            nonlocal frames
            if frames is None: frames = pose.frames
            box = boxes.get(component.name)
            if box is None:
                matrix = frames[component.name]
                center,half = self._box_geometry[component.name]
                box = (transform_points(matrix, center), matrix[:3, :3], half)
                boxes[component.name] = box
            return box
        # Structural pair order is compiled once from the configured machine.
        for a,b in self._collision_pairs:
            if box_overlap(*box_for(a), *box_for(b), self.machine.clearance/2):
                return CollisionResult(False, "Machine component envelopes overlap", (a.name, b.name))
        if not self.centers and not self.assumed_solids:
            return CollisionResult(True, _sphere_clear=True)
        if frames is None: frames = pose.frames
        bed_frame = frames[self.machine.bed]
        inverse_bed = np.linalg.inv(bed_frame)
        for component in self.components:
            if component.name == self.machine.bed:
                continue
            if only is not None and component.name != only:
                continue
            strict_cone=(getattr(self.settings,'strict_cone_tip_clearance',False) and component.name==self.machine.tool
                         and component.geometry.kind=='cone')
            if strict_cone and self.has_material_geometry():
                # The sphere population need not enclose every oriented bead.
                # Use the complete real-bead index even if every proxy clears.
                # Do not reuse a sphere-only prefix certificate here.
                from .material_collision import bead_separated
                part_frame=inverse_bed@frames[component.name]
                local_contact=(transform_points(np.linalg.inv(part_frame),contact) if contact is not None else None)
                cut=cone_contact_cut(self.machine,component.geometry,local_contact)
                if (not bead_separated(self,component,pose,self.material_geometry,matrix=part_frame,tip_cut=cut)
                        or (cut and not bead_separated(self,component,pose,self.material_geometry,matrix=part_frame,allow_touch=True))):
                    return CollisionResult(False, 'Continuous cone body clearance or outlet nonpenetration is not certified', (component.name,'printed_material'))
                sphere_clear=False
                continue
            center, _, half = box_for(component)
            center_part = transform_points(inverse_bed, center)
            if self.material_bounds is not None:
                part_axes = inverse_bed[:3, :3] @ frames[component.name][:3, :3]
                extent = np.abs(part_axes) @ half+self.machine.clearance
                # An enclosing component box separated from the enclosing
                # material box cannot touch any deposited bead. Keep this
                # rejection in the part frame for arbitrary bed transforms.
                if np.any(center_part+extent < self.material_bounds[0]) or np.any(center_part-extent > self.material_bounds[1]):
                    continue
            for name, solid in self.assumed_solids:
                if np.all(center_part > solid.bounds[0]) and np.all(center_part < solid.bounds[1]) and solid.contains([center_part])[0]:
                    return CollisionResult(False, "Machine component lies inside assumed prerequisite solid", (component.name, name))
            part_frame=inverse_bed@frames[component.name]
            if (_sphere_prefix is None and self.has_material_geometry()
                    and component.geometry.kind in ('sphere','cylinder','cone')):
                # Query cover balls from largest to smallest and stop at the
                # first non-exempt proxy collision whose complete real-bead
                # separation either certifies the whole component or fails.
                # Every ball is still visited when collisions are absent or all
                # exempt near the deposition contact; decisions are identical.
                from .material_collision import bead_separated
                local_from_part = np.linalg.inv(frames[component.name]) @ bed_frame
                groups = list(self._shape_nearby_groups(
                        component.geometry,part_frame,self.bounds[component.name]))
                if not groups:
                    continue
                # Query the union of all enclosing cover balls in one batched
                # KD traversal. Its candidate set is exactly the union of
                # separate ball queries; exact shape distances and the real
                # bead-separation certificate still decide the outcome, so
                # early-exit order cannot change any collision decision.
                cover_centers = np.concatenate([centers for centers, _ in groups])
                cover_radii = np.concatenate([radii for _, radii in groups])
                nearby, radii = self._nearby_many(
                    cover_centers,cover_radii,material_padding=True)
                if len(nearby) == 0:
                    continue
                local = transform_points(local_from_part, nearby)
                eligible = _within_bounds(local, self.bounds[component.name], radii+self.machine.clearance)
                if not eligible.any():
                    continue
                if not eligible.all():
                    local, nearby, radii = local[eligible], nearby[eligible], radii[eligible]
                collided = _shape_collisions(local,component.geometry,self.bounds[component.name],radii+self.machine.clearance)
                if not collided.any():
                    continue
                if contact is not None and component.name == self.machine.tool:
                    near_contact = np.linalg.norm(nearby-contact, axis=1) <= self.machine.contact_allowance+radii
                    tip_local = np.asarray(self.machine.tcp)
                    axial = (local-tip_local) @ unit(self.machine.tool_up)
                    collided &= ~(near_contact & (axial < self.machine.contact_allowance))
                if not collided.any():
                    continue
                cut = 0.
                if (contact is not None and component.name == self.machine.tool
                        and component.geometry.kind == 'cone' and not strict_cone):
                    local_contact = transform_points(np.linalg.inv(part_frame), contact)
                    cut = cone_contact_cut(self.machine, component.geometry, local_contact)
                if cut:
                    # The intended outlet contact region may touch its bead,
                    # so a whole-cone separating proof cannot include that
                    # finite tip. Certify the remaining continuous body with
                    # positive clearance and the whole cone with no
                    # penetration, excluding only beads completely inside the
                    # same conservative contact ball the proxy exemption uses.
                    exemption = (
                        contact, self.machine.contact_allowance,
                        transform_points(part_frame, np.asarray(self.machine.tcp)),
                        part_frame[:3, :3] @ unit(self.machine.tool_up))
                    certified = (
                        bead_separated(self,component,pose,self.material_geometry,
                                       matrix=part_frame,tip_cut=cut)
                        and bead_separated(self,component,pose,self.material_geometry,
                                           matrix=part_frame,allow_touch=True,
                                           contact_exemption=exemption))
                else:
                    certified = bead_separated(self,component,pose,self.material_geometry,
                                               matrix=part_frame)
                if certified:
                    sphere_clear = False
                    continue
                return CollisionResult(False, "Tool or machine intersects already deposited material", (component.name, "printed_material"))
            if _sphere_prefix is None:
                nearby, radii = self._shape_nearby(component.geometry,part_frame,self.bounds[component.name])
            else:
                nearby, radii = points, radii_tail
            if len(nearby) == 0:
                continue
            local_from_part = np.linalg.inv(frames[component.name]) @ bed_frame
            local = transform_points(local_from_part, nearby)
            # A large enclosing query sphere includes much material below the
            # nozzle tip. Reject individual bead spheres outside the component
            # box before calculating the analytic primitive distance.
            eligible = _within_bounds(local, self.bounds[component.name], radii+self.machine.clearance)
            if not eligible.any():
                continue
            if not eligible.all():
                local, nearby, radii = local[eligible], nearby[eligible], radii[eligible]
            local_contact = (transform_points(local_from_part,contact)
                             if strict_cone and contact is not None else None)
            cut=cone_contact_cut(self.machine,component.geometry,local_contact) if strict_cone else 0.
            collided = _shape_collisions(local,component.geometry,self.bounds[component.name],radii+self.machine.clearance,tip_cut=cut)
            if cut:
                # With no complete bead solids, the available proxy must also
                # prove nonpenetration of the full cone. Never waive a hit by
                # its center alone in strict mode.
                collided |= _shape_collisions(local,component.geometry,self.bounds[component.name],radii)
            if not collided.any():
                continue
            if contact is not None and component.name == self.machine.tool and not strict_cone:
                # Only the immediate deposition contact is exempt, never the
                # arm/hotend, distant material, or the entire active chunk.
                near_contact = np.linalg.norm(nearby-contact, axis=1) <= self.machine.contact_allowance+radii
                tip_local = np.asarray(self.machine.tcp)
                axial = (local-tip_local) @ unit(self.machine.tool_up)
                collided &= ~(near_contact & (axial < self.machine.contact_allowance))
            if np.any(collided):
                if _sphere_prefix is not None:
                    # The ordinary checker still decides a potential hit on
                    # newly deposited material, with its complete geometry.
                    return self.check_pose(pose, contact)
                if self.has_material_geometry():
                    from .material_collision import bead_separated
                    if bead_separated(self,component,pose,self.material_geometry, matrix=part_frame, **({'tip_cut':cut} if cut else {})):
                        # All real bead solids have certified separating planes.
                        # Overlapping enclosing spheres alone prove no contact.
                        sphere_clear = False
                        continue
                return CollisionResult(False, "Tool or machine intersects already deposited material", (component.name, "printed_material"))
        return CollisionResult(True, _sphere_clear=sphere_clear)

    def endpoint_margin_context(self, contact):
        """Precompute advisory tool-proxy candidate spheres for one contact.

        This cache is only for repeated search-guidance margin queries. It
        stores the conservative sphere subset around the fixed endpoint
        contact and validates material identity/count before reuse; exact
        check_pose/_endpoint_clear still decides every accepted pose.
        """
        if not self.has_material_geometry():return None
        material=self.material_geometry
        centers_all=np.asarray(self.centers);radii_all=np.asarray(self.radii)
        contact=np.asarray(contact,dtype=float)
        result={'material':(id(material),len(centers_all),len(material.beads)),
                'components':{}}
        strict_cone=getattr(self.settings,'strict_cone_tip_clearance',False)
        for component in self.components:
            if (component.name!=self.machine.tool or strict_cone
                    or component.geometry.kind not in ('sphere','cylinder','cone')):
                continue
            bounds=self.bounds[component.name]
            tcp=np.asarray(self.machine.tcp,dtype=float)
            corners=np.array([[x,y,z] for x in (bounds[0,0],bounds[1,0])
                              for y in (bounds[0,1],bounds[1,1])
                              for z in (bounds[0,2],bounds[1,2])])
            reach=float(np.linalg.norm(corners-tcp,axis=1).max())
            mask=(np.linalg.norm(centers_all-contact,axis=1)
                  <=reach+radii_all+self.machine.clearance+1e-6)
            centers=centers_all[mask].copy();radii=radii_all[mask].copy()
            result['components'][component.name]={
                'centers':centers,'radii':radii,
                'near_slack':(self.machine.contact_allowance+radii
                              -np.linalg.norm(centers-contact,axis=1))}
        return result

    def endpoint_clearance_margin(self, pose, contact=None, cap=1.0, *, context=None):
        """Advisory signed clearance margin for bounded endpoint posture search.

        Positive values are only a search heuristic. Every accepted pose still
        needs the unchanged exact check_pose/_endpoint_clear proof. For box
        components the value mirrors the exact separating-plane support gap
        used by bead_separated; for the tool primitive it mirrors the current
        cover-sphere collision and contact-exemption margin. Unsupported
        components fall back to their exact component check.
        """
        cap=float(cap);best=cap
        frames=pose.frames;inverse_bed=np.linalg.inv(frames[self.machine.bed])
        for a,b in self._collision_pairs:
            ka,kb=self._box_geometry[a.name],self._box_geometry[b.name]
            ca=transform_points(frames[a.name],ka[0]);cb=transform_points(frames[b.name],kb[0])
            if box_overlap(ca,frames[a.name][:3,:3],ka[1],cb,frames[b.name][:3,:3],kb[1],
                           self.machine.clearance/2):
                return -cap
        if not self.has_material_geometry():
            return cap if self.check_pose(pose,contact).clear else -cap
        material=self.material_geometry
        from itertools import islice
        from .material_collision import _component_projection,_radial_norm
        strict_cone=getattr(self.settings,'strict_cone_tip_clearance',False)
        for component in self.components:
            if component.name==self.machine.bed:continue
            bounds=self.bounds[component.name]
            matrix=inverse_bed@frames[component.name]
            kind=component.geometry.kind
            if kind=='box':
                rotation=matrix[:3,:3]
                middle=transform_points(matrix,bounds.mean(axis=0))
                extent=np.abs(rotation)@((bounds[1]-bounds[0])*.5)
                margin=self.machine.clearance+1e-8
                candidates=iter(material.index.intersection(
                    tuple(middle-extent-margin)+tuple(middle+extent+margin)))
                offset=transform_points(matrix,component.geometry.offset)
                worst=float('inf');batch=16
                while ids:=list(islice(candidates,batch)):
                    centers,axes,half=material.geometry_arrays(ids)
                    delta=centers-middle
                    delta/=np.maximum(np.linalg.norm(delta,axis=1)[:,None],1e-20)
                    directions=np.empty((len(centers),7,3))
                    directions[:,:3]=axes.transpose(0,2,1)
                    directions[:,3:6]=rotation.T
                    directions[:,6]=delta
                    lo,hi=_component_projection(component,matrix,bounds,middle,directions,offset=offset)
                    local=np.einsum('bki,bij->bkj',directions,axes)
                    ext=(half[:,0,None]*np.abs(local[:,:,0])
                         +half[:,1,None]*_radial_norm(local)
                         +half[:,2,None]*np.abs(local[:,:,2]))
                    proj=np.einsum('bki,bi->bk',directions,centers)
                    gaps=np.maximum(lo-(proj+ext),(proj-ext)-hi)
                    worst=min(worst,float(gaps.max(axis=1).min()))
                    if worst<=self.machine.clearance-cap:return -cap
                    batch=256
                if worst<float('inf'):
                    best=min(best,worst-self.machine.clearance)
                    if best<=-cap:return -cap
                continue
            if (component.name==self.machine.tool and contact is not None
                    and kind in ('sphere','cylinder','cone') and not strict_cone):
                local_from_part=np.linalg.inv(frames[component.name])@frames[self.machine.bed]
                cached=None
                if (context is not None
                        and context.get('material')==(id(material),len(self.centers),len(material.beads))):
                    cached=context.get('components',{}).get(component.name)
                if cached is not None:
                    centers_c=cached['centers'];radii= cached['radii']
                    if len(centers_c):
                        local=transform_points(local_from_part,centers_c)
                        eligible=_within_bounds(local,bounds,radii+self.machine.clearance)
                        if eligible.any():
                            local_c=local[eligible];radii_c=radii[eligible]
                            collided=_shape_collisions(local_c,component.geometry,bounds,
                                                       radii_c+self.machine.clearance)
                            if collided.any():
                                axial=((local_c[collided]-np.asarray(self.machine.tcp))
                                       @unit(self.machine.tool_up))
                                near_slack=cached['near_slack'][eligible][collided]
                                slack=np.minimum(self.machine.contact_allowance-axial,near_slack)
                                best=min(best,float(slack.min()))
                                if best<=-cap:return -cap
                    continue
                groups=list(self._shape_nearby_groups(component.geometry,matrix,bounds))
                if not groups:continue
                cover_centers=np.concatenate([g[0] for g in groups])
                cover_radii=np.concatenate([g[1] for g in groups])
                nearby,radii=self._nearby_many(cover_centers,cover_radii,material_padding=True)
                if len(nearby)==0:continue
                local=transform_points(local_from_part,nearby)
                eligible=_within_bounds(local,bounds,radii+self.machine.clearance)
                if not eligible.any():continue
                if not eligible.all():
                    local,nearby,radii=local[eligible],nearby[eligible],radii[eligible]
                collided=_shape_collisions(local,component.geometry,bounds,
                                           radii+self.machine.clearance)
                if not collided.any():continue
                local_c=local[collided];centers_c=nearby[collided];radii_c=radii[collided]
                axial=(local_c-np.asarray(self.machine.tcp))@unit(self.machine.tool_up)
                slack=np.minimum(
                    self.machine.contact_allowance-axial,
                    self.machine.contact_allowance+radii_c
                    -np.linalg.norm(centers_c-np.asarray(contact),axis=1))
                best=min(best,float(slack.min()))
                if best<=-cap:return -cap
                continue
            if not self.check_pose(pose,contact,only=component.name).clear:
                return -cap
        return float(max(-cap,min(cap,best)))

    def _check_swept_pose(self, pose, contact):
        if self.assumed_solids or getattr(self.settings,'strict_cone_tip_clearance',False):
            return self.check_pose(pose, contact)
        if self.centers is not self._sweep_occupancy[0] or self.radii is not self._sweep_occupancy[1]:
            self._sweep_occupancy = self.centers, self.radii
            self._sweep_clear = OrderedDict()
            self._sweep_blocked = OrderedDict()
        # check_pose compares material centers, assumed solids and the
        # contact point in the bed/part frame, and machine-component pairs by
        # their relative transforms. Therefore its result depends only on
        # each colliding component's transform relative to the bed frame,
        # not on the absolute world placement or on non-colliding carriage
        # transforms. Distinct yaw allocations and Euler winding aliases of
        # the same posture share these relative frames (FK differences are
        # below 1e-14) and had repeated the complete material proof. Key by
        # the rounded bed-relative frames of the colliding components; the
        # 1e-10 rounding only collapses floating-point aliases, far below
        # every configured collision tolerance. Only clear proxy results
        # enter this cache; appended material still forces the prefix recheck
        # below and failed results are still compared with the material
        # prefix marker.
        frames = pose.frames
        inverse_bed = np.linalg.inv(frames[self.machine.bed])
        relative = tuple(np.round(inverse_bed @ frames[component.name], 10).tobytes()
                         for component in self.components)
        key = (relative,
               None if contact is None else np.ascontiguousarray(contact, dtype=np.float64).tobytes(),
               self.machine.clearance, self.machine.contact_allowance, self.machine.nozzle_diameter, getattr(self.settings,'strict_cone_tip_clearance',False))
        prior = self._sweep_clear.get(key)
        count = len(self.centers)
        blocked = self._sweep_blocked.get(key)
        if blocked is not None:
            prior_count, marker, blocked_result = blocked
            if (count >= prior_count and (prior_count == 0 or (count and self.centers[prior_count-1] is marker))):
                # Additional deposited beads cannot remove an already
                # certified collision. Reuse the exact failure witness while
                # the old sphere prefix is unchanged.
                self._sweep_blocked.move_to_end(key)
                return CollisionResult(blocked_result.clear, blocked_result.reason,
                                       blocked_result.pair, blocked_result.fraction,
                                       blocked_result.samples, blocked_result._sphere_clear)
            self._sweep_blocked.pop(key, None)
        prior_count = prior[1] if prior is not None else -1
        if (prior is not None and 0 <= count-prior_count <= 128
                and (prior_count == 0 or self.centers[prior_count-1] is prior[2])):
            # Both calls use the same immutable forward pose and exact tip
            # contact. Accepted deposited spheres are append-only. Only
            # cleared proxy checks qualify, without separate bead proofs.
            if count == prior_count:
                self.kinematics.check_limits(pose.q)
                result = CollisionResult(True, _sphere_clear=True)
            else:
                result = self.check_pose(pose, contact, _sphere_prefix=prior_count)
        else:
            result = self.check_pose(pose, contact)
        if result.clear and getattr(result, "_sphere_clear", False):
            marker = self.centers[-1] if count else None
            self._sweep_clear[key] = pose, count, marker
            self._sweep_clear.move_to_end(key)
            if len(self._sweep_clear) > 256:
                self._sweep_clear.popitem(last=False)
        elif not result.clear:
            self._sweep_clear.pop(key, None)
            marker = self.centers[count-1] if count else None
            self._sweep_blocked[key] = (count, marker, result)
            self._sweep_blocked.move_to_end(key)
            if len(self._sweep_blocked) > 256:
                self._sweep_blocked.popitem(last=False)
        else:
            # A clear result obtained by a full bead proof is not reused:
            # appended material can invalidate it and the proof is not a
            # simple all-clear sphere certificate.
            self._sweep_clear.pop(key, None)
            self._sweep_blocked.pop(key, None)
        return result

    def axisymmetric_tool_material_clear(self,point,up,contact=None):
        """Reject material-obstructed axial tools before allocating IK poses.

        None means this shape/TCP is unsupported. True is only a proposal:
        full machine, travel, deposition and support checks remain mandatory.
        Axial primitives at a fixed part TCP/up have the same solid for every
        bed/head yaw allocation. Only definite rejection is reused; a clear
        result never broadens final check_pose acceptance.
        """
        tool=self.kinematics.components[self.machine.tool];geometry=tool.geometry
        tcp=np.asarray(self.machine.tcp)
        if (not tool.collision or geometry.kind not in ('cone','cylinder','sphere')
                or tuple(self.machine.tool_up)!=(0,0,1) or np.any(tcp[:2]!=0)
                or np.any(np.asarray(geometry.offset)[:2]!=0)):return None
        bounds=self.bounds.get(tool.name)
        if bounds is None:return None
        point=np.asarray(point);n=unit(up)
        if getattr(self.settings,'strict_cone_tip_clearance',False) and geometry.kind=='cone' and self.has_material_geometry():
            return None  # real-bead proof at the complete pose, not sphere rejection
        if not self.centers and not self.assumed_solids:
            return True
        if self.material_bounds is not None:
            # A TCP-centred enclosing ball is independent of the orientation.
            # This only rejects remote occupancy; potential contact still uses
            # the same axial cover, exact shape distances and real bead logic.
            dz = geometry.offset[2]-tcp[2]
            if geometry.kind == 'sphere':
                reach = abs(dz)+geometry.radius
            elif geometry.kind == 'cone':
                reach = hypot(geometry.radius, max(abs(dz), abs(dz-geometry.height)))
            else:
                reach = hypot(geometry.radius, abs(dz)+geometry.height/2)
            reach += self.machine.clearance
            # Scale slack for large coordinates; retain doubtful boundary cases.
            slack = 1e-8+8*np.finfo(float).eps*(np.max(abs(point))+reach)
            extent = reach+slack
            if (point+extent < self.material_bounds[0]).any() or (point-extent > self.material_bounds[1]).any():
                return True
        helper=np.array([1.,0.,0.]) if abs(n[0])<.8 else np.array([0.,1.,0.])
        x=unit(np.cross(helper,n));rotation=np.column_stack((x,np.cross(n,x),n))
        frame=np.eye(4);frame[:3,:3]=rotation;frame[:3,3]=point-rotation@tcp
        nearby,radii=self._shape_nearby(geometry,frame,bounds,1e-8)
        if not len(nearby):return True
        local=(nearby-point)@rotation+tcp
        eligible=_within_bounds(local,bounds,radii+self.machine.clearance)
        if not eligible.any():return True
        local,nearby,radii=local[eligible],nearby[eligible],radii[eligible]
        strict_cone=getattr(self.settings,'strict_cone_tip_clearance',False) and geometry.kind=='cone'
        local_contact=(np.asarray(contact)-point)@rotation+tcp if strict_cone and contact is not None else None
        cut=cone_contact_cut(self.machine,geometry,local_contact) if strict_cone else 0.
        collided=_shape_collisions(local,geometry,bounds,radii+self.machine.clearance-1e-8,tip_cut=cut)
        if cut:
            collided |= _shape_collisions(local,geometry,bounds,radii-1e-8)
        if contact is not None and not strict_cone:
            near=np.linalg.norm(nearby-contact,axis=1)<=self.machine.contact_allowance+radii+1e-8
            collided &= ~(near & ((local[:,2]-tcp[2])<self.machine.contact_allowance+1e-8))
        if np.any(collided) and self.has_material_geometry():
            # The rotationally invariant sphere proxy cannot prove intersection
            # of the real flattened bead. Full pose/solid checks must decide.
            return None
        return not bool(np.any(collided))

    @timed('collision.material_clearance')
    def material_clearance(self,pose,contact,cap):
        """Capped component-to-bead margin for advisory scheduling only.

        A capped query initially searches a small radius. If the true margin
        is within that radius, every bead outside the returned cover envelope
        has a strictly larger proxy lower bound, so the exact minimum is
        already known. Otherwise the radius expands to the best margin found
        (bounded by cap), and the same exact distance predicate is evaluated.
        """
        inverse_bed=np.linalg.inv(pose.frames[self.machine.bed]);best=float(cap)
        cap=float(cap)
        if cap<=0:return cap
        for component in self.components:
            if component.name==self.machine.bed:continue
            matrix=pose.frames[component.name];bounds=self.bounds[component.name]
            frame=inverse_bed@matrix
            local_from_part=np.linalg.inv(matrix)@pose.frames[self.machine.bed]
            strict_cone=(getattr(self.settings,'strict_cone_tip_clearance',False) and component.name==self.machine.tool
                         and component.geometry.kind=='cone')
            local_contact=(transform_points(local_from_part,contact)
                           if strict_cone and contact is not None else None)
            cut=cone_contact_cut(self.machine,component.geometry,local_contact) if strict_cone else 0.
            limit=min(cap,.5)
            while True:
                nearby,radii=self._shape_nearby(component.geometry,frame,bounds,limit)
                component_best=None
                if len(nearby):
                    local=transform_points(local_from_part,nearby)
                    distances=(cone_distance(local,component.geometry,tip_cut=cut) if component.geometry.kind=='cone'
                               else signed_shape_distance(local,component.geometry,bounds))-radii-self.machine.clearance
                    if cut:
                        distances=np.minimum(distances,cone_distance(local,component.geometry)-radii)
                    if component.name==self.machine.tool and contact is not None and not strict_cone:
                        immediate=(np.linalg.norm(nearby-contact,axis=1)<=self.machine.contact_allowance+radii)
                        immediate&=((local-np.asarray(self.machine.tcp))@unit(self.machine.tool_up)<self.machine.contact_allowance)
                        distances=distances[~immediate]
                    if len(distances):
                        component_best=float(distances.min())
                        if component_best<best:best=component_best
                if limit>=cap or (component_best is not None and component_best<=limit):break
                limit=min(cap,max(limit*2,(component_best+1e-6) if component_best is not None else limit*2))
        return best

    def travel_contact(self, pose, endpoints):
        """Use the nearest permitted tool-tip contact at a travel pose."""
        tip_part = transform_points(np.linalg.inv(pose.frames[self.machine.bed]), pose.tip)
        distances = np.linalg.norm(np.asarray(endpoints)-tip_part, axis=1)
        index = int(np.argmin(distances))
        return endpoints[index] if distances[index] <= self.machine.contact_allowance else None

    def _continuous_affine_clear(self, first, last, changed):
        """Certify a complete linear translation interval, not just samples.

        Only topology-proven affine translations may use endpoint bounds.
        A single fixed separating direction must clear every machine pair;
        every component's swept box must be disjoint from all material.
        Anything unresolved falls back to the full sampled implementation.
        """
        if getattr(self.settings,'strict_cone_tip_clearance',False) and self.has_material_geometry():return False
        if self.centers and self.material_bounds is None:return False
        # Cheap scheduling gate: a near-material TCP is unlikely to certify
        # an entire remote move. Declining this optional proof has no effect
        # on feasibility, only on whether ordinary samples are evaluated.
        if self.material_bounds is not None:
            bed=first.frames[self.machine.bed]
            tip=bed[:3,:3].T@(first.tip-bed[:3,3])
            if not np.any((tip<self.material_bounds[0]-2.)|(tip>self.material_bounds[1]+2.)):
                return False
        ik=getattr(self.kinematics,'generic_ik',None)
        if (ik is None or self.assumed_solids or
                not all(i in ik.affine_translation_axes for i in np.flatnonzero(changed))):
            return False
        f0,f1=first.frames,last.frames
        inverse0=np.linalg.inv(f0[self.machine.bed])
        inverse1=np.linalg.inv(f1[self.machine.bed])
        boxes={}
        # Fail quickly for the normal near-material deposition case. A proof
        # of continuous separation needs no narrow-phase queries at all.
        for component in self.components:
            if component.name==self.machine.bed or self.material_bounds is None:continue
            a=inverse0@f0[component.name];b=inverse1@f1[component.name]
            center,half=self._box_geometry[component.name]
            c0=transform_points(a,center);c1=transform_points(b,center)
            guard=1e-7+64*np.finfo(float).eps*(np.abs(c0).max()+np.abs(c1).max()+half.sum())
            extent=np.abs(a[:3,:3])@half+self.machine.clearance+guard
            if not np.any((np.maximum(c0,c1)+extent<self.material_bounds[0]) |
                          (np.minimum(c0,c1)-extent>self.material_bounds[1])):return False
        def box(component):
            name=component.name
            if name not in boxes:
                a,b=f0[name],f1[name];center,half=self._box_geometry[name]
                boxes[name]=(transform_points(a,center),transform_points(b,center),a[:3,:3],half+self.machine.clearance/2)
            return boxes[name]
        for a,b in self._collision_pairs:
            a0,a1,axes_a,ha=box(a);b0,b1,axes_b,hb=box(b)
            axes=np.column_stack((axes_a,axes_b));delta0=(b0-a0)@axes;delta1=(b1-a1)@axes
            radius=ha@(np.abs(axes_a.T@axes)+1e-10)+hb@(np.abs(axes_b.T@axes)+1e-10)
            guard=1e-7+64*np.finfo(float).eps*(np.abs(a0).max()+np.abs(a1).max()+np.abs(b0).max()+np.abs(b1).max()+ha.sum()+hb.sum())
            if not np.any((np.minimum(delta0,delta1)>radius+guard)|
                          (np.maximum(delta0,delta1)<-radius-guard)):return False
        return True

    @timed('collision.sweep')
    def sweep(self, start, end, contact=None, travel=False):
        q0, q1 = np.asarray(start), np.asarray(end)
        delta = abs(q1-q0)
        resolution = np.where(self.kinematics.rotary, self.settings.collision_step_deg, self.settings.collision_step_mm)
        p0, p1 = self.kinematics.forward(q0), self.kinematics.forward(q1)
        frames0, frames1 = p0.frames, p1.frames
        spatial = max(np.linalg.norm(frames1[c.name][:3, 3]-frames0[c.name][:3, 3]) for c in self.machine.components)
        joint_step = q1-q0
        contact_function = callable(contact)
        contact_pair = contact is not None and not contact_function and np.asarray(contact).shape == (2, 3)
        contact_step = contact[1]-contact[0] if contact_pair and not travel else None
        count = max(1, int(np.ceil(np.max(delta/resolution))), int(np.ceil(spatial/self.settings.collision_step_mm)))
        continuous_clear = count >= 4 and self._continuous_affine_clear(p0,p1,delta>0.)
        if continuous_clear:
            # Convex joint limits also hold throughout linear interpolation.
            # Preserve endpoint validation and the sample-by-sample audit.
            self.kinematics.check_limits(q0);self.kinematics.check_limits(q1)
            self.audit.emit('continuous_affine_clear','Certified an entire fixed-orientation translation interval',
                            level='DEBUG',data={'samples':count+1})
        for i, fraction in enumerate(np.linspace(0, 1, count+1)):
            self.audit.checkpoint()
            pose = (p0 if i == 0 else p1 if i == count
                    else self.kinematics.forward(q0+joint_step*fraction))
            current_contact = None
            if contact is not None:
                if contact_function:
                    # An analytic curved deposition has an analytic contact
                    # point. Only the same local tool-tip exception applies.
                    current_contact = np.asarray(contact(float(fraction)),dtype=float)
                elif contact_pair:
                    if travel:
                        current_contact = self.travel_contact(pose, contact)
                    else:
                        current_contact = contact[0]+contact_step*fraction
                else:
                    current_contact = contact
            result = (CollisionResult(True, _sphere_clear=True) if continuous_clear
                      else self._check_swept_pose(pose, current_contact))
            if self.settings.record_state:
                self.audit.emit("collision_sample", "Swept-pose evaluation", level="DEBUG", data={"clear": result.clear, "fraction": float(fraction), "samples": count+1, "pair": result.pair}, math={"q": pose.q, "contact": current_contact})
            if not result.clear:
                result.fraction = float(fraction)
                result.samples = i+1
                self.audit.emit("collision", result.reason, level="DEBUG", data={"pair": result.pair, "fraction": fraction, "samples": count+1}, math={"q_start": q0, "q_end": q1, "q_tested": pose.q, "frames": pose.frames}, visual={"collision": True, "joints": pose.q, "pair": result.pair})
                return result
        self.audit.emit("collision", "Motion passed sampled collision checks", level="DEBUG", data={"samples": count+1, "linear_resolution": self.settings.collision_step_mm, "angular_resolution": self.settings.collision_step_deg}, math={"q_start": q0, "q_end": q1})
        return CollisionResult(True, samples=count+1)
