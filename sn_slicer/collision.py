from __future__ import annotations

from dataclasses import dataclass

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
    if np.any(np.abs(t) > ah+ar @ bh):
        return False
    if np.any(np.abs(t @ r) > bh+ah @ ar):
        return False
    for i in range(3):
        for j in range(3):
            ra = ah[(i+1)%3]*ar[(i+2)%3, j]+ah[(i+2)%3]*ar[(i+1)%3, j]
            rb = bh[(j+1)%3]*ar[i, (j+2)%3]+bh[(j+2)%3]*ar[i, (j+1)%3]
            value = abs(t[(i+2)%3]*r[(i+1)%3, j]-t[(i+1)%3]*r[(i+2)%3, j])
            if value > ra+rb:
                return False
    return True


def signed_shape_distance(points, geometry, bounds):
    """Analytic primitive distances; custom meshes use a conservative AABB."""
    points = np.atleast_2d(points)-np.asarray(geometry.offset)
    if geometry.kind == "sphere":
        return np.linalg.norm(points, axis=1)-geometry.radius
    if geometry.kind == "cylinder":
        q = np.column_stack((np.linalg.norm(points[:, :2], axis=1)-geometry.radius, np.abs(points[:, 2])-geometry.height/2))
        return np.linalg.norm(np.maximum(q, 0), axis=1)+np.minimum(np.max(q, axis=1), 0)
    if geometry.kind == "cone":
        # Enclosing staircase of axial cylinders, each conservatively covers
        # the cone's maximum radius in that height interval. Finer at the tip.
        z = points[:, 2]+geometry.height
        radial = np.linalg.norm(points[:, :2], axis=1)
        planes = np.linspace(0, geometry.height, 25)
        low, high = planes[:-1], planes[1:]
        radial_distance = radial[:, None]-geometry.radius*high/geometry.height
        axial_distance = np.abs(z[:, None]-(low+high)/2)-(high-low)/2
        outside = np.hypot(np.maximum(radial_distance, 0), np.maximum(axial_distance, 0))
        inside = np.minimum(np.maximum(radial_distance, axial_distance), 0)
        return np.min(outside+inside, axis=1)
    if geometry.kind == "box":
        half, center = np.asarray(geometry.size)/2, np.zeros(3)
    else:
        half, center = (bounds[1]-bounds[0])/2, bounds.mean(axis=0)-geometry.offset
    q = np.abs(points-center)-half
    return np.linalg.norm(np.maximum(q, 0), axis=1)+np.minimum(q.max(axis=1), 0)


def _within_bounds(points, bounds, radii):
    """Necessary sphere/component contact; every shape lies in its local box."""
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


@dataclass
class CollisionResult:
    clear: bool
    reason: str = ""
    pair: tuple[str, str] | None = None
    fraction: float = 1.0
    samples: int = 0


class CollisionWorld:
    """Conservative component envelopes and deposited-bead occupancy.

    Sweeps are sampled in joint and Cartesian space. This is deliberately
    reported as resolution-bounded checking, not continuous-time certification.
    """
    def __init__(self, kinematics, settings, audit, component_meshes=None):
        self.kinematics, self.settings, self.audit = kinematics, settings, audit
        self.machine = kinematics.machine
        self.components = [c for c in self.machine.components if c.collision and c.geometry.kind != "none"]
        saved = component_meshes or {}
        self.meshes = {}
        for component in self.components:
            mesh = saved.get(component.name)
            self.meshes[component.name] = (trimesh.Trimesh(mesh["vertices"], mesh["faces"], process=False)
                                           if mesh is not None else geometry_mesh(component.geometry))
        self.bounds = {n: m.bounds for n, m in self.meshes.items()}
        self.centers, self.radii = [], []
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
        if not len(lengths):return
        height=self.settings.layer_height if height is None else height
        width=self.settings.line_width if width is None else width
        spacing=min(self.settings.line_width,self.settings.layer_height)
        counts=np.maximum(1,np.ceil(lengths/spacing).astype(int))
        if counts.max() == 1:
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
            self._index_blocks[level]=(p,r,cKDTree(p))
            # Six extrema of this entire continuous occupied-material block
            # safely reject remote machine geometry before querying any beads.
            # Extrema are an acceleration, never a collision certificate.
            margin=float(np.max(r,initial=0.))
            self._block_extrema[level]=(p.min(axis=0)-margin,p.max(axis=0)+margin)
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

    def _nearby(self, center, radius):
        if len(self.centers)-self._indexed >= 128 or (not self._index_blocks and self.centers):self._index_pending()
        chunks=[];sizes=[]
        for level in sorted(self._index_blocks,reverse=True):
            bounds=self._block_extrema.get(level)
            if bounds is not None and (np.any(center+radius<bounds[0]) or np.any(center-radius>bounds[1])):
                continue
            points,radii,tree=self._index_blocks[level]
            indices=tree.query_ball_point(center,radius)
            if indices:chunks.append(points[indices]);sizes.append(radii[indices])
        if len(self.centers) > self._indexed:
            tail = np.asarray(self.centers[self._indexed:])
            mask = np.linalg.norm(tail-center, axis=1) <= radius
            if mask.any():chunks.append(tail[mask]);sizes.append(np.asarray(self.radii[self._indexed:])[mask])
        return ((np.concatenate(chunks),np.concatenate(sizes)) if chunks else (np.empty((0,3)),np.empty(0)))

    def _nearby_many(self, centers, radius):
        """Exact union of KD ball queries, preserving bead identity."""
        centers=np.asarray(centers)
        radius=np.broadcast_to(radius,(len(centers),))
        if len(centers)==1:return self._nearby(centers[0],float(radius[0]))
        if len(self.centers)-self._indexed>=128 or (not self._index_blocks and self.centers):self._index_pending()
        chunks=[];sizes=[]
        query_min=np.min(centers-radius[:,None],axis=0)
        query_max=np.max(centers+radius[:,None],axis=0)
        for level in sorted(self._index_blocks,reverse=True):
            bounds=self._block_extrema.get(level)
            if bounds is not None and (np.any(query_max<bounds[0]) or np.any(query_min>bounds[1])):
                continue
            points,radii,tree=self._index_blocks[level]
            # The union below already sorts the result. Sorting every
            # individual KD-tree result repeats that work.
            groups=tree.query_ball_point(centers, radius, return_sorted=False)
            indices = _ball_query_union(groups)
            if len(indices):
                chunks.append(points[indices])
                sizes.append(radii[indices])
        if len(self.centers)>self._indexed:
            tail=np.asarray(self.centers[self._indexed:])
            mask=np.any(np.linalg.norm(tail[:,None,:]-centers[None,:,:],axis=2)<=radius,axis=1)
            if mask.any():chunks.append(tail[mask]);sizes.append(np.asarray(self.radii[self._indexed:])[mask])
        return ((np.concatenate(chunks),np.concatenate(sizes)) if chunks else (np.empty((0,3)),np.empty(0)))

    def _component_nearby(self, center, axes, half, extra=0.):
        """Cover a slender oriented box by up to eight enclosing slab balls.

        Every box point belongs to a slab and its enclosing ball. Inflating
        each ball by the maximum bead radius + clearance therefore retains
        every sphere that can intersect the box. This is broad phase only.
        """
        half=np.asarray(half);longest=int(np.argmax(half))
        cross=float(np.linalg.norm(np.delete(half,longest)))
        if cross<=1e-12 or half[longest]<=2*cross:
            return self._nearby(center,np.linalg.norm(half)+self.maximum_bead_radius+self.machine.clearance+extra)
        count=min(8,int(np.ceil(half[longest]/cross)))
        spacing=2*half[longest]/count
        offsets=-half[longest]+(np.arange(count)+.5)*spacing
        centers=np.asarray(center)+offsets[:,None]*axes[:,longest]
        radius=np.hypot(cross,half[longest]/count)+self.maximum_bead_radius+self.machine.clearance+extra+1e-8
        return self._nearby_many(centers,radius)

    def _shape_nearby(self,geometry,frame,bounds,extra=0.):
        """Conservative primitive covers; final shape distances are unchanged."""
        kind=geometry.kind
        if kind=='sphere':
            centers=np.asarray(geometry.offset)[None,:];radii=np.array([geometry.radius])
        elif kind in ('cylinder','cone'):
            aspect=geometry.height/max(2*geometry.radius,1e-12)
            count=8 if kind=='cone' else int(np.clip(np.ceil(aspect),1,8))
            planes=np.linspace(-geometry.height if kind=='cone' else -geometry.height/2,
                               0. if kind=='cone' else geometry.height/2,count+1)
            centers=np.zeros((count,3));centers[:,2]=(planes[:-1]+planes[1:])/2
            centers+=np.asarray(geometry.offset)
            radial=(geometry.radius*np.arange(1,count+1)/count if kind=='cone' else np.full(count,geometry.radius))
            radii=np.hypot(radial,np.diff(planes)/2)
        else:
            return self._component_nearby(transform_points(frame,bounds.mean(axis=0)),frame[:3,:3],(bounds[1]-bounds[0])/2,extra)
        return self._nearby_many(transform_points(frame,centers),radii+self.maximum_bead_radius+self.machine.clearance+extra+1e-8)

    def check_pose(self, pose, contact=None):
        self.kinematics.check_limits(pose.q)
        boxes = {}
        for component in self.components:
            matrix = pose.frames[component.name]
            bounds = self.bounds[component.name]
            boxes[component.name] = (transform_points(matrix, bounds.mean(axis=0)), matrix[:3, :3], (bounds[1]-bounds[0])/2)
        for i, a in enumerate(self.components):
            for b in self.components[i+1:]:
                if b.name in a.ignore_collisions_with or a.name in b.ignore_collisions_with:
                    continue
                # Physically joined neighbors intentionally meet at a joint.
                if a.parent == b.name or b.parent == a.name:
                    continue
                if box_overlap(*boxes[a.name], *boxes[b.name], self.machine.clearance/2):
                    return CollisionResult(False, "Machine component envelopes overlap", (a.name, b.name))
        inverse_bed = np.linalg.inv(pose.frames[self.machine.bed])
        for component in self.components:
            if component.name == self.machine.bed:
                continue
            center, _, half = boxes[component.name]
            center_part = transform_points(inverse_bed, center)
            if self.material_bounds is not None:
                part_axes = inverse_bed[:3, :3] @ pose.frames[component.name][:3, :3]
                extent = np.abs(part_axes) @ half+self.machine.clearance
                # An enclosing component box separated from the enclosing
                # material box cannot touch any deposited bead. Keep this
                # rejection in the part frame for arbitrary bed transforms.
                if np.any(center_part+extent < self.material_bounds[0]) or np.any(center_part-extent > self.material_bounds[1]):
                    continue
            for name, solid in self.assumed_solids:
                if np.all(center_part > solid.bounds[0]) and np.all(center_part < solid.bounds[1]) and solid.contains([center_part])[0]:
                    return CollisionResult(False, "Machine component lies inside assumed prerequisite solid", (component.name, name))
            part_frame=inverse_bed@pose.frames[component.name]
            nearby, radii = self._shape_nearby(component.geometry,part_frame,self.bounds[component.name])
            if len(nearby) == 0:
                continue
            local = transform_points(np.linalg.inv(pose.frames[component.name]) @ pose.frames[self.machine.bed], nearby)
            # A large enclosing query sphere includes much material below the
            # nozzle tip. Reject individual bead spheres outside the component
            # box before allocating the 24-cylinder cone distance matrices.
            eligible = _within_bounds(local, self.bounds[component.name], radii+self.machine.clearance)
            if not eligible.any():
                continue
            local, nearby, radii = local[eligible], nearby[eligible], radii[eligible]
            distances = signed_shape_distance(local, component.geometry, self.bounds[component.name])
            collided = distances < radii+self.machine.clearance
            if contact is not None and component.name == self.machine.tool:
                # Only the immediate deposition contact is exempt, never the
                # arm/hotend, distant material, or the entire active chunk.
                near_contact = np.linalg.norm(nearby-contact, axis=1) <= self.machine.contact_allowance+radii
                tip_local = np.asarray(self.machine.tcp)
                axial = (local-tip_local) @ unit(self.machine.tool_up)
                collided &= ~(near_contact & (axial < self.machine.contact_allowance))
            if np.any(collided):
                if self.has_material_geometry():
                    from .material_collision import bead_separated
                    if bead_separated(self,component,pose,self.material_geometry):
                        # All real bead solids have certified separating planes.
                        # Overlapping enclosing spheres alone prove no contact.
                        continue
                return CollisionResult(False, "Tool or machine intersects already deposited material", (component.name, "printed_material"))
        return CollisionResult(True)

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
        helper=np.array([1.,0.,0.]) if abs(n[0])<.8 else np.array([0.,1.,0.])
        x=unit(np.cross(helper,n));rotation=np.column_stack((x,np.cross(n,x),n))
        frame=np.eye(4);frame[:3,:3]=rotation;frame[:3,3]=point-rotation@tcp
        nearby,radii=self._shape_nearby(geometry,frame,bounds,1e-8)
        if not len(nearby):return True
        local=(nearby-point)@rotation+tcp
        eligible=_within_bounds(local,bounds,radii+self.machine.clearance)
        if not eligible.any():return True
        local,nearby,radii=local[eligible],nearby[eligible],radii[eligible]
        collided=signed_shape_distance(local,geometry,bounds)<radii+self.machine.clearance-1e-8
        if contact is not None:
            near=np.linalg.norm(nearby-contact,axis=1)<=self.machine.contact_allowance+radii+1e-8
            collided &= ~(near & ((local[:,2]-tcp[2])<self.machine.contact_allowance+1e-8))
        if np.any(collided) and self.has_material_geometry():
            # The rotationally invariant sphere proxy cannot prove intersection
            # of the real flattened bead. Full pose/solid checks must decide.
            return None
        return not bool(np.any(collided))

    def material_clearance(self,pose,contact,cap):
        """Capped component-to-bead margin for advisory scheduling only."""
        inverse_bed=np.linalg.inv(pose.frames[self.machine.bed]);best=float(cap)
        for component in self.components:
            if component.name==self.machine.bed:continue
            matrix=pose.frames[component.name];bounds=self.bounds[component.name]
            center=transform_points(inverse_bed@matrix,bounds.mean(axis=0))
            nearby,radii=self._shape_nearby(component.geometry,inverse_bed@matrix,bounds,cap)
            if not len(nearby):continue
            local=transform_points(np.linalg.inv(matrix)@pose.frames[self.machine.bed],nearby)
            distances=signed_shape_distance(local,component.geometry,bounds)-radii-self.machine.clearance
            if component.name==self.machine.tool:
                immediate=(np.linalg.norm(nearby-contact,axis=1)<=self.machine.contact_allowance+radii)
                immediate&=((local-np.asarray(self.machine.tcp))@unit(self.machine.tool_up)<self.machine.contact_allowance)
                distances=distances[~immediate]
            if len(distances):best=min(best,float(distances.min()))
        return best

    def travel_contact(self, pose, endpoints):
        """Use the nearest permitted tool-tip contact at a travel pose."""
        tip_part = transform_points(np.linalg.inv(pose.frames[self.machine.bed]), pose.tip)
        distances = np.linalg.norm(np.asarray(endpoints)-tip_part, axis=1)
        index = int(np.argmin(distances))
        return endpoints[index] if distances[index] <= self.machine.contact_allowance else None

    def sweep(self, start, end, contact=None, travel=False):
        q0, q1 = np.asarray(start), np.asarray(end)
        delta = abs(q1-q0)
        resolution = np.where(self.kinematics.rotary, self.settings.collision_step_deg, self.settings.collision_step_mm)
        p0, p1 = self.kinematics.forward(q0), self.kinematics.forward(q1)
        spatial = max(np.linalg.norm(p1.frames[c.name][:3, 3]-p0.frames[c.name][:3, 3]) for c in self.machine.components)
        count = max(1, int(np.ceil(np.max(delta/resolution))), int(np.ceil(spatial/self.settings.collision_step_mm)))
        for i, fraction in enumerate(np.linspace(0, 1, count+1)):
            self.audit.checkpoint()
            pose = (p0 if i == 0 else p1 if i == count
                    else self.kinematics.forward(q0+(q1-q0)*fraction))
            current_contact = None
            if contact is not None:
                if callable(contact):
                    # An analytic curved deposition has an analytic contact
                    # point. Only the same local tool-tip exception applies.
                    current_contact = np.asarray(contact(float(fraction)),dtype=float)
                elif np.asarray(contact).shape == (2, 3):
                    if travel:
                        current_contact = self.travel_contact(pose, contact)
                    else:
                        current_contact = contact[0]+(contact[1]-contact[0])*fraction
                else:
                    current_contact = contact
            result = self.check_pose(pose, current_contact)
            if self.settings.record_state:
                self.audit.emit("collision_sample", "Swept-pose evaluation", level="DEBUG", data={"clear": result.clear, "fraction": float(fraction), "samples": count+1, "pair": result.pair}, math={"q": pose.q, "contact": current_contact})
            if not result.clear:
                result.fraction = float(fraction)
                result.samples = i+1
                self.audit.emit("collision", result.reason, level="DEBUG", data={"pair": result.pair, "fraction": fraction, "samples": count+1}, math={"q_start": q0, "q_end": q1, "q_tested": pose.q, "frames": pose.frames}, visual={"collision": True, "joints": pose.q, "pair": result.pair})
                return result
        self.audit.emit("collision", "Motion passed sampled collision checks", level="DEBUG", data={"samples": count+1, "linear_resolution": self.settings.collision_step_mm, "angular_resolution": self.settings.collision_step_deg}, math={"q_start": q0, "q_end": q1})
        return CollisionResult(True, samples=count+1)
