"""Execute printer commands and reconstruct deposited material in bed coordinates."""
from __future__ import annotations

import os
from dataclasses import dataclass
from math import prod

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .audit import PlanningError
from .config import Machine, Settings
from .geometry import allowed_path, geometry_mesh
from .kinematics import Kinematics
from .math3d import unit


MAX_GRID_POINTS = 26_000_000
MAX_MOTION_SAMPLES = 600_000
MAX_SURFACE_POINTS = 2_000_000


@dataclass
class Bead:
    start: np.ndarray
    end: np.ndarray
    axes: np.ndarray
    radii: np.ndarray
    start_time: float
    end_time: float
    flat_sided: bool = True


@dataclass
class SimulationResult:
    machine: Machine
    joints: np.ndarray
    times: np.ndarray
    beads: list[Bead]
    mesh: trimesh.Trimesh
    metrics: dict

    def joints_at(self, seconds):
        end = int(np.clip(np.searchsorted(self.times, seconds, side="right"), 1, len(self.times)-1))
        u = np.clip((seconds-self.times[end-1])/(self.times[end]-self.times[end-1]), 0, 1)
        return self.joints[end-1]+u*(self.joints[end]-self.joints[end-1])


@dataclass
class MotionCommand:
    joints: list[float]
    seconds: float
    extrusion: float


@dataclass
class GCodeProgram:
    machine: dict
    settings: dict
    instructions: list[MotionCommand]
    complete: bool = True
    preview: bool = False


def load_generated_gcode(path, machine, settings):
    """Read the program's documented G21/G90/M83/G93 dialect strictly."""
    letters = {axis.letter for axis in machine.axes if axis.letter}
    if len(letters) != len(machine.axes):
        raise PlanningError("SIM_GCODE_AXES", "Assign a G-code letter to each axis in the active machine profile")
    setup = ["G21", "G90", "M83", "G93"]
    commands, started, ended = [], 0, False
    with allowed_path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            code = line.split(";",1)[0].strip().upper()
            if not code:
                continue
            if started < len(setup) and code == setup[started]:
                started += 1
                continue
            if started == len(setup) and code == "G94" and commands and not ended:
                ended = True
                continue
            words = code.split()
            if started == len(setup) and not ended and words[0] == "G1":
                try:
                    values = {word[0]: float(word[1:]) for word in words[1:]}
                    if len(words)-1 != len(values) or set(values) != letters | {"E","F"} or not np.isfinite(list(values.values())).all() or values["F"] <= 0:
                        raise ValueError("Motion must specify all joints, relative E and positive inverse-time F")
                    commands.append(MotionCommand([values[a.letter] for a in machine.axes], 60/values["F"], values["E"]))
                except ValueError as exc:
                    raise PlanningError("SIM_GCODE_MOTION", f"Invalid generated G-code motion at line {number}: {exc}") from exc
                continue
            raise PlanningError("SIM_GCODE_DIALECT", f"Unsupported command at line {number}: {code}. Use the native .snjob for programs with custom start or end scripts.")
    if not ended:
        raise PlanningError("SIM_GCODE_INCOMPLETE", "Generated G-code is missing its G94 end marker")
    return GCodeProgram(machine.model_dump(),settings.model_dump(),commands)


def _part_pose(kin, q):
    pose = kin.forward(q)
    bed = pose.frames[kin.machine.bed]
    return bed[:3, :3].T @ (pose.tip-bed[:3, 3]), bed[:3, :3].T @ pose.up


def _part_poses(kin, joints):
    return list(zip(*kin.part_poses(joints)))


def _stroke(a, b, up, radius_height, radius_side, start_time, end_time):
    delta = b-a
    tangent = unit(delta)
    height_axis = unit(up-tangent*np.dot(up, tangent))
    side = np.cross(height_axis, tangent)
    axes = np.column_stack((tangent, side, height_axis))
    return Bead(a-radius_height*up, b-radius_height*up, axes,
                np.array([radius_side, radius_side, radius_height]), start_time, end_time)


def _blob(tip, up, volume, start_time, end_time):
    radius = np.cbrt(3*volume/(4*np.pi))
    center = tip-radius*up
    return Bead(center, center, np.eye(3), np.full(3, radius), start_time, end_time, flat_sided=False)


def _bounds(bead):
    weighted = bead.axes*bead.radii
    extent = np.abs(weighted).sum(axis=1) if bead.flat_sided else np.linalg.norm(weighted, axis=1)
    return np.minimum(bead.start, bead.end)-extent, np.maximum(bead.start, bead.end)+extent


def _deposition_trace(kin, start, delta, fractions, pitch, checkpoint):
    samples = []
    budget = 1+8*len(fractions)

    def refine(u0, u1, pose0, pose1, depth, midpoint=None):
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise PlanningError("SIM_MOTION_RESOLUTION", "A commanded extrusion has unresolved motion at this reconstruction spacing")
        mid = (u0+u1)*.5
        pose = _part_pose(kin, start+mid*delta) if midpoint is None else midpoint
        error = np.linalg.norm(pose[0]-(pose0[0]+pose1[0])*.5)
        if error > pitch/4 or min(np.dot(pose[1],pose0[1]),np.dot(pose[1],pose1[1])) < .996:
            if depth >= 12:
                raise PlanningError("SIM_MOTION_RESOLUTION", "A commanded extrusion has unresolved tool curvature")
            refine(u0,mid,pose0,pose,depth+1)
            refine(mid,u1,pose,pose1,depth+1)
        else:
            samples.append((u1,*pose1))

    endpoints = _part_poses(kin, start+fractions[:, None]*delta)
    midpoints = _part_poses(kin, start+((fractions[:-1]+fractions[1:])*.5)[:, None]*delta)
    samples.append((fractions[0], *endpoints[0]))
    for index, (a, b) in enumerate(zip(fractions[:-1], fractions[1:])):
        if index % 64 == 0:
            checkpoint()
        refine(a, b, endpoints[index], endpoints[index+1], 0, midpoints[index])
    fractions, positions, ups = zip(*samples)
    return np.asarray(fractions), np.asarray(positions), np.asarray(ups)


def _execute(machine, settings, commands, pitch, checkpoint, progress, bead_model='nominal_height'):
    """Read q, time and E only. In particular, never read planned XYZ or normals."""
    kin = Kinematics(machine)
    joints = np.asarray([kin.home.tolist(), *[c.joints for c in commands]], dtype=float)
    seconds = np.array([c.seconds for c in commands], dtype=float)
    filament = np.array([c.extrusion for c in commands], dtype=float)
    if joints.shape != (len(commands)+1, len(machine.axes)) or not np.isfinite(joints).all():
        raise PlanningError("SIM_JOINTS", "Program contains missing or nonfinite joint coordinates")
    if np.any(joints < kin.minimum-1e-6) or np.any(joints > kin.maximum+1e-6):
        raise PlanningError("SIM_JOINT_LIMIT", "Program exceeds the selected machine's joint limits")
    times = np.r_[0., np.cumsum(seconds)]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or not np.isfinite(filament).all():
        raise PlanningError("SIM_INSTRUCTION", "Program contains invalid durations or extrusion")
    resolution = np.where(kin.rotary, 2., max(.25, 4*pitch))
    radius = machine.filament_diameter/2
    area = np.pi*radius*radius
    if not np.isfinite(area) or area <= 0:
        raise PlanningError("SIM_FILAMENT", "The filament cross-section exceeds the numerical range")
    beads, debt, volume_total, blobs, samples = [], 0., 0., 0, 0
    planar_z=planar_height=plane_normal=None
    plane_epsilon=max(1e-7,min(settings.position_tolerance,settings.layer_height*.02))
    for i, e in enumerate(filament):
        if i % 64 == 0:
            checkpoint()
            progress("Executing printer commands", i/len(commands)*.45)
        start, end = joints[i:i+2]
        delta = end-start
        if e <= 0:
            debt -= e
            repaid = volume = 0.
        else:
            repaid = min(debt, e)
            debt -= repaid
            volume = (e-repaid)*area
        if volume <= 1e-12 and (kin.analytic_cartesian or kin.wrist_sequence):
            # The verified rigid stock transforms are defined along the whole
            # line between legal joint endpoints. Playback evaluates that line.
            continue
        count = max(1, int(np.ceil(np.max(np.abs(delta)/resolution))))
        samples += count+1
        if samples > MAX_MOTION_SAMPLES:
            raise PlanningError("SIM_MOTION_BUDGET", "The program exceeds the simulation motion-sample budget")
        if volume <= 1e-12:
            # Execute nondeposition blocks too, including intermediate custom
            # transforms whose endpoints alone cannot expose domain failures.
            for j, u in enumerate(np.linspace(0, 1, count+1)):
                if j % 64 == 0:
                    checkpoint()
                kin.forward(start+u*delta)
            continue
        if not np.isfinite(volume) or volume > 1e7:
            raise PlanningError("SIM_EXTRUSION", "A command requests an unrepresentable extrusion volume", instruction=i+1)
        fractions = np.linspace(repaid/e, 1., count+1)
        fractions, positions, ups = _deposition_trace(kin,start,delta,fractions,pitch,checkpoint)
        samples += len(positions)-count-1
        if samples > MAX_MOTION_SAMPLES:
            raise PlanningError("SIM_MOTION_BUDGET", "The program exceeds the simulation motion-sample budget")
        lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        total_length = float(lengths.sum())
        volume_total += volume
        if total_length < 1e-8:
            beads.append(_blob(positions[-1], ups[-1], volume, times[i]+fractions[0]*seconds[i], times[i+1]))
            blobs += 1
            continue
        # A flattened bead shares faces with adjacent full-density tracks and
        # layers. Independent ellipses falsely left voids between those tracks.
        # Fixed nozzle standoff determines bead height; material per unit path
        # determines width. Reduced flow is not necessarily a shorter layer.
        # Use actual TCP/up samples, never planned position/normal annotations.
        cross_section = volume/total_length
        height=settings.layer_height
        recorded_height=getattr(commands[i],'bead_height',None)
        if bead_model=='legacy':
            height=min(height,cross_section/settings.line_width)
        elif recorded_height is not None:
            if not np.isfinite(recorded_height) or recorded_height<=0:
                raise PlanningError('SIM_BEAD_HEIGHT','A recorded physical bead height must be finite and positive',instruction=i+1)
            height=float(recorded_height)
            planar_z=planar_height=plane_normal=None
        elif np.max(np.abs(ups-ups[0]))<1e-8 and np.ptp(positions@ups[0])<1e-7:
            normal=ups[0];z=float(np.mean(positions@normal))
            same_family=plane_normal is not None and np.linalg.norm(plane_normal-normal)<1e-8
            if not same_family or abs(z-planar_z)>plane_epsilon:
                step=z-planar_z if same_family else z if not beads and np.linalg.norm(normal-[0.,0.,1.])<1e-8 else height
                planar_height=min(height,step) if step>plane_epsilon else height
                planar_z=z;plane_normal=normal.copy()
            height=planar_height
        else:
            planar_z=planar_height=plane_normal=None
        half_height = .5*height
        half_width = cross_section/(4*half_height)
        for j, length in enumerate(lengths):
            if length < 1e-12:
                continue
            a, b = positions[j:j+2]
            direction = (b-a)/length
            blend = ups[j]+ups[j+1]
            up = unit(blend) if np.linalg.norm(blend) > 1e-10 else ups[j]
            t0, t1 = times[i]+fractions[j:j+2]*seconds[i]
            if abs(np.dot(up, direction)) > .999:
                beads.append(_blob(b, up, volume*length/total_length, t0, t1))
                blobs += 1
            else:
                beads.append(_stroke(a, b, up, half_height, half_width, t0, t1))
    return joints, times, beads, volume_total, blobs


def _grid(beads, reference, pitch):
    bounds = np.array([_bounds(bead) for bead in beads])
    low, high = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    if reference is not None:
        if not reference.is_volume or not np.isfinite(reference.vertices).all():
            raise PlanningError("SIM_REFERENCE", "Volume comparison requires a finite watertight reference solid")
        low = np.minimum(low, reference.bounds[0]); high = np.maximum(high, reference.bounds[1])
    dimensions = np.ceil(high/pitch)-np.floor(low/pitch)+3
    if not np.isfinite(dimensions).all() or np.any(dimensions > MAX_GRID_POINTS) or prod(dimensions) > MAX_GRID_POINTS:
        raise PlanningError("SIM_GRID_BUDGET", "The simulation grid is too large. Increase the reconstruction spacing.", grid_dimensions=dimensions)
    if np.max(np.abs(np.r_[low, high]))/pitch > 1e12:
        raise PlanningError("SIM_GRID_ORIGIN", "Material coordinates are too far from the machine origin")
    origin = (np.floor(low/pitch)-.5)*pitch
    return origin, tuple(int(n) for n in dimensions)


def _rasterize(occupied, bead, origin, pitch):
    low, high = _bounds(bead)
    lo = np.maximum(0, np.floor((low-origin)/pitch).astype(int))
    hi = np.minimum(occupied.shape, np.ceil((high-origin)/pitch).astype(int)+1)
    window = occupied[tuple(slice(a,b) for a,b in zip(lo,hi))]
    # Slab evaluation bounds temporary memory for unusually wide beads.
    y = origin[1]+pitch*np.arange(lo[1],hi[1])[None,:,None]-bead.start[1]
    z = origin[2]+pitch*np.arange(lo[2],hi[2])[None,None,:]-bead.start[2]
    length = np.linalg.norm(bead.end-bead.start)
    slab = max(1, 150_000//max(1,window.shape[1]*window.shape[2]))
    for start in range(0,len(window),slab):
        stop = min(start+slab,len(window))
        x = origin[0]+pitch*np.arange(lo[0]+start,lo[0]+stop)[:,None,None]-bead.start[0]
        u,v,w = [x*axis[0]+y*axis[1]+z*axis[2] for axis in bead.axes.T]
        side = (v/bead.radii[1])**2
        height = (w/bead.radii[2])**2
        axial = ((u-np.clip(u,0,length))/bead.radii[0])**2
        # A continuous flat bead has circular joins in its sweep plane and
        # constant height through those joins. Ellipsoidal caps pinched every
        # artificial segment junction into an unintended cavity.
        distance = np.maximum(axial+side, height) if bead.flat_sided else axial+side+height
        window[start:stop] |= distance <= 1.+1e-9


def _mask(mesh, origin, shape, pitch):
    import pyvista as pv
    from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil

    faces = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces)).ravel()
    source = vtkPolyDataToImageStencil()
    source.SetInputData(pv.PolyData(np.asarray(mesh.vertices), faces))
    source.SetOutputOrigin(*origin)
    source.SetOutputSpacing(pitch, pitch, pitch)
    source.SetOutputWholeExtent(0,shape[0]-1,0,shape[1]-1,0,shape[2]-1)
    image = vtkImageStencilToImage()
    image.SetInputConnection(source.GetOutputPort())
    image.SetInsideValue(1); image.SetOutsideValue(0); image.SetOutputScalarTypeToUnsignedChar()
    image.Update()
    return pv.wrap(image.GetOutput()).active_scalars.reshape(shape, order="F") != 0


def _comparison_shells(occupied, target):
    """Compute the same one-voxel, six-connected morphology on CPU or CUDA."""
    backend = "scipy"
    # Large dense grids amortize dispatch and host/device copies. Small grids
    # also avoid importing or initializing CUDA.
    if occupied.size >= 4_000_000 and os.environ.get("SN_SLICER_GPU", "auto").lower() != "off":
        try:
            import cupy as cp
            from cupyx.scipy.ndimage import binary_dilation, binary_erosion

            # Leave room for driver allocations and concurrent rendering. Use
            # a private allocator so repeated simulations do not pin VRAM.
            free, _ = cp.cuda.runtime.memGetInfo()
            if 8 * occupied.size <= free // 2:
                with cp.cuda.using_allocator(cp.cuda.MemoryPool().malloc):
                    printed = cp.asarray(occupied, order="C")
                    reference = cp.asarray(target, order="C")
                    shell = reference & ~binary_erosion(reference)
                    printed_shell = printed & ~binary_erosion(printed)
                    covered = int(cp.count_nonzero(shell & binary_dilation(printed)).item())
                    return cp.asnumpy(shell), cp.asnumpy(printed_shell), covered, "cupy-cuda"
            backend = "scipy (CUDA memory budget)"
        except ImportError:
            backend = "scipy (CuPy unavailable)"
        except Exception as exc:
            # CUDA initialization, kernel compilation, allocation or execution
            # can fail independently of a valid CPU simulation.
            backend = f"scipy (CUDA fallback: {type(exc).__name__})"

    from scipy.ndimage import binary_dilation, binary_erosion

    shell = target & ~binary_erosion(target)
    printed_shell = occupied & ~binary_erosion(occupied)
    covered = int(np.count_nonzero(shell & binary_dilation(occupied)))
    return shell, printed_shell, covered, backend


def _surface_distances(reference_shell, printed_shell, origin, pitch, checkpoint=lambda:None,
                       max_points=MAX_SURFACE_POINTS):
    """Exact nearest-neighbor Hausdorff on all raster boundary points.

    Striding lexicographically ordered points can omit a whole planar face.
    Bound allocation before collecting coordinates instead of silently replacing
    the full surfaces with a biased sample. IoU is computed independently.
    """
    from scipy.spatial import cKDTree

    counts=[int(np.count_nonzero(reference_shell)),int(np.count_nonzero(printed_shell))]
    metrics={'surface_points_before_sampling':counts,'surface_points_compared':[0,0],
             'surface_distance_point_budget':max_points}
    if not all(counts):
        return {**metrics,'surface_distance_status':'not computed: empty raster surface'}
    if sum(counts)>max_points:
        return {**metrics,'surface_distance_status':'not computed: exact surface-point budget exceeded',
                'surface_distance_failure_code':'SURFACE_DISTANCE_POINT_LIMIT'}
    checkpoint()
    reference_points=np.ascontiguousarray(np.argwhere(reference_shell),dtype=float)*pitch
    printed_points=np.ascontiguousarray(np.argwhere(printed_shell),dtype=float)*pitch

    def directed(points,targets):
        checkpoint()
        tree=cKDTree(targets)
        largest=-1.;source_index=target_index=0
        for start in range(0,len(points),8192):
            checkpoint()
            distances,indices=tree.query(points[start:start+8192],k=1,eps=0.,p=2.,workers=1)
            index=int(np.argmax(distances));distance=float(distances[index])
            if distance>largest:
                largest=distance;source_index=start+index;target_index=int(indices[index])
        return largest,source_index,target_index

    reference_distance,reference_index,printed_index=directed(reference_points,printed_points)
    printed_distance,reverse_printed_index,reverse_reference_index=directed(printed_points,reference_points)
    if printed_distance>reference_distance:
        reference_index,printed_index=reverse_reference_index,reverse_printed_index
    return {**metrics,'surface_hausdorff_mm':max(reference_distance,printed_distance),
            'surface_distance_status':'complete; all raster surface points',
            'surface_distance_method':'scipy.spatial.cKDTree.query (exact eps=0, Euclidean)',
            'surface_points_compared':counts,
            'surface_distance_witness_mm':{'reference':(reference_points[reference_index]+origin).tolist(),
                                           'print':(printed_points[printed_index]+origin).tolist()}}


def simulate_program(program, reference=None, pitch=.16, *, checkpoint=lambda: None, progress=lambda *_: None, bead_model='nominal_height'):
    """Approximate a commanded print using rigid kinematics and swept bead volume.

    The source mesh is used only for the comparison lattice and reference mask.
    The material model assumes immediate placement, without thermal or sag simulation.
    """
    if program.preview or getattr(program, "stats", {}).get("testing_only"):
        raise PlanningError("SIM_CHUNK_PREVIEW", "Isolated chunk tests assume prerequisite material and cannot be executed as a standalone print")
    if not program.instructions:
        raise PlanningError("SIM_EMPTY", "The printer program contains no instructions")
    if not np.isfinite(pitch) or not .025 <= pitch <= 5:
        raise PlanningError("SIM_RESOLUTION", "Reconstruction spacing must be between 0.025 and 5 mm")
    if bead_model not in ('nominal_height','legacy'):
        raise PlanningError('SIM_BEAD_MODEL','Choose nominal_height or legacy bead reconstruction')
    machine, settings = Machine.model_validate(program.machine), Settings.model_validate(program.settings)
    recorded=sum(getattr(command,'bead_height',None) is not None for command in program.instructions)
    joints, times, beads, volume, blobs = _execute(machine, settings, program.instructions, pitch, checkpoint, progress,bead_model)
    if not beads:
        raise PlanningError("SIM_EMPTY", "The program deposits no material after retractions are repaid")
    origin, shape = _grid(beads, reference, pitch)
    occupied = np.zeros(shape, dtype=bool, order="F")
    for i, bead in enumerate(beads):
        if i % 128 == 0:
            checkpoint(); progress("Reconstructing deposited material", .45+.4*i/len(beads))
        _rasterize(occupied, bead, origin, pitch)
    count = int(np.count_nonzero(occupied))
    if count == 0:
        raise PlanningError("SIM_RESOLUTION", "No material was resolved at this spacing. Choose a finer grid.")
    checkpoint(); progress("Meshing and comparing the print", .87)
    import pyvista as pv
    image = pv.ImageData(dimensions=shape, origin=origin, spacing=(pitch,)*3)
    image.point_data["material"] = occupied.ravel(order="F").astype(np.uint8)
    surface = image.contour([.5], scalars="material", method="flying_edges")
    mesh = trimesh.Trimesh(surface.points, surface.faces.reshape(-1,4)[:,1:], process=False)
    if mesh.volume < 0:
        mesh.invert()
    metrics = {"spacing_mm": pitch, "material_model": "flattened bead with circular joins", "material_model_version": 2 if bead_model=='legacy' else 4 if recorded else 3,
               "bead_cross_section_model":bead_model,
               "height_inference":("recorded physical bead standoff; older commands fall back to observed parallel plane steps or nominal height" if recorded else "nominal standoff; smaller consecutive parallel TCP plane steps when observable; curved paths use nominal height") if bead_model!='legacy' else "height=min(nominal height,flow area/nominal width)",
               "recorded_bead_height_commands":recorded,
               "comparison_grid_origin_mm":origin.tolist(),"comparison_grid_shape":list(shape),
               "duration_seconds": float(times[-1]), "commanded_material_mm3": volume,
               "simulated_material_mm3": count*pitch**3, "blob_samples": blobs, "partial": not program.complete}
    if reference is not None:
        from scipy.spatial.distance import jaccard
        target = _mask(reference, origin, shape, pitch)
        target_count = int(np.count_nonzero(target))
        if not target_count:
            raise PlanningError("SIM_REFERENCE_RESOLUTION", "The reference is below the selected reconstruction resolution")
        overlap = int(np.count_nonzero(occupied & target))
        # SciPy supplies the established Jaccard metric. Both masks use the
        # same physical lattice, so this is volumetric intersection over union.
        similarity = 1.-float(jaccard(occupied.ravel(order='F'), target.ravel(order='F')))
        metrics.update(similarity=similarity, similarity_method='scipy.spatial.distance.jaccard', coverage=overlap/target_count,
                       excess=(count-overlap)/count, reference_volume_mm3=target_count*pitch**3,
                       printed_voxels=count,reference_voxels=target_count,intersection_voxels=overlap,
                       union_voxels=count+target_count-overlap)
        checkpoint()
        shell, printed_shell, covered, backend = _comparison_shells(occupied, target)
        metrics["surface_coverage"] = covered/np.count_nonzero(shell)
        metrics["surface_morphology_backend"] = backend
        checkpoint(); progress('Comparing reconstructed and reference surfaces', .94)
        try:
            metrics.update(_surface_distances(shell,printed_shell,origin,pitch,checkpoint))
        except MemoryError:
            # The optional distance diagnostic must not discard a completed
            # reconstruction and already-computed full-grid Jaccard metric.
            metrics.update(surface_distance_status='not computed: insufficient memory for exact surface distance',
                           surface_distance_failure_code='SURFACE_DISTANCE_MEMORY')
        del target
    bed = geometry_mesh(next(c for c in machine.components if c.name == machine.bed).geometry)
    if bed is not None and bed.is_volume:
        metrics["bed_overlap_mm3"] = int(np.count_nonzero(occupied & _mask(bed,origin,shape,pitch)))*pitch**3
    progress("Simulation ready", 1.)
    return SimulationResult(machine, joints, times, beads, mesh, metrics)
