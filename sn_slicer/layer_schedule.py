"""Bounded receding-horizon access scheduling of sibling layer fronts.

Original scheduling mathematics; no extraction from main.ipynb. Lookahead is
advisory. The ordinary planner still validates every executed motion/support.
"""
from collections import OrderedDict, deque
from dataclasses import dataclass
import copy
import time

import numpy as np

from .audit import ADVISORY_GEOMETRY_ERRORS, PlanningError, advisory_geometry
from .instruction_shortcuts import PathCursor, ProofAudit
from .math3d import transform_points, unit


class BatchCursor:
    can_skip=False
    def __init__(self,items):self.items=iter(items)
    def __iter__(self):return self
    def __next__(self):return next(self.items)


class LayerStream:
    def __init__(self,paths,attachment=None):
        self.cursor=PathCursor(paths);self.layers=deque();self.pending=None
        self.exhausted=False;self.buffered=False;self.front=0.
        self.fronts={}
        self.center=(None if attachment is None or not len(attachment) else
                     (np.min(attachment,axis=0)+np.max(attachment,axis=0))*.5)

    def fill(self,count):
        self.buffered=True
        while len(self.layers)<count and not self.exhausted:
            items=[]
            try:
                first=self.pending if self.pending is not None else next(self.cursor)
                self.pending=None;items.append(first);layer=first[1][0].layer
                while True:
                    item=next(self.cursor)
                    if item[1][0].layer!=layer:self.pending=item;break
                    items.append(item)
            except StopIteration:self.exhausted=True
            if items:
                # Source-space side-section centre travel, independent of a
                # field's artificial build-coordinate scale or sample density.
                # Arc accumulation stays monotone when a branch bends back.
                points=np.concatenate([mapped.points for _,(_,mapped) in items if len(mapped.points)])
                center=(points.min(axis=0)+points.max(axis=0))*.5
                if self.center is not None:self.front+=float(np.linalg.norm(center-self.center))
                self.center=center;self.fronts[items[0][1][0].layer]=self.front
                self.layers.append(items)

    def physical_front(self):
        return self.fronts[self.layers[0][0][1][0].layer]


@dataclass
class Task:
    chunk:object
    cursor:object
    whole:bool
    final:bool


def fork_world(world):
    """Copy mutable occupancy/index containers; immutable KD blocks are shared."""
    result=copy.copy(world)
    result.centers=list(world.centers);result.radii=list(world.radii)
    result._index_blocks=dict(world._index_blocks)
    result._block_extrema=dict(world._block_extrema)
    result.material_bounds=None if world.material_bounds is None else world.material_bounds.copy()
    result.record_deposits=False;result.audit=ProofAudit(world.audit)
    return result


def forecast_only_world(world):
    """Empty-material fork for testing ONLY newly forecast occupancy.

    The live world already certifies an option against every real deposit,
    including the registered real-bead geometry when its count matches. If
    hypothetical forecast spheres are appended to a fork of that world, the
    registered count no longer matches and check_pose falls back to coarse
    enclosing spheres for the old material as well; a real bead that was
    proved separated from the arm can then be reported as a collision even
    though the forecast layer is far away. Check the forecast layer against
    an empty fork and keep the live world's exact certificate for the old
    material. The forecast spheres themselves remain unregistered and are
    checked conservatively with their full inflated radius.
    """
    result=fork_world(world)
    result.centers=[];result.radii=[]
    result._sweep_occupancy=(result.centers,result.radii)
    result._sweep_clear=OrderedDict();result._sweep_blocked=OrderedDict()
    result._index_blocks={};result._block_extrema={}
    result._indexed=0;result.tree=None
    result._points=np.empty((0,3));result._radii=np.empty(0)
    result.material_bounds=None;result.maximum_bead_radius=0.
    result.material_geometry=None;result.material_geometry_sphere_count=-1
    return result


def forecast_bead_dimensions(path,mapped,settings,filament_area):
    """Conservative dimension proposal from the known mapped flow/spacing."""
    from .quality import normal_quality_limit
    h=getattr(path,'thickness',None) or settings.layer_height
    scales=getattr(mapped,'thickness_scales',None)
    heights=np.full(len(mapped.points),h) if scales is None else h*np.asarray(scales)
    widths=getattr(path,'widths',None)
    rate=h*(settings.line_width if widths is None else float(np.max(widths)))
    extrusion=getattr(path,'extrusion',None)
    if extrusion is not None:
        lengths=np.linalg.norm(np.diff(path.points,axis=0),axis=1)
        rates=np.divide(extrusion[1:]*filament_area,lengths,out=np.zeros_like(lengths),where=lengths>0)
        rate=max(rate,float(np.max(rates,initial=0.)))
    source=getattr(mapped,'source_points',mapped.points)
    jacobians=getattr(mapped,'volume_scales',np.ones(len(mapped.points)))
    length=np.linalg.norm(np.diff(mapped.points,axis=0),axis=1)
    volume_bound=rate*np.linalg.norm(np.diff(source,axis=0),axis=1)*np.maximum(jacobians[:-1],jacobians[1:])
    width=np.divide(volume_bound,length*np.minimum(heights[:-1],heights[1:]),
                    out=np.zeros_like(length),where=length>1e-8)
    limit=normal_quality_limit(settings)
    factor=(min(3.,1/max(np.cos(np.deg2rad(limit)),1e-6)) if limit>settings.orientation_tolerance else 1.)
    return float(np.max(heights)*factor),max(settings.line_width,float(np.max(width,initial=0.)))


def atomic_chunk_schedule(instruction_preplan, worker_motion_available, historical_geometry):
    """Keep whole-chunk ordering when cache hits replace motion workers."""
    return bool(worker_motion_available or (instruction_preplan and historical_geometry))


class SiblingScheduler:
    def __init__(self,planner,chunks,paths,history=()):
        self.p=planner;self.chunks=list(chunks);self.paths=paths
        self.streams={};self.done=set();self.history=[];self.replay=deque(history)
        # Fully-preplanned attached chunks are inserted atomically after ALL
        # declared predecessor chunks. Interleaving incomplete layers would
        # invalidate their independently checked machine programmes.
        self.atomic_chunks = bool(getattr(planner, '_parallel_instruction_mode', False)
                                  or getattr(planner, '_atomic_chunk_schedule', False))
        self.enabled=(not self.atomic_chunks and planner.settings.interleave_siblings
                      and planner.settings.schedule_version>=2)
        self.candidates={};self.probe_coverage={}
        self.geometry_failures = {}
        self._partial_attachment_ready=set()
        self._last_group=None
        self._partial_parents=bool(self.enabled and planner.settings.parallel_slicing
                                   and not self.atomic_chunks)

    def _attachment_ready(self, chunk):
        """Permit an early branch only after deposited material supports its interface.

        This is a scheduling proposal, not a support certificate: the complete
        mapped deposition and its actual tool pose must still pass the normal
        full material/collision checks. Never substitute a future parent solid.
        """
        if chunk.id in self._partial_attachment_ready:
            return True
        points=np.asarray(chunk.support_points,dtype=float)
        if points.ndim!=2 or points.shape[1]!=3 or len(points)<3:
            return False
        part=transform_points(chunk.to_part,points)
        bounds=self.p.world.material_bounds
        if bounds is None or np.any(part.min(axis=0)>bounds[1]+self.p.settings.layer_height):
            return False
        # Representative extrema and distributed interface sites screen for
        # obviously missing support cheaply. The planner later checks *all*
        # deposited path segments, and this positive result is not a proof.
        indices={int(part[:,axis].argmin()) for axis in range(3)}
        indices.update(int(part[:,axis].argmax()) for axis in range(3))
        indices.update(np.linspace(0,len(part)-1,min(32,len(part)),dtype=int).tolist())
        sample=part[sorted(indices)]
        normal=chunk.to_part[:3,2]
        if not np.isfinite(sample).all() or np.linalg.norm(normal)<1e-12:
            return False
        normals=np.broadcast_to(normal/np.linalg.norm(normal),sample.shape)
        supported=self.p.support.contacts(sample,normals,self.p.settings.layer_height,anchors=True)
        if bool(np.all(supported)):
            self._partial_attachment_ready.add(chunk.id)
            self.p.audit.emit('attachment_ready','Previously deposited material supports early branch scheduling',
                              data={'chunk':chunk.id,'parent':chunk.parent,'tested_sites':len(sample),
                                    'final_deposition_requires_full_support_check':True})
            return True
        return False

    def stream(self,chunk):
        if chunk.id not in self.streams:self.streams[chunk.id]=LayerStream(self.paths(chunk),chunk.support_points)
        return self.streams[chunk.id]

    def _fill_option(self, chunk, count):
        try:
            with advisory_geometry():
                self.stream(chunk).fill(count)
        except PlanningError as error:
            if error.code not in ADVISORY_GEOMETRY_ERRORS:
                raise
            error.details.setdefault('chunk', chunk.id)
            self.geometry_failures[chunk.id] = error
            self.p.audit.emit('schedule_geometry_deferred', 'Sibling lookahead could not prepare this chunk',
                              level='WARNING', data={'chunk':chunk.id, 'code':error.code,
                                                     'message':str(error), 'future_access':'unknown'})
            return False
        return True

    @staticmethod
    def witnesses(chunk,batches,count):
        """Side-section extrema plus bend witnesses, not a world-Z layer guess."""
        result=[]
        for batch in batches:
            pairs=[pair for _,pair in batch if len(pair[1].points)>1]
            if not pairs:continue
            path,mapped=max(pairs,key=lambda pair:len(pair[1].points))
            points=transform_points(chunk.to_part,mapped.points)
            normals=mapped.normals@chunk.to_part[:3,:3].T
            # The mapped section's primary-axis extremes capture a bending
            # front; uniform samples include intermediate curve positions.
            axial=points@chunk.to_part[:3,2]
            indices=list(dict.fromkeys([int(axial.argmin()),int(axial.argmax()),
                                       *np.linspace(0,len(points)-2,count,dtype=int).tolist()]))
            for i in indices[:count+2]:
                j=min(i+1,len(points)-1)
                tangent=points[j]-points[max(0,j-1)]
                if np.linalg.norm(tangent)<1e-8:continue
                result.append((points[i],normals[i],unit(tangent)))
        return result

    def options(self,chunk,batch_number,witness_number,witness):
        key=(chunk.id,batch_number,witness_number)
        if key not in self.candidates:
            point,normal,tangent=witness
            options=self.p.kinematics.solve(point,normal,tangent,self.p.kinematics.home,
                             self.p.settings,ProofAudit(self.p.audit),rotary=False,broad=True)
            # Different Euler windings of the same rigid endpoint are not
            # independent geometric access corridors. This affects advisory
            # scoring only; production routing retains every legal winding.
            distinct=[];seen=set()
            for option in options:
                endpoint=getattr(option,'endpoint_key',None)
                if endpoint is not None:
                    if endpoint in seen:continue
                    seen.add(endpoint)
                distinct.append(option)
            # Cache only point-independent-of-history IK, never collision or
            # support acceptance. Retest against each actual proposed future.
            self.candidates[key]=distinct
        return self.candidates[key]

    @staticmethod
    def side_front(chunk,batches):
        """Measure field/section tilt and centre drift along the base axis.

        The positional terms inspect mathematical sections themselves, so a
        bending front is still visible when nominal field normals are axial.
        All terms only extend advisory lookahead, never reject a posture.
        """
        axis=chunk.to_part[:3,2]
        normals=np.concatenate([mapped.normals@chunk.to_part[:3,:3].T
                                for batch in batches for _,(_,mapped) in batch])
        normals=normals/np.linalg.norm(normals,axis=1)[:,None]
        axial=np.abs(normals@axis)
        transverse=np.sqrt(np.maximum(0.,1-axial*axial))
        warning=float(np.max(transverse,initial=0.));centers=[]
        for batch in batches:
            arrays=[mapped.points for _,(_,mapped) in batch
                    if getattr(mapped,'points',None) is not None and len(mapped.points)]
            if not arrays:continue
            points=transform_points(chunk.to_part,np.concatenate(arrays))
            axial=points@axis
            planar=points-np.outer(axial,axis)
            # A nonplanar or tilted section has axial spread relative to its
            # transverse extent; a true perpendicular plane has zero spread.
            rise=float(np.ptp(axial));span=float(np.linalg.norm(np.ptp(planar,axis=0)))
            if rise>1e-8:warning=max(warning,rise/max(np.hypot(rise,span),1e-12))
            centers.append((points.min(axis=0)+points.max(axis=0))/2)
        for a,b in zip(centers,centers[1:]):
            delta=b-a;length=np.linalg.norm(delta)
            if length>1e-8:
                lateral=np.linalg.norm(delta-axis*np.dot(delta,axis))
                warning=max(warning,float(lateral/length))
        return warning

    def corridor_clear(self,world,candidate,point):
        p=self.p
        if not world.check_pose(candidate.pose,point).clear:return False
        if p.kinematics.analytic_cartesian:
            # Joint indices 0:3 only represent tool XYZ translations for a
            # certified analytic Cartesian machine; do not use this shortcut
            # for arbitrary wrist layouts or expression-defined axes.
            away=candidate.pose.q.copy();away[:3]+=candidate.pose.up*p.settings.travel_lift
            if np.any(away<p.kinematics.minimum) or np.any(away>p.kinematics.maximum):return False
            if not world.sweep(away,candidate.pose.q,point,travel=True).clear:return False
        return True

    def access_probes(self,chosen,siblings):
        """Round-robin side witnesses: cover siblings before deeper sections."""
        groups=[]
        for other in siblings:
            if other.id==chosen.id:continue
            s=self.stream(other)
            witnesses=self.witnesses(other,list(s.layers)[:getattr(self,'horizon',self.p.settings.schedule_lookahead_layers)],
                                      self.p.settings.schedule_pose_samples)
            groups.append((other,s.layers[0][0][1][0].layer,witnesses))
        for number in range(max((len(w) for _,_,w in groups),default=0)):
            for other,layer,witnesses in groups:
                if number<len(witnesses):yield other,layer,number,witnesses[number]

    def score(self,chosen,siblings,deadline):
        p=self.p;settings=p.settings;stream=self.stream(chosen)
        if len(siblings) == 1:
            # With no other available front there is nothing to compare
            # against a speculative material copy.
            self.probe_coverage[chosen.id] = {}
            return (0, 0, 0, 0, 0., 0., stream.layers[0][0][1][0].layer, chosen.id)
        future=fork_world(p.world)
        forecast=forecast_only_world(p.world)
        inflation=settings.chord_tolerance+settings.position_tolerance
        for _,(path,mapped) in stream.layers[0]:
            points=transform_points(chosen.to_part,mapped.points)
            height,width=forecast_bead_dimensions(path,mapped,settings,np.pi*(p.kinematics.machine.filament_diameter/2)**2)
            future.deposit_many(points[:-1],points[1:],height=height+2*inflation,width=width+2*inflation)
            forecast.deposit_many(points[:-1],points[1:],height=height+2*inflation,width=width+2*inflation)
        blocked=0;newly_blocked=0;lost_options=0;uncertain=0;margins=[]
        work=list(self.access_probes(chosen,siblings))
        coverage={c.id:{'checked_witnesses':0,'unresolved_witnesses':0} for c in siblings if c.id!=chosen.id}
        for position,(other,layer,number,witness) in enumerate(work):
            if time.monotonic()>deadline:
                uncertain+=len(work)-position
                for c,_,_,_ in work[position:]:coverage[c.id]['unresolved_witnesses']+=1
                break
            p.audit.checkpoint();point,normal,tangent=witness
            options=self.options(other,layer,number,witness)
            clear=[];baseline=0;tested=0;incomplete=False
            for candidate in options:
                if time.monotonic()>deadline:
                    uncertain+=1;incomplete=True;coverage[other.id]['unresolved_witnesses']+=1;break
                tested+=1
                if not self.corridor_clear(p.world,candidate,point):continue
                baseline+=1
                # Old material is certified by the live world (with the real
                # bead geometry when available); the speculative layer adds
                # only the forecast occupancy in the empty forecast world.
                if not self.corridor_clear(forecast,candidate,point):continue
                clear.append(candidate)
                if len(clear)>=2:break
            coverage[other.id]['checked_witnesses']+=bool(tested)
            lost_options+=max(0,baseline-len(clear))
            if not clear:
                # A timed-out probe is unknown, not demonstrated blocked
                # even within this finite advisory candidate collection.
                if not incomplete:blocked+=1;newly_blocked+=baseline>0
                continue
            margins.append(max(future.material_clearance(c.pose,point,settings.schedule_clearance_mm) for c in clear))
        self.probe_coverage[chosen.id]=coverage
        first=stream.layers[0][0][1][0]
        lead=stream.physical_front()-min(self.stream(c).physical_front() for c in siblings)
        return (newly_blocked,lost_options,blocked,uncertain,-min(margins,default=0.),max(0.,lead),first.layer,chosen.id)

    def __iter__(self):
        while len(self.done)<len(self.chunks):
            # Actual parent/explicit support dependencies are never advisory.
            ids={c.id for c in self.chunks}
            decision=None
            if self.replay:
                decision=self.replay.popleft()
                chosen=next((c for c in self.chunks if c.id==decision['chunk'] and c.id not in self.done),None)
                # Until the path digest matches, prefix playback only walks
                # geometry. The recorded depositions are restored together
                # at that boundary, so live contact probes have no material.
                started = {entry['chunk'] for entry in self.history}
                if (chosen is None or any(name in ids and name not in self.done for name in chosen.after)
                        or (chosen.parent in ids and chosen.parent not in self.done
                            and not (self._partial_parents and chosen.parent in started))):
                    raise PlanningError('RESUME_SCHEDULE_MISMATCH','Saved layer choice is inconsistent with the dependency graph',choice=decision)
                whole=decision['whole']
            else:
                ready=[c for c in self.chunks if c.id not in self.done
                       and (c.parent is None or c.parent in self.done or c.parent not in ids
                            or (self._partial_parents and self._attachment_ready(c)))
                       and all(name in self.done or name not in ids for name in c.after)]
                if not ready:raise PlanningError('SCHEDULE_DEPENDENCY','No ready chunk; support dependency graph is cyclic')
                available = [c for c in ready if c.id not in self.geometry_failures]
                if not available:
                    raise self.geometry_failures[ready[0].id]
                ready = available
                # Round-robin attachment groups with incomparable axial fronts.
                parents=list(dict.fromkeys(c.parent for c in ready))
                first=ready[0]
                if self._partial_parents and len(parents)>1 and self._last_group in parents:
                    group=parents[(parents.index(self._last_group)+1)%len(parents)]
                    first=next(c for c in ready if c.parent==group)
                siblings=[c for c in ready if c.parent==first.parent] if self.enabled else [first]
                has_dependents=(self._partial_parents and any(c.id not in self.done and
                                (c.parent==first.id or first.id in c.after) for c in self.chunks))
                competing_group=self._partial_parents and len(parents)>1
                whole=(len(siblings)==1 and not self.stream(first).buffered
                       and not has_dependents and not competing_group)
                chosen=first
            if decision is None and not whole:
                siblings = [c for c in siblings if self._fill_option(c, self.p.settings.schedule_lookahead_layers+1)]
                if not siblings:
                    continue
                # A tilted mathematical side section warns that a straight
                # common-axis front is turning. Extend the advisory horizon;
                # do not impose a new printability/normal-angle constraint.
                tilt={c.id:self.side_front(c,list(self.stream(c).layers)[:2]) for c in siblings}
                self.horizon=(2 if any(value>1e-6 for value in tilt.values()) else 1)*self.p.settings.schedule_lookahead_layers
                if any(value>1e-6 for value in tilt.values()):
                    siblings = [c for c in siblings if self._fill_option(c, 2*self.p.settings.schedule_lookahead_layers+1)]
                    if not siblings:
                        continue
                # Shared physical front: field-coordinate stretching must
                # not give one sibling priority just because of its chart.
                minimum=min(self.stream(c).physical_front() for c in siblings)
                eligible=[c for c in siblings if self.stream(c).physical_front()<=minimum+self.p.settings.layer_height*.51]
                allowance=self.p.settings.schedule_choice_seconds/len(eligible)
                scores=[(self.score(c,siblings,time.monotonic()+allowance),c) for c in eligible]
                # A first-layer future-access probe cannot prove the entire
                # branch will remain reachable. It can, however, prove that a
                # specific candidate would remove currently reachable access.
                # Do not commit such a candidate when every eligible option
                # causes known loss, and every probe was completed. A timeout
                # is UNKNOWN, not a blockage and never a fabricated proof.
                if (scores and len(eligible) > 1
                        and all(len(score) >= 4 and score[0] > 0 and score[3] == 0
                                for score, _ in scores)):
                    raise PlanningError('SCHEDULE_ACCESS_RISK',
                        'Every available sibling-layer choice blocks a known future tool-access witness; no safe next layer was established',
                        choices=[{'chunk':c.id,'newly_blocked':score[0], 'lost_options':score[1]}
                                 for score,c in scores],
                        completed=[c.id for c in self.chunks if c.id in self.done])
                _,chosen=min(scores,key=lambda pair:pair[0])
                self.p.audit.emit('schedule_lookahead','Selected a sibling layer while preserving future tool access',
                    data={'choices':[{'chunk':c.id,'score':score[:-1]} for score,c in scores],
                          'chosen':chosen.id,'common_front_mm':minimum,
                          'front_metric':'source_section_centre_arc_mm',
                          'physical_fronts_mm':{c.id:self.stream(c).physical_front() for c in siblings},
                          'lookahead_layers':self.horizon,
                          'side_axis_transverse_normal':tilt,
                          'access_probe_coverage':{c.id:self.probe_coverage.get(c.id,{}) for _,c in scores},
                          'geometry_deferred':list(self.geometry_failures),
                          'bounded_advisory':True})
            s=self.stream(chosen)
            if whole:
                cursor=s.cursor;final=True;layer=None
            else:
                s.fill(self.p.settings.schedule_lookahead_layers+1)
                batch=s.layers.popleft();layer=batch[0][1][0].layer
                cursor=BatchCursor(batch);final=s.exhausted and not s.layers
                if decision and decision['layer']!=layer:
                    raise PlanningError('RESUME_SCHEDULE_MISMATCH','Saved layer index changed',choice=decision,actual=layer)
            start=(decision.get('start_instruction') if decision is not None else None)
            if start is None:start=len(getattr(getattr(self.p,'plan',None),'instructions',()))
            record={'chunk':chosen.id,'whole':whole,'layer':layer,'start_instruction':start}
            self.history.append(record)
            self.p.audit.emit('schedule_batch','Planning whole chunk' if whole else 'Planning shared-front sibling layer',data=record)
            self.p._schedule_interleaved=not whole
            self._last_group=chosen.parent
            yield Task(chosen,cursor,whole,final)
            # Witness poses are immutable but can be numerous on long curves.
            # Never retain a completed front's cache for the whole model.
            self.candidates={key:value for key,value in self.candidates.items()
                             if key[0]!=chosen.id or (layer is not None and key[1]>layer)}
            if final:self.done.add(chosen.id)
            if layer is not None:s.fronts.pop(layer,None)
        if self.replay:raise PlanningError('RESUME_SCHEDULE_MISMATCH','Saved schedule exceeds current geometry')
