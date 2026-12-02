"""Face-conforming finishing for axial walls of periodic radial charts.

The original mid-section footprint remains the recovery path. A planar flank
is recognized from the original part triangles, never from a rounded contour
or a model name. A proposed bead's *side*, rather than its top, follows the
flank. This is a local cross-section certificate, not a whole-solid proof.
"""
from dataclasses import dataclass, replace
import numpy as np
from shapely.geometry import Polygon
from trimesh.triangles import closest_point
from .math3d import unit, transform_points


@dataclass(frozen=True)
class Flank:
    normal: np.ndarray
    offset: float
    start: np.ndarray
    end: np.ndarray
    original_error: float


class Facets:
    def __init__(self, mesh):
        self.triangles=np.asarray(mesh.triangles,dtype=float)
        self.normals=np.asarray(mesh.face_normals,dtype=float)
        self.offset=np.einsum('ij,ij->i',self.normals,self.triangles[:,0])
        self.lo=self.triangles.min(axis=1);self.hi=self.triangles.max(axis=1)

    def find(self, p, t, n, h, w, tol, angle_limit, half_length, gap_radius):
        """Find an actual finite flank, not an infinite nearest plane.

        p is the old TCP midpoint, t the axial travel direction and n its
        radial normal. A wall one bead inward cannot match the exterior.
        """
        center=p-n*h/2
        f=self.normals;d=f@center-self.offset;tilt=f@n
        lateral=np.sqrt(np.maximum(0.,1-tilt**2))
        mask=(abs(f@t)<min(.01,tol/max(half_length,1e-6)))&(abs(tilt)>np.sin(np.deg2rad(5)))&(abs(tilt)<=np.sin(np.deg2rad(angle_limit)))
        mask &= (d<0)&(abs(d+w/2*lateral)<=tol)&np.all(center>=self.lo-w-h,axis=1)&np.all(center<=self.hi+w+h,axis=1)
        ids=np.flatnonzero(mask)
        if not len(ids):return None
        # Prefer the wall whose nominal lateral midpoint is closest, then
        # check both ends of the new exposed face against finite triangles.
        for i in ids[np.argsort(abs(d[ids]+w/2*lateral[ids]),kind='stable')]:
            face=f[i];offset=self.offset[i]
            # Snap the outward normal to the transverse plane. This keeps
            # the intended axial stroke straight and preserves the spindle
            # orbit. The finite-face test accounts for the tiny residual.
            side=unit(face-t*(face@t));up=unit(n-side*(n@side)-t*(n@t))
            projection=float(n@up)
            if projection<=0:continue
            H=h/projection;W=w*projection
            # Translate only across the flank plane, then put the TCP on
            # the top of the new volume-conserving rectangular cross-section.
            middle=center-side*((face@center-offset+W/2*(face@side))/(face@side))
            top=middle+up*H/2
            # Keep the original axial coordinate and verify the actual face
            # across both height and stroke extents, including real corners.
            corners=np.array([middle+side*W/2+s*up*H/2+z*t*half_length for s in (-1,1) for z in (-1,0,1)])
            # A tilted wall is permitted only if the original finite face
            # actually contains those outer vertices (within chord budget).
            same=(self.normals@face>1-1e-9)&(abs(self.offset-offset)<=tol*.1)
            cand=self.triangles[same]
            if not len(cand):continue
            if any(np.min(np.linalg.norm(closest_point(cand,np.broadcast_to(x,(len(cand),3)))-x,axis=1))>tol for x in corners):continue
            # Local coverage check: do not remove or add a bead-sized region
            # to the nominal footprint merely to make its surface straight.
            a=unit(np.cross(n,t));B=np.column_stack((a,n))
            old=Polygon(np.array([center+s*a*w/2+z*n*h/2 for s,z in ((-1,-1),(1,-1),(1,1),(-1,1))])@B)
            new=Polygon(np.array([middle+s*side*W/2+z*up*H/2 for s,z in ((-1,-1),(1,-1),(1,1),(-1,1))])@B)
            # Any removed pocket whose inradius exceeds half the permitted
            # minimum bead width must be handled by a different layout.
            if not old.difference(new).buffer(-gap_radius).is_empty:continue
            # A shift larger than a bead width is not local finishing.
            if np.linalg.norm(top-p)>w/2+tol:continue
            err=max(abs((center+s*n*h/2+unit(side-n*(side@n))*w/2)@face-offset) for s in (-1,1))
            if err<=tol:continue
            return top,up,H,face,offset,float(err)
        return None


def propose(path,mapped,mesh,to_part,settings,facets=None):
    """Return an optional whole-wall proposal and its finite-flank witnesses.

    Preserve exact source lengths/volume integrals and the existing ordering.
    Only straight axial runs have a constant flank frame. Ramps at their ends
    retain the original corner coordinates and do not round a sharp tooth tip.
    """
    if (not settings.smoothing or settings.intent!='auto' or settings.intent_regions
        or path.role!='wall' or path.annular_axis is None or path.arc is not None
        or path.widths is not None or path.extrusion is not None or path.thickness is None
        or mapped.thickness_scales is None or len(path.points)!=len(mapped.points)
        or not np.array_equal(path.points,mapped.source_points)):
        return None
    axis=unit(to_part[:3,:3]@np.asarray(path.annular_axis));p=transform_points(to_part,mapped.points)
    n=mapped.normals@to_part[:3,:3].T;h=path.thickness*mapped.thickness_scales
    s=mapped.source_points;v=mapped.volume_scales;L=np.linalg.norm(np.diff(p,axis=0),axis=1)
    axial=(abs(np.diff(p,axis=0)@axis)>=L*(1-1e-8))&(L>1e-8)
    if not axial.any():return None
    if facets is None:facets=Facets(mesh)
    rows=[];witnesses=[];j=0
    def row(k):return (p[k],n[k],h[k],s[k],v[k])
    rows.append(row(0))
    while j<len(L):
        if not axial[j]:rows.append(row(j+1));j+=1;continue
        k=j+1;t=unit(p[j+1]-p[j])
        while k<len(L) and axial[k] and (p[k+1]-p[k])@t>0 and np.linalg.norm(n[k]-n[j])<1e-6:k+=1
        length=float(L[j:k].sum());margin=max(settings.line_width,settings.smoothing_length*.25)
        # Avoid changing short strokes and variable height/flow transitions.
        if length<=2*margin+settings.line_width or np.max(np.linalg.norm(n[j:k+1]-n[j],axis=1))>1e-6 or np.ptp(h[j:k+1])>1e-6 or np.ptp(v[j:k+1])>1e-6:
            rows.extend(row(i) for i in range(j+1,k+1));j=k;continue
        src_len=np.linalg.norm(np.diff(s[j:k+1],axis=0),axis=1).sum()
        w=settings.line_width*path.thickness*v[j]*src_len/(length*h[j])
        midpoint=(p[j]+p[k])/2
        found=facets.find(midpoint,t,n[j],h[j],w,settings.chord_tolerance,min(50.,settings.max_overhang),length/2-margin,settings.line_width*settings.gap_min_width_ratio/2)
        if found is None:
            rows.extend(row(i) for i in range(j+1,k+1));j=k;continue
        top,up,H,face,offset,err=found;shift=top-midpoint
        # Preserve all source subdivisions (and exact source distance) plus
        # the two ramp boundaries. No separate reordering or new seam.
        dist=np.r_[0.,np.cumsum(L[j:k])];fractions=sorted(set([*dist[1:],margin,length-margin]))
        start_core=midpoint+t*(margin-length/2)+shift;end_core=midpoint+t*(length/2-margin)+shift
        witnesses.append(Flank(face.copy(),float(offset),start_core,end_core,err))
        for d in fractions:
            if d<=1e-9:continue
            if length-d<=1e-9:rows.append(row(k));continue
            i=min(int(np.searchsorted(dist,d,side='right')-1),k-j-1);u=(d-dist[i])/(dist[i+1]-dist[i]);a=j+i;b=a+1
            weight=min(1.,d/margin,(length-d)/margin)
            rows.append(((1-u)*p[a]+u*p[b]+weight*shift,unit((1-weight)*n[j]+weight*up),h[j]+weight*(H-h[j]),(1-u)*s[a]+u*s[b],(1-u)*v[a]+u*v[b]))
        j=k
    if not witnesses:return None
    pp,nn,hh,ss,vv=map(np.asarray,zip(*rows));inverse=np.linalg.inv(to_part)
    # New samples must preserve the source volume integral, not just volume
    # scale values. The interpolation above is piecewise linear in each
    # original constant-flux axial stroke.
    def volume(points,scales):return float(np.linalg.norm(np.diff(points,axis=0),axis=1)@((scales[:-1]+scales[1:])/2))
    if not np.isclose(volume(ss,vv),volume(s,v),rtol=1e-10,atol=1e-10):return None
    if np.any(np.linalg.norm(np.diff(ss,axis=0),axis=1)<settings.minimum_deposition_segment_mm*.1):return None
    return (replace(path,points=ss),replace(mapped,points=transform_points(inverse,pp),normals=nn@to_part[:3,:3],source_points=ss,volume_scales=vv,thickness_scales=hh/path.thickness),witnesses)


def flank_errors(beads, witnesses, tolerance):
    """Check the *executed* bead sides and continuous core coverage.

    The actual deposited capsule prisms supply orientations, heights, widths
    and positions; an upright-but-misaligned quality fallback is not a smooth
    success. No claims about the rounded end caps or corner ramps are made.
    """
    if not beads:return None
    c,a,h=map(np.asarray,zip(*beads));errors=[]
    for face in witnesses:
        t=unit(face.end-face.start);length=np.linalg.norm(face.end-face.start)
        axial=(c-face.start)@t
        # Test straight side faces, excluding adjoining corner transitions.
        # Actual capsule centers are half a bead height behind the TCP.
        top=c+a[:,:,2]*h[:,2,None]
        near=np.linalg.norm(top-face.start-((top-face.start)@t)[:,None]*t,axis=1)<=tolerance*2
        alignment=abs(a[:,:,0]@t)>1-1e-5
        span=h[:,0]*abs(a[:,:,0]@t)
        mask=near&alignment&(axial>=-1e-7)&(axial<=length+1e-7)
        ids=np.flatnonzero(mask)
        if not len(ids):return None
        # Maximum signed-plane departure over the entire exposed rectangle.
        sides=a[ids,:,1];sign=np.sign(sides@face.normal)
        outer=c[ids]+sides*(sign*h[ids,1])[:,None]
        error=abs(outer@face.normal-face.offset)+h[ids,0]*abs(a[ids,:,0]@face.normal)+h[ids,2]*abs(a[ids,:,2]@face.normal)
        maximum=float(error.max())
        if maximum>tolerance+1e-9 or maximum>=face.original_error-1e-9:return None
        intervals=sorted(zip(axial[ids]-span[ids],axial[ids]+span[ids]));end=0.
        for lo,hi in intervals:
            if lo>end+tolerance:return None
            end=max(end,hi)
        if end<length-tolerance:return None
        errors.append(maximum)
    return errors


def try_wall(planner, chunk, path, mapped, material_area, path_index):
    """Try physical finishing in a private whole-wall transaction.

    The original periodic wall remains the exact fallback. This is important:
    a new nominal face alignment does not establish clearance or chronological
    material contact. The ordinary planner checks those on every instruction.
    """
    if (not getattr(planner.settings,'smoothing',False) or getattr(path,'annular_axis',None) is None or path.role!='wall'
        or getattr(planner,'_in_edge_recovery',False) or getattr(planner,'_verify_prefix',None) is not None):return False
    from .audit import PlanningError, PATH_RETRY_FAILURES, advisory_path_motion
    from .deposition_recovery import EdgeTrial
    mesh=planner.document.mesh
    # Cache only immutable original facet geometry, not pose or material data.
    cache=getattr(planner,'_facet_smoothing_mesh',None)
    if cache is None or cache[0] is not mesh:
        cache=planner._facet_smoothing_mesh=(mesh,Facets(mesh))
    proposal=propose(path,mapped,mesh,chunk.to_part,planner.settings,cache[1])
    if proposal is None:return False
    candidate,values,witnesses=proposal
    planner.audit.emit('facet_smoothing_candidate','Testing face-conforming annular wall',data={'contour':path_index,'flanks':len(witnesses),'nominal_max_error_mm':max(f.original_error for f in witnesses)})
    trial=EdgeTrial(planner);t=trial.planner;t._context=dict(planner._context)
    t._resume_path_boundary=None  # private suffix; publish only full path boundary
    t._facet_finish_trial=True
    t._path_beads=[];trial.path_n=0
    # Shared bounded search; ordinary motion/volume/contact/sweep checks remain.
    try:
        with t.audit.deadline(min(30.,planner.settings.arrival_time_limit+planner.settings.segment_time_limit),operation='facet_smoothing_wall'):
            with advisory_path_motion():
                result=t._plan_path_impl(chunk,candidate,values,material_area,path_index)
            errors=flank_errors(t.support.beads[trial.b:],witnesses,planner.settings.chord_tolerance)
            if not result or errors is None:
                raise PlanningError('FACET_SMOOTHING_UNPROVED','Actual flank geometry did not meet the smoothing certificate')
    except PlanningError as exc:
        if exc.code not in PATH_RETRY_FAILURES and exc.code not in ('FACET_SMOOTHING_UNPROVED','RECOVERY_TRIAL_LIMIT','SEGMENT_WORK_LIMIT','NO_DEPOSITION_ROUTE','UNSUPPORTED_DEPOSITION','UNSUPPORTED_MOTION','RECOVERY_SEAM_UNPROVED'):
            raise
        t.audit.reject(exc)
        planner.audit.checkpoint()
        planner.audit.emit('facet_smoothing_declined','Retaining original annular wall after unsuccessful optional finishing',data={'contour':path_index,'code':exc.code})
        return False
    planner._path_beads=[]
    trial.commit()
    for name in ('_active_chunk','_context','_path_index','_supported_path','_field_active','_curve','_annular_spindle_axis','_annular_arrival_path','_prefer_bed_yaw'):
        if hasattr(t,name):setattr(planner,name,getattr(t,name))
    planner.audit.emit('facet_smoothing_accepted','Executed wall sides follow the original planar flanks',data={'contour':path_index,'flanks':len(witnesses),'maximum_face_error_mm':max(errors),'previous_nominal_max_error_mm':max(f.original_error for f in witnesses)})
    return True
