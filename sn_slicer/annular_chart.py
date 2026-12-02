"""Periodic radial slicing of a supported annular protrusion.

Original geometry algorithm. A fitted elliptic attachment defines the candidate
axis; exact mesh/plane intersections on a polygonal cylinder supply sections.
The plane-panel sagitta is bounded independently of the requested layer height.
The artificial chart seam is NOT a perimeter. All geometry proposals remain
subject to chronological motion, collision and bead-contact validation.
"""
from dataclasses import dataclass
import math
import numpy as np
from shapely import make_valid, set_precision
from shapely.geometry import GeometryCollection, LineString, Polygon, box
from shapely.ops import unary_union, linemerge
from shapely.affinity import translate, scale
from .audit import PlanningError, Cancelled
from .math3d import frame, unit, transform_points
from .geometry import polygons, area_region


class AnnularDeclined(Exception):
    pass


@dataclass
class AnnularFrame:
    origin: np.ndarray
    linear: np.ndarray  # physical coordinates -> normalized cylindrical coordinates
    radius: float
    residual: float

    @property
    def inverse(self):
        return np.linalg.inv(self.linear)

    def forward(self, points):
        return (np.asarray(points)-self.origin)@self.linear.T

    def backward(self, points):
        return np.asarray(points)@self.inverse.T+self.origin


def fit_attachment(points, tolerance, directions=()):
    """Reject an open arc, flat attachment, or poorly fitted cylinder.

    Candidate axes include principal directions and the caller's frame axes.
    The fit selects an area-preserving elliptical normalization; no model name,
    particular machine axis or known gear dimensions participate.
    """
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<12 or not np.isfinite(p).all():return None
    center=p.mean(0);scale0=max(np.linalg.norm(p-center,axis=1).max(),1e-9)
    _,principal=np.linalg.eigh(np.cov((p-center).T))
    proposals=[*directions,*principal.T,*np.eye(3)]
    best=None
    for axis in proposals:
        basis=frame(center,unit(axis))[:3,:3]
        local=(p-center)@basis;xy=local[:,:2]/scale0;x,y=xy.T
        mat=np.c_[x*x,2*x*y,y*y,x,y]
        if np.linalg.matrix_rank(mat)<5:continue
        coeff=np.linalg.lstsq(mat,np.ones(len(x)),rcond=None)[0]
        Q=np.array([[coeff[0],coeff[1]],[coeff[1],coeff[2]]])
        eig,V=np.linalg.eigh(Q)
        if eig[0]<=0 or eig[1]/eig[0]>16:continue
        c=-.5*np.linalg.solve(Q,coeff[3:]);Q/=1+c@Q@c
        eig,V=np.linalg.eigh(Q);R=np.linalg.det(Q)**(-.25)*scale0
        A=(V*np.sqrt(eig))@V.T*(R/scale0)
        normalized=(local[:,:2]-c*scale0)@A.T
        radii=np.linalg.norm(normalized,axis=1);res=float(np.max(abs(radii-R)))
        if not np.isfinite(R) or R<=4*tolerance or res>tolerance:continue
        theta=np.sort(np.arctan2(normalized[:,1],normalized[:,0]));gap=np.diff(np.r_[theta,theta[0]+2*np.pi]).max()
        if gap>np.pi/4:continue
        # A nearly planar cap is not radial attachment evidence.
        if np.ptp(local[:,2])<=max(2*tolerance,R*.02):continue
        L=np.eye(3);L[:2,:2]=A;L=L@basis.T
        origin=center+basis@np.r_[c*scale0,0.]
        item=AnnularFrame(origin,L,float(R),res)
        if best is None or res<best.residual:best=item
    return best


def radial_minimum(triangles):
    """Minimum Euclidean XY distance over projected triangles, not vertices."""
    t=np.asarray(triangles)[:,:,:2];a=t;b=np.roll(t,-1,axis=1);d=b-a
    den=np.sum(d*d,axis=2);u=np.clip(np.divide(-np.sum(a*d,axis=2),den,out=np.zeros_like(den),where=den>0),0,1)
    nearest=np.linalg.norm(a+u[:,:,None]*d,axis=2).min()
    cross=a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0]
    # For a nondegenerate triangle, same-sign edge tests contain the origin.
    area=np.abs(cross.sum(1));inside=((cross>=0).all(1)|(cross<=0).all(1))&(area>1e-15)
    return 0. if inside.any() else float(nearest)


class RadialSections:
    """Exact mesh/plane sections clipped to the faces of one regular prism."""
    def __init__(self, chart, mesh):
        self.chart=chart;self.mesh=mesh.copy();self.mesh.vertices=chart.frame.forward(mesh.vertices)
        self.panels=[]
        for n,t in zip(chart.normals,chart.tangents):
            dots=self.mesh.vertices[:,:2]@n;f=dots[self.mesh.faces]
            self.panels.append((dots,f.min(1),f.max(1)))

    def __call__(self,r):
        c=self.chart;pieces=[]
        if r<=0:return GeometryCollection()
        for i,((dots,lo,hi),n,t) in enumerate(zip(self.panels,c.normals,c.tangents)):
            c.checkpoint()
            ids=np.flatnonzero((lo<=r+1e-8)&(hi>=r-1e-8))
            if not len(ids):continue
            path=self.mesh.section(plane_origin=np.r_[r*n,0.],plane_normal=np.r_[n,0.],local_faces=ids,cached_dots=dots-r)
            if path is None:continue
            region=Polygon()
            for ring in path.discrete:
                if len(ring)<4 or np.linalg.norm(ring[0]-ring[-1])>1e-5:raise AnnularDeclined('open radial mesh section')
                x=(ring[:,:2]@t)*c.frame.radius/r*c.stretch[i]+c.centers[i]
                region=area_region(region.symmetric_difference(area_region(make_valid(Polygon(np.c_[x,ring[:,2]])))))
            clipped=area_region(region.intersection(box(c.boundaries[i],c.zlo,c.boundaries[i+1],c.zhi)))
            if not clipped.is_empty:pieces.append(set_precision(clipped,c.grid))
        return set_precision(unary_union(pieces),c.grid)


class RadialChart:
    def __init__(self, fit, low, high, zlo,zhi, settings, checkpoint=lambda:None):
        self.frame=fit;self.low=float(low);self.high=float(high);self.zlo=zlo;self.zhi=zhi;self.checkpoint=checkpoint
        self.grid=1e-8
        # Physical polygon circumscription error <= one quarter chord budget.
        stretch_max=np.linalg.svd(fit.inverse,compute_uv=False)[0]
        radius=max(high,fit.radius)*stretch_max
        error=settings.chord_tolerance*.25
        N=max(48,int(np.ceil(np.pi/np.arccos(radius/(radius+error)))))
        # Enough panels for a smooth outward direction inside orientation cone.
        N=max(N,int(np.ceil(360/max(.25,settings.orientation_tolerance*.5))))
        if N>720:raise AnnularDeclined('radial surface exceeds panel budget')
        a=np.arange(N)*2*np.pi/N;self.normals=np.c_[np.cos(a),np.sin(a)];self.tangents=np.c_[-np.sin(a),np.cos(a)]
        self.stretch=np.linalg.norm(np.c_[self.tangents,np.zeros(N)]@fit.inverse.T,axis=1)
        self.boundaries=np.round(np.r_[0.,np.cumsum(2*fit.radius*np.tan(np.pi/N)*self.stretch)]/self.grid)*self.grid
        self.centers=(self.boundaries[:-1]+self.boundaries[1:])/2;self.period=float(self.boundaries[-1]);self.N=N
        self.step=settings.layer_height/stretch_max
        if self.high-self.low<=0 or math.ceil((self.high-self.low)/self.step)>256:raise AnnularDeclined('radial layer budget')
        self.levels=np.linspace(self.low,self.high,1+int(np.ceil((self.high-self.low)/self.step)))
        self.sagitta=radius*(1/np.cos(np.pi/N)-1)

    def periodic(self,g):
        return unary_union([translate(g,xoff=-self.period),g,translate(g,xoff=self.period)])

    def map_xy(self,xy,r):
        xy=np.asarray(xy,float);x=np.mod(xy[:,0],self.period)
        i=np.clip(np.searchsorted(self.boundaries,x,side='right')-1,0,self.N-1)
        offset=2*r*np.tan(np.pi/self.N)*(x-self.centers[i])/(self.boundaries[i+1]-self.boundaries[i])
        pp=np.c_[r*self.normals[i]+offset[:,None]*self.tangents[i],xy[:,1]]
        physical=self.frame.backward(pp)
        gradients=np.c_[self.normals[i],np.zeros(len(i))]@self.frame.linear
        normal=unit(np.c_[unit(pp[:,:2]),np.zeros(len(i))]@self.frame.linear)
        # Height along the chosen smooth direction to the prior polygonal shell.
        hs=1/np.einsum('ij,ij->i',gradients,normal)
        vs=1/np.linalg.norm(gradients,axis=1)
        return physical,normal,hs,vs

    def section_mask(self, start, end):
        # [start,end) in an unwrapped periodic chart; wrap at most once.
        P=self.period
        return unary_union([box(max(0,start+k*P),self.zlo,min(P,end+k*P),self.zhi)
            for k in (-1,0,1) if max(0,start+k*P)<min(P,end+k*P)])

    def wedge_polygon(self,start,end,inner,outer):
        # start and end coincide with panel boundaries. Prism vertices are
        # intersections of adjacent panel planes, exactly the slicing shell.
        ids=np.arange(start,end+1);theta=(ids-.5)*2*np.pi/self.N
        d=np.c_[np.cos(theta),np.sin(theta)]/np.cos(np.pi/self.N)
        return Polygon(np.vstack((outer*d,inner*d[::-1])))


def layer_sections(chart, source, parent, settings, *, mask=None, cutoff=None):
    """Parent + previous radial layer preflight, with periodic neighborhoods.

    This is a geometry screen, not a claim about actual deposited beads.
    """
    previous=GeometryCollection();records=[];volume=0.;miss=[]
    for j,(lo,hi) in enumerate(zip(chart.levels[:-1],chart.levels[1:])):
        chart.checkpoint();mid=(lo+hi)/2;g=source(mid)
        if mask is not None and lo>=cutoff-1e-9:g=g.difference(mask)
        # Compare in the physical reference chart; conservative allowance
        # scales the angular metric and the affine normal height.
        tol=min(.03,settings.layer_height*.05)
        base=unary_union([parent(lo+max(1e-7,tol*.1)),parent(lo-max(1e-7,tol*.1)),previous])
        min_height=(hi-lo)/np.linalg.svd(chart.frame.linear,compute_uv=False)[0]
        reach=(min_height*np.tan(np.deg2rad(settings.max_overhang))+tol)*min(1.,chart.frame.radius/mid)
        unsupported=g.difference(chart.periodic(base).buffer(reach))
        if unsupported.area>max(1e-8,settings.line_width**2*1e-5):miss.append((j,unsupported))
        # Per-panel area scale integrates the exact affine Jacobian.
        for i,(a,b) in enumerate(zip(chart.boundaries[:-1],chart.boundaries[1:])):
            area=g.intersection(box(a,chart.zlo,b,chart.zhi)).area
            volume+=area*mid/chart.frame.radius*(hi-lo)/chart.stretch[i]
        records.append((j,lo,hi,g));previous=g
    return records,miss,volume


def localized_wedge(chart,missing,margin):
    """Smallest panel-aligned sector covering all unsupported pieces."""
    if not missing:return None
    occupied=np.zeros(chart.N,bool)
    for _,g in missing:
        for i,(a,b) in enumerate(zip(chart.boundaries[:-1],chart.boundaries[1:])):
            occupied[i]|=g.intersection(box(a,chart.zlo,b,chart.zhi)).area>1e-10
    if not occupied.any() or occupied.all():return None
    # Largest unoccupied cyclic run is the complementary arc.
    ids=np.flatnonzero(occupied);gaps=np.diff(np.r_[ids,ids[0]+chart.N])-1;k=int(np.argmax(gaps))
    start=int(ids[(k+1)%len(ids)]);end=int(ids[k])+1
    if end<=start:end+=chart.N
    padding=max(1,int(np.ceil(margin/np.min(np.diff(chart.boundaries)))))
    start-=padding;end+=padding
    if end-start>chart.N//4:return None
    def bound(i):return chart.boundaries[i%chart.N]+(i//chart.N)*chart.period
    return start,end,float(chart.levels[missing[0][0]]),chart.section_mask(bound(start),bound(end))


def _lines(g):
    if g.is_empty:return []
    if g.geom_type in ('LineString','LinearRing'):return [np.asarray(g.coords,float)]
    return [p for child in getattr(g,'geoms',[]) for p in _lines(child)]


def stitch_periodic(lines,period):
    """Join matching endpoints across the artificial seam, in either direction."""
    pending=[np.asarray(p,float).copy() for p in lines if len(p)>1 and np.linalg.norm(np.diff(p,axis=0),axis=1).sum()>1e-8]
    out=[]
    def seam(x):return abs(x-round(x/period)*period)<1e-7
    while pending:
        p=pending.pop(0)
        for _ in range(len(pending)+1):
            if abs(p[-1,0]-p[0,0])>=period-1e-7 and abs(p[-1,1]-p[0,1])<1e-7:break
            found=False
            for reverse_p in (False,True):
                b=p[::-1] if reverse_p else p
                x,y=b[-1]
                if not seam(x):continue
                for j,q in enumerate(pending):
                    for reverse_q in (False,True):
                        a=q[::-1] if reverse_q else q
                        if not seam(a[0,0]) or abs(a[0,1]-y)>1e-7:continue
                        shift=round((x-a[0,0])/period)*period
                        if abs(shift)<period*.5:continue
                        a=a+np.array([shift,0.]);p=np.vstack((b,a[1:]));pending.pop(j);found=True;break
                    if found:break
                if found:break
            if not found:break
        out.append(p if p[-1,0]>=p[0,0] else p[::-1])
    return out


def radial_paths(chart, records, settings, audit, *, layer_offset=0):
    """Produce actual circumferential wall and dense fill paths, seam-free.

    Dense fill only: never silently substitute this chart for hollow/sparse
    infill. Narrow gaps use the same width-clearance proposal as planar paths.
    """
    from .conventional import PathSegment
    from .field import MappedPath
    from .gap_fill import gap_paths
    from .periodic_path_layout import periodic_footprints, repair_periodic_gaps, angular_component_order
    width=settings.line_width;count=0
    for layer,lo,hi,g in records:
        if g.is_empty:continue
        audit.checkpoint();mid=(lo+hi)/2;factor=mid/chart.frame.radius;P=chart.period*factor
        ext=scale(chart.periodic(g),xfact=factor,yfact=1.,origin=(0.,0.));cell=box(0,chart.zlo,P,chart.zhi)
        # All offsets occur on the three-period union. Only actual boundary
        # curves are clipped; clipping a polygon first would print seam walls.
        paths=[]
        for w in range(settings.walls):
            region=ext.buffer(-width*(w+.5),join_style='mitre')
            boundary=region.boundary.intersection(cell)
            for p in sorted(stitch_periodic(_lines(boundary),P),key=lambda p:p[0,0]%P):paths.append((p,'wall',None))
        inner=ext.buffer(-width*(settings.walls-.05 if settings.fill_layout_version>=2 else settings.walls+.2),join_style='mitre')
        center=inner.intersection(cell)
        if not center.is_empty:
            ymin,ymax=center.bounds[1],center.bounds[3];rows=max(1,int(np.ceil((ymax-ymin)/width)))
            for y in np.linspace(ymin+(ymax-ymin)/(2*rows),ymax-(ymax-ymin)/(2*rows),rows):
                spans=stitch_periodic(_lines(center.intersection(LineString([(0,y),(P,y)]))),P)
                spans=[p if p[-1,0]>=p[0,0] else p[::-1] for p in spans]
                paths.extend((p,'solid',None) for p in sorted(spans,key=lambda p:p[0,0]%P))
        if settings.adaptive_gap_fill:
            # Replicate existing centerlines on both sides so an artificial
            # seam is not mistaken for a missing strip. The gap proposal
            # is evaluated in a narrow periodic margin around the center cell.
            existing=[]
            for p,role,_ in paths:
                for k in (-1,0,1):existing.append(PathSegment(np.c_[p+np.array([k*P,0.]),np.zeros(len(p))],layer,role,hi))
            target=ext.intersection(box(-width,chart.zlo,P+width,chart.zhi))
            for p,ws in gap_paths(target,existing,settings,audit):
                for a,b,w in zip(p[:-1],p[1:],ws):
                    for seg in _lines(LineString([a,b]).intersection(cell)):
                        if np.linalg.norm(seg[-1]-seg[0])>1e-8:paths.append((seg,'wall',float(w)))
        if not paths:raise AnnularDeclined('nonempty radial section produced no deposition paths')
        # Same minimum-printable-width principle used by gap filling. A
        # source region with space for a missing bead is never discarded.
        target=ext.intersection(cell)
        missing=target.difference(periodic_footprints(paths,P,width))
        if settings.adaptive_gap_fill and not missing.buffer(-width*settings.gap_min_width_ratio*.49).is_empty:
            missing=repair_periodic_gaps(target,paths,P,settings,audit)
        if not missing.buffer(-width*settings.gap_min_width_ratio*.49).is_empty:
            raise AnnularDeclined(f'radial path coverage leaves a printable gap (layer {layer}, residual {missing.area:.9g} mm²)')
        paths=angular_component_order(paths,target,P)
        for xy,role,variable in paths:
            # Split at actual panel boundaries, and bound the angular sample
            # step for length-relative interpolation (no zero-length moves).
            xy=np.asarray(LineString(xy).simplify(settings.chord_tolerance*.05).coords,float);samples=[xy[0]]
            for a,b in zip(xy[:-1],xy[1:]):
                delta=b-a;L=np.linalg.norm(delta)
                if L<=1e-8:continue
                n=max(1,int(np.ceil(L/settings.segment_length)))
                fractions=set(np.linspace(0,1,n+1)[1:]);
                if abs(delta[0])>1e-12:
                    k0=math.floor(min(a[0],b[0])/P);k1=math.floor(max(a[0],b[0])/P)
                    for k in range(k0,k1+1):
                        ts=(chart.boundaries*factor+k*P-a[0])/delta[0]
                        fractions.update(float(t) for t in ts if 1e-8<t<1-1e-8)
                for t in sorted(fractions):
                    q=a+t*delta
                    # Near-duplicate subdivisions have no independent feature.
                    # Preserve original corners; an omitted internal breakpoint
                    # is confined to the tiny panel-crossing neighborhood.
                    if t<1. and (np.linalg.norm(q-samples[-1])<settings.minimum_deposition_segment_mm or np.linalg.norm(q-b)<settings.minimum_deposition_segment_mm):continue
                    if np.linalg.norm(q-samples[-1])>1e-8:samples.append(q)
            if len(samples)<2:continue
            samples=np.asarray(samples);p,normals,hs,vs=chart.map_xy(samples/np.array([factor,1.]),hi)
            source=np.c_[samples,np.full(len(samples),hi)]
            widths=None if variable is None else np.full(len(samples)-1,variable)
            path=PathSegment(source,layer+layer_offset,role,hi,thickness=hi-lo,widths=widths,annular_axis=tuple(unit(chart.frame.linear[2])))
            mapped=MappedPath(p,normals,vs,source,hs)
            count+=1;yield path,mapped
    if not count:raise AnnularDeclined('empty radial path proposal')


def prepare_annular(chunk, settings, audit, prepare_remainder):
    """Try a complete radial layer schedule before directional chart cuts.

    A local unsupported sector is cut as an exact complementary solid and
    prepared only after the radial majority. No partially prepared chart is
    published. Existing native field preparation remains a recovery path.
    """
    from dataclasses import replace
    from functools import lru_cache
    from .geometry import mesh_from_polygon
    from .solid_boolean import boolean
    from .attachment_partition import _rooted_chart
    if (chunk.substrate is None or settings.hollow or settings.infill!=1. or settings.intent!='auto'
            or settings.intent_regions or chunk.internal_bottom or chunk.internal_top or chunk.skin_context is not None):return None
    fit=fit_attachment(chunk.support_points,min(settings.chord_tolerance,settings.layer_height*.075),chunk.to_part[:3,:3])
    if fit is None:return None
    vertices=fit.forward(chunk.mesh.vertices);rmin=radial_minimum(vertices[chunk.mesh.faces]);rmax=float(np.linalg.norm(vertices[:,:2],axis=1).max())
    if rmin<fit.radius-settings.chord_tolerance*2 or rmax<fit.radius+settings.layer_height:return None
    zlo,zhi=vertices[:,2].min()-settings.layer_height,vertices[:,2].max()+settings.layer_height
    low=min(rmin,fit.radius-fit.residual-settings.chord_tolerance*.1)-settings.chord_tolerance*.025
    chart=RadialChart(fit,low,rmax,zlo,zhi,settings,audit.checkpoint)
    # Polygonal metric can be slightly smaller than the Euclidean radius.
    chart=RadialChart(fit,low*np.cos(np.pi/chart.N),rmax,zlo,zhi,settings,audit.checkpoint)
    source=lru_cache(maxsize=256)(RadialSections(chart,chunk.mesh));parent=lru_cache(maxsize=256)(RadialSections(chart,chunk.substrate))
    records,missing,approx=layer_sections(chart,source,parent,settings)
    actual=abs(chunk.mesh.volume)
    # This is a centered-layer quadrature screen, not a Boolean proof.
    if abs(approx-actual)>max(actual*.03,settings.line_width**2*settings.layer_height):
        raise AnnularDeclined('radial section volume inconsistent with source')
    residual=None;wedge=None
    if missing:
        wedge=localized_wedge(chart,missing,settings.line_width)
        if wedge is None:raise AnnularDeclined('unsupported radial regions not localized')
        start,end,cutoff,mask=wedge
        records,missing,approx=layer_sections(chart,source,parent,settings,mask=mask,cutoff=cutoff)
        if missing:raise AnnularDeclined('majority radial layout still has unsupported areas')
        cutter=mesh_from_polygon(chart.wedge_polygon(start,end,cutoff,rmax+settings.layer_height),zlo,zhi)
        cutter.vertices=fit.backward(cutter.vertices)
        majority=boolean([chunk.mesh,cutter],'difference');rest=boolean([chunk.mesh,cutter],'intersection')
        if not majority.is_volume or not rest.is_volume or abs(majority.volume+rest.volume-actual)>max(1e-5,actual*1e-6):
            raise AnnularDeclined('complementary sector cut failed volume conservation')
        if abs(approx-majority.volume)>max(majority.volume*.03,settings.line_width**2*settings.layer_height):
            raise AnnularDeclined('radial section volume inconsistent with exact majority')
        base=boolean([chunk.substrate,majority],'union')
        rooted=_rooted_chart(chunk,rest,base,0,min(1e-6,settings.chord_tolerance*1e-3),audit)
        if rooted is None:raise AnnularDeclined('localized sector lacks an exact rooted attachment')
        residual,to_chunk=rooted
    paths=list(radial_paths(chart,records,settings,audit,layer_offset=chunk.layer_offset))
    audit.emit('annular_radial_paths_ready','Radial geometry and ordered paths passed preparation',
               data={'chunk':chunk.id,'radial_layers':len(records),'radial_paths':len(paths),
                     'complementary_sector_pending':residual is not None})
    if residual is not None:
        audit.emit('annular_remainder_begin','Preparing only the exact complementary sector',
                   data={'chunk':chunk.id,'piece':residual.id,'volume_mm3':float(residual.mesh.volume)})
        extra=list(prepare_remainder(residual));offset=max(p.layer for p,_ in paths)+1
        if not extra:raise AnnularDeclined('localized sector preparation returned no paths')
        first=extra[0][0].layer
        paths.extend((replace(p,layer=offset+p.layer-first,front=None),replace(m,points=transform_points(to_chunk,m.points),normals=m.normals@to_chunk[:3,:3].T)) for p,m in extra)
    audit.emit('annular_chart_selected','Prepared periodic radial layers before any localized complementary sector',
               data={'chunk':chunk.id,'axis_local':fit.linear[2],'attachment_radius_mm':fit.radius,
                     'attachment_residual_mm':fit.residual,'panel_sagitta_mm':chart.sagitta,
                     'radial_layer_count':len(records),'paths':len(paths),'angular_island_order':True,'localized_sector':None if wedge is None else wedge[:3],
                     'source_volume_mm3':actual,'radial_volume_estimate_mm3':approx})
    return paths
