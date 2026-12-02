"""Non-production architectural experiments. See the v127 report.

The reference here is the recorded collision scene and the independent exact
AABB index. Native Rtree is not replaced or benchmarked by this program.
"""
import sys,types,json,time,importlib.util,itertools,statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests'/'Examples'))
from test_branch_coherence_v127 import ExactIndex
if importlib.util.find_spec('manifold3d') is None:
    m=types.ModuleType('manifold3d')
    class Unavailable:
        def __init__(self,*a,**kw):raise RuntimeError('Native meshing unavailable')
    m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
from sn_slicer import support as sm
from sn_slicer.material_collision import _batch_separated,_component_projection
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld
from sn_slicer.math3d import transform_points
sm._new_spatial_index=ExactIndex

class BeadBVH:
    """Hierarchy of exact AABBs of oriented capsule-prism solids."""
    def __init__(self,centers,axes,half):
        extent=sm.bead_extent(axes,half);self.low=centers-extent;self.high=centers+extent;self.centers=centers
        self.root=self.build(np.arange(len(centers)))
    def build(self,ids):
        low=self.low[ids].min(axis=0);high=self.high[ids].max(axis=0)
        if len(ids)<=32:return (low,high,ids,None)
        axis=int(np.argmax(high-low));mid=len(ids)//2;ids=ids[np.argpartition(self.centers[ids,axis],mid)]
        return low,high,self.build(ids[:mid]),self.build(ids[mid:])
    def query(self,low,high,group=None):
        out=[];skipped=0;nodes=[self.root]
        while nodes:
            a,b,left,right=nodes.pop()
            if np.any((a>high)|(b<low)):continue
            if group is not None:
                direction,lo,hi,margin=group
                c=(a+b)*.5@direction;extent=(b-a)*.5@abs(direction)
                if lo-(c+extent)>margin+1e-10 or (c-extent)-hi>margin+1e-10:
                    skipped+=1;continue
            if right is None:
                ids=left;mask=((self.low[ids]<=high)&(self.high[ids]>=low)).all(axis=1);out.extend(ids[mask])
            else:nodes.extend((right,left))
        return sorted(out),skipped

def support_machine(c,m,b,d):
    g=c.geometry;local=m[:3,:3].T@d;radial=np.linalg.norm(local[:2]);v=np.zeros(3)
    if g.kind=='sphere':v=g.radius*local/max(np.linalg.norm(local),1e-30)
    elif g.kind=='cylinder':
        if radial:v[:2]=g.radius*local[:2]/radial
        v[2]=np.sign(local[2])*g.height/2
    elif g.kind=='cone':
        # Convex hull of the existing enclosing staircase; exact support
        # extrema occur at its two end cylinders.
        options=[]
        for r,z0,z1 in [(g.radius/24,-g.height,-g.height+g.height/24),(g.radius,-g.height/24,0.)]:
            a=np.r_[r*local[:2]/radial if radial else [0.,0.],z1 if local[2]>=0 else z0];options.append(a)
        v=max(options,key=lambda a:a@local)
    else:return transform_points(m,b.mean(axis=0)+(b[1]-b[0])/2*np.sign(local))
    return transform_points(m,np.asarray(g.offset)+v)

def support_bead(center,axes,half,d):
    l=axes.T@d;radial=np.linalg.norm(l[:2]);v=np.array([half[0]*np.sign(l[0]),0.,half[2]*np.sign(l[2])]);
    if radial:v[:2]+=half[1]*l[:2]/radial
    return center+axes@v

def gjk_separated(component,matrix,bounds,center,axes,half,margin):
    """GJK directions propose a strict, independently checked plane proof.

    Degenerate/simplex failures are unresolved, never a clearance claim.
    """
    middle=transform_points(matrix,bounds.mean(axis=0));d=center-middle;simplex=[]
    for _ in range(16):
        norm=np.linalg.norm(d)
        if not np.isfinite(norm) or norm<1e-10:return False
        d=d/norm
        lo,hi=_component_projection(component,matrix,bounds,middle,d)
        local=axes.T@d;ext=half[0]*abs(local[0])+half[1]*np.linalg.norm(local[:2])+half[2]*abs(local[2]);p=center@d
        if max(lo-(p+ext),(p-ext)-hi)>margin+1e-9:return True
        w=support_machine(component,matrix,bounds,d)-support_bead(center,axes,half,-d)
        if any(np.linalg.norm(w-x)<=1e-10 for x in simplex):return False
        simplex.append(w);best=None
        for count in range(1,min(4,len(simplex))+1):
            for ids in itertools.combinations(range(len(simplex)),count):
                a=np.asarray([simplex[i] for i in ids]);gram=a@a.T
                k=np.block([[gram,np.ones((count,1))],[np.ones((1,count)),np.zeros((1,1))]])
                try:weights=np.linalg.lstsq(k,np.r_[np.zeros(count),1.],rcond=1e-12)[0][:-1]
                except np.linalg.LinAlgError:continue
                if weights.min()<-1e-9 or abs(weights.sum()-1)>1e-8:continue
                closest=weights@a;value=closest@closest
                if best is None or value<best[0]:best=(value,closest,ids)
        if best is None:return False
        simplex=[simplex[i] for i in best[2]];d=-best[1]
    return False

def scene():
    p=ROOT/'tests/Examples/fixtures/stress04_edge18_material_order_v125.json';d=json.loads(p.read_text());v=np.load(p.with_suffix('.npz'))
    kin=Kinematics(Machine.model_validate(d['machine']));settings=Settings.model_validate(d['settings']);audit=types.SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**kw:None)
    w=CollisionWorld(kin,settings,audit);n,m=d['terminal_sizes'];mat=sm.MaterialSupport(settings,w.meshes.get(kin.machine.bed));mat.beads.extend(zip(v['bead_centers'][:m],v['bead_axes'][:m],v['bead_halves'][:m]));mat.finish_bulk_load();comp=kin.components[kin.machine.tool];bounds=w.bounds[comp.name];queries=[]
    for q in v['joints']:
        pose=kin.forward(q);matrix=np.linalg.inv(pose.frames[kin.machine.bed])@pose.frames[comp.name];middle=transform_points(matrix,bounds.mean(axis=0));extent=abs(matrix[:3,:3])@((bounds[1]-bounds[0])/2);margin=w.machine.clearance+1e-8;direction=matrix[:3,2];lo,hi=_component_projection(comp,matrix,bounds,middle,direction);queries.append((matrix,middle,middle-extent-margin,middle+extent+margin,(direction,lo,hi,margin)))
    return comp,bounds,mat,v,queries

def main():
    comp,bounds,mat,v,queries=scene();start=time.perf_counter();hier=BeadBVH(v['bead_centers'],v['bead_axes'],v['bead_halves']);build=time.perf_counter()-start
    rows={};ids_ref=[]
    for mode in ['reference','hierarchy','group']:
        samples=[];skips=[];results=[]
        for rep in range(3):
            t=time.perf_counter();results=[];skip=0;counts=0;ids=[]
            for m,mid,low,high,group in queries:
                if mode=='reference':candidates=list(mat.index.intersection(tuple(low)+tuple(high)))
                else:
                    candidates,k=hier.query(low,high,group if mode=='group' else None);skip+=k
                ids.append(candidates);counts+=len(candidates);results.append(_batch_separated(comp,m,bounds,mid,group[3],mat,candidates) if candidates else True)
            samples.append(time.perf_counter()-t);skips.append(skip)
        if mode=='reference':ids_ref=ids;result_ref=results
        if mode=='hierarchy':assert ids==ids_ref
        assert results==result_ref
        rows[mode]={'times':samples,'candidate_beads':counts,'skipped_nodes':skips[-1],'decisions':sum(results)}
    # Try GJK only on the actually unresolved bead pairs, not on all beads.
    unresolved=[]
    for (m,mid,low,high,group),ids in zip(queries,ids_ref):
        for i in ids:
            if not _batch_separated(comp,m,bounds,mid,group[3],mat,[i]):unresolved.append((m,group[3],*mat.beads[i]))
    t=time.perf_counter();clear=sum(gjk_separated(comp,m,bounds,center,axes,half,margin) for m,margin,center,axes,half in unresolved);elapsed=time.perf_counter()-t
    print(json.dumps({'bvh_build_s':build,'hierarchy':rows,'gjk':{'unresolved_bead_pairs':len(unresolved),'new_separating_certificates':clear,'seconds':elapsed}}))
if __name__=='__main__':main()
