"""Triangle-BVH prototype, using real branch model as stand-in custom hardware.
No custom hardware mesh exists in the recorded machine. Retain bbox behavior
in production unless the complete replacement is verified and faster.
"""
import json,time
from pathlib import Path
import numpy as np
import trimesh
ROOT=Path(__file__).resolve().parents[2]
class TriangleBVH:
    def __init__(self,triangles):
        self.t=triangles;self.lo=triangles.min(axis=1);self.hi=triangles.max(axis=1);self.c=triangles.mean(axis=1);self.root=self.build(np.arange(len(triangles)))
    def build(self,ids):
        lo=self.lo[ids].min(axis=0);hi=self.hi[ids].max(axis=0)
        if len(ids)<=16:return lo,hi,ids,None
        k=np.argmax(hi-lo);i=len(ids)//2;ids=ids[np.argpartition(self.c[ids,k],i)];return lo,hi,self.build(ids[:i]),self.build(ids[i:])
    def intersects_surface(self,p,r):
        nodes=[self.root]
        while nodes:
            lo,hi,left,right=nodes.pop();distance=np.maximum(np.maximum(lo-p,p-hi),0.)
            if distance@distance>r*r+1e-10:continue
            if right is None:
                closest=trimesh.triangles.closest_point(self.t[left],np.broadcast_to(p,(len(left),3)))
                if np.any(np.linalg.norm(closest-p,axis=1)<=r+1e-10):return True
            else:nodes.extend((right,left))
        return False
    def outside(self,p):
        # Signed solid angle for the watertight, consistently wound reference.
        # Treat uncertain and nonfinite winding as occupied.
        a,b,c=(self.t-p).transpose(1,0,2);na,nb,nc=(np.linalg.norm(x,axis=1) for x in (a,b,c));num=np.einsum('ij,ij->i',a,np.cross(b,c));den=na*nb*nc+(a*b).sum(axis=1)*nc+(b*c).sum(axis=1)*na+(c*a).sum(axis=1)*nb;w=2*np.arctan2(num,den).sum();return bool(np.isfinite(w) and abs(w)<1e-6)

def main():
    with np.load(ROOT/'tests/Examples/fixtures/branch04_model_v127.npz') as v:m=trimesh.Trimesh(v['vertices'],v['faces'],process=False)
    assert m.is_watertight and m.is_winding_consistent
    rng=np.random.default_rng(127);points=rng.uniform(m.bounds[0]-2,m.bounds[1]+2,(128,3));radii=rng.uniform(.1,.8,len(points));t=time.perf_counter();tree=TriangleBVH(m.triangles);build=time.perf_counter()-t
    t=time.perf_counter();a=np.linalg.norm(np.maximum(np.maximum(m.bounds[0]-points,points-m.bounds[1]),0.),axis=1)<=radii;old=time.perf_counter()-t
    t=time.perf_counter();b=np.array([oldhit and (tree.intersects_surface(p,r) or not tree.outside(p)) for p,r,oldhit in zip(points,radii,a)]);new=time.perf_counter()-t
    # Verify BVH's surface answers against an exhaustive triangle distance.
    for p,r in zip(points,radii):
        q=trimesh.triangles.closest_point(tree.t,np.broadcast_to(p,(len(tree.t),3)));assert tree.intersects_surface(p,r)==bool(np.any(np.linalg.norm(q-p,axis=1)<=r+1e-10))
    print(json.dumps(dict(triangles=len(m.faces),queries=len(points),box_seconds=old,bvh_seconds=new,build_seconds=build,box_hits=int(a.sum()),mesh_hits=int(b.sum()),surface_checks_matched=len(points))))
if __name__=='__main__':main()
