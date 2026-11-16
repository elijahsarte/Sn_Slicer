"""Resolution-bounded prior-parent contact witnesses for curved attachments."""
import numpy as np
import trimesh
from rtree import index
from shapely import contains_xy
from .geometry import polygons
from .math3d import unit


def parent_witness(candidate, original, cells, substrate, settings, audit):
    triangles=candidate[cells]
    edges=np.transpose(triangles[:,1:]-triangles[:,0,None],(0,2,1))
    inverse=np.linalg.inv(edges)
    old_edges=np.transpose(original[cells[:,1:]]-original[cells[:,0,None]],(0,2,1))
    jacobian=old_edges@inverse
    tree=index.Index(((i,tuple(t.min(axis=0))+tuple(t.max(axis=0)),None)
                      for i,t in enumerate(triangles)),properties=index.Property(dimension=3))
    spacing=min(settings.line_width,settings.layer_height)/2
    tolerance=min(.03,settings.layer_height*.05)
    def check(z,excess):
        samples=[]
        for poly in polygons(excess):
            for ring in [poly.exterior,*poly.interiors]:
                xy=np.asarray(ring.coords)
                for a,b in zip(xy[:-1],xy[1:]):
                    count=max(1,int(np.ceil(np.linalg.norm(b-a)/spacing)))
                    samples.extend(a+np.linspace(0,1,count+1)[:,None]*(b-a))
            lo,bot,hi,top=poly.bounds
            if (hi-lo)*(top-bot)/spacing**2>100000:return False
            x,y=np.meshgrid(np.arange(lo,hi+spacing,spacing),np.arange(bot,top+spacing,spacing))
            xy=np.c_[x.ravel(),y.ravel()];samples.extend(xy[contains_xy(poly,xy[:,0],xy[:,1])])
        if len(samples)>100000:return False
        probes=[]
        for xy in samples:
            audit.checkpoint();p=np.r_[xy,z]
            ids=np.asarray(list(tree.intersection(tuple(p-1e-7)+tuple(p+1e-7))),int)
            if not len(ids):return False
            tail=np.einsum('nij,nj->ni',inverse[ids],p-triangles[ids,0])
            weights=np.c_[1-tail.sum(axis=1),tail]
            valid=np.flatnonzero(weights.min(axis=1)>=-1e-6)
            if not len(valid):return False
            choice=valid[np.argmax(weights[valid].min(axis=1))];cell=ids[choice]
            point=weights[choice]@original[cells[cell]]
            normal=unit(np.linalg.solve(jacobian[cell].T,[0.,0.,1.]))
            probes.append(point-normal*settings.layer_height)
        if not probes:return False
        probes=np.asarray(probes)
        # Same parent-solid contact test used for isolated chunk preparation;
        # the final planner must still check actual previously deposited beads.
        for start in range(0,len(probes),16):
            batch=probes[start:start+16]
            _,distance,_=trimesh.proximity.closest_point(substrate,batch)
            missing=distance>tolerance
            if missing.any() and not substrate.contains(batch[missing]).all():return False
        return True
    return check
