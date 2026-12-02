"""Visualize actual recorded nozzle candidate funnel (prepared prefix, exact AABB index)."""
import sys,json,types,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests'/'Examples'))
from test_branch_coherence_v127 import ExactIndex
if importlib.util.find_spec('manifold3d') is None:
    m=types.ModuleType('manifold3d')
    class Unavailable:
        def __init__(self,*a,**kw):raise RuntimeError('Native meshing unavailable')
    m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
from sn_slicer import support as sm,collision as cm
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import transform_points,unit
from sn_slicer.material_collision import _batch_separated
sm._new_spatial_index=ExactIndex

def inspect(out):
    p=ROOT/'tests/Examples/fixtures/stress04_edge18_material_order_v125.json';d=json.loads(p.read_text());v=np.load(p.with_suffix('.npz'));kin=Kinematics(Machine.model_validate(d['machine']));settings=Settings.model_validate(d['settings']);audit=types.SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**kw:None);w=cm.CollisionWorld(kin,settings,audit);mat=sm.MaterialSupport(settings,w.meshes.get(kin.machine.bed));n,m=d['terminal_sizes'];w.centers.extend(v['centers'][:n]);w.radii.extend(v['radii'][:n]);w._include_material(v['centers'][:n],v['radii'][:n]);mat.beads.extend(zip(v['bead_centers'][:m],v['bead_axes'][:m],v['bead_halves'][:m]));mat.finish_bulk_load();w.register_material_geometry(mat);w._index_pending();pose=kin.forward(v['joints'][0]);point=np.asarray(d['target']);comp=kin.components[kin.machine.tool];g=comp.geometry;bounds=w.bounds[comp.name];frame=np.linalg.inv(pose.frames[kin.machine.bed])@pose.frames[comp.name];inv=np.linalg.inv(frame)
    cover,radii=cm._local_shape_cover(g.kind,g.radius,g.height,tuple(g.offset));cover_world=transform_points(frame,cover);qr=radii+w.machine.clearance+1e-8
    near,rs=w._shape_nearby(g,frame,bounds);local=transform_points(inv,near);eligible=cm._within_bounds(local,bounds,rs+w.machine.clearance);hits=np.zeros(len(local),dtype=bool);hits[eligible]=cm._shape_collisions(local[eligible],g,bounds,rs[eligible]+w.machine.clearance);contact=(np.linalg.norm(near-point,axis=1)<=w.machine.contact_allowance+rs)&(((local-np.asarray(w.machine.tcp))@unit(w.machine.tool_up))<w.machine.contact_allowance);nonexempt=hits&~contact
    mid=transform_points(frame,bounds.mean(axis=0));extent=abs(frame[:3,:3])@((bounds[1]-bounds[0])/2);margin=w.machine.clearance+1e-8;ids=list(mat.index.intersection(tuple(mid-extent-margin)+tuple(mid+extent+margin)));firstbatch=ids[:16];separated=[_batch_separated(comp,frame,bounds,mid,margin,mat,[i]) for i in firstbatch]
    blocks=[]
    for level in sorted(w._index_blocks,reverse=True):
        ext=w._block_extrema[level];sel=(((cover_world+qr[:,None])>=ext.lower)&((cover_world-qr[:,None])<=ext.upper)).all(axis=1);blocks.append(dict(level=level,points=len(w._index_blocks[level][0]),intersecting_cover_balls=int(sel.sum()),padding_radius=ext.padding_radius,large_count=0 if ext.large_indices is None else len(ext.large_indices)))
    result=dict(run=d['run'],scene_spheres=n,scene_beads=m,pose_index=0,tool_radius=g.radius,tool_height=g.height,tool_offset=g.offset,clearance=w.machine.clearance,contact_allowance=w.machine.contact_allowance,cover_count=len(cover),cover_radii=radii.tolist(),query_radii=qr.tolist(),largest_radius=w.maximum_bead_radius,blocks=blocks,nearby_spheres=len(near),local_aabb_pass=int(eligible.sum()),shape_hits=int(hits.sum()),exempt_hits=int((hits&contact).sum()),nonexempt_hits=int(nonexempt.sum()),bead_aabb_candidates=len(ids),first_batch_unresolved=int((~np.asarray(separated)).sum()),final_clear=w.check_pose(pose,point).clear)
    print(json.dumps(result));Path(out).with_suffix('.json').write_text(json.dumps(result,indent=2))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(13,5.3),layout='constrained');fig.patch.set_facecolor('#ffffff');
    # Meridional view of rotationally symmetric tool; local z is retained.
    x=np.hypot(local[:,0]-g.offset[0],local[:,1]-g.offset[1]);z=local[:,2]-g.offset[2];triangle=np.array([[0.,-g.height],[g.radius,0.],[0.,0.]])
    for ax in axs:
        ax.fill(triangle[:,0],triangle[:,1],color='#d7e5ec',ec='#334155',lw=1.5,zorder=0);ax.set(xlabel='Radial distance from nozzle axis (mm)',ylabel='Axial position (mm)',xlim=(-.25,7),ylim=(-13.8,2.3));ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.12)
    for c,r in zip(cover,qr):
        a=np.linspace(-np.pi/2,np.pi/2,100);axs[0].plot(r*np.cos(a),c[2]-g.offset[2]+r*np.sin(a),c='#0f766e',lw=1,alpha=.8)
    axs[0].scatter(x,z,s=8,c='#94a3b8',alpha=.5);axs[0].set_title(f'1. Cover-ball union\n{len(near):,} sphere candidates',loc='left',fontweight='bold')
    axs[1].scatter(x[~eligible],z[~eligible],s=8,c='#cbd5e1',alpha=.45,label='Discarded by box');axs[1].scatter(x[eligible],z[eligible],s=10,c='#0f766e',alpha=.6,label='Pass local box');axs[1].set_title(f'2. Local box filter\n{int(eligible.sum()):,} remain',loc='left',fontweight='bold');axs[1].legend(loc='upper right',fontsize=8)
    axs[2].scatter(x[eligible&~hits],z[eligible&~hits],s=8,c='#94a3b8',alpha=.4,label='No shape hit');axs[2].scatter(x[hits&contact],z[hits&contact],s=12,c='#0f766e',alpha=.7,label='Allowed tip contact');axs[2].scatter(x[nonexempt],z[nonexempt],s=13,c='#b91c1c',alpha=.7,label='Unexempt shape hit');axs[2].set_title(f'3. Shape + tip gate\n{int(nonexempt.sum()):,} nonexempt hits',loc='left',fontweight='bold');axs[2].legend(loc='upper right',fontsize=8)
    fig.suptitle('Recorded nozzle pose: from spatial candidates to possible collision',fontsize=16,fontweight='bold');fig.savefig(out,dpi=170,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':inspect(sys.argv[1])
