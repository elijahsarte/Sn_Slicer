from pathlib import Path
import numpy as np, json, trimesh
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely import from_wkb
from sn_slicer.annular_chart import fit_attachment,RadialChart,radial_paths
from sn_slicer.config import Settings
from types import SimpleNamespace as NS
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as Patch
D=json.loads((Path(__file__).parent/'fixtures/recorded_annular_v143.json').read_text());A=np.load(Path(__file__).parent/'fixtures/recorded_annular_v143.npz');S=Settings.model_validate(D['settings']);f=fit_attachment(A['contact'],.03);cc=D['chart'];c=RadialChart(f,cc['low'],cc['high'],cc['zlo']-f.origin[2],cc['zhi']-f.origin[2],S);a=NS(checkpoint=lambda:None,emit=lambda *a,**k:None)
records=[(j,lo,hi,from_wkb(str(w))) for j,(lo,hi,w) in enumerate(zip(c.levels[:-1],c.levels[1:],A['section_wkb']))];model=trimesh.Trimesh(A['vertices'],A['faces'],process=False);core=trimesh.Trimesh(A['core_vertices'],A['core_faces'],process=False)
fig,axs=plt.subplots(1,3,figsize=(16,5.8),layout='constrained')
def outline(ax):
 for mesh,col in [(model,'#57677d'),(core,'#b2bac7')]:
  sec=mesh.section(plane_origin=[0,0,54.27],plane_normal=[0,0,1]);
  for line in sec.discrete:ax.plot(line[:,0],line[:,1],color=col,lw=1.2)
 ax.set_aspect('equal');ax.set_xlim(-16,16);ax.set_ylim(-16,16);ax.set_xlabel('Part X (mm)');ax.set_ylabel('Part Y (mm)');ax.grid(alpha=.15)
ax=axs[0];outline(ax);p=A['failed_path'];ax.plot(p[:,0],p[:,1],color='#d05243',lw=2.5);ax.scatter([-7.921070],[8.206511],s=85,c='#d05243',marker='x',zorder=5);ax.set_title('A  |  v142: recorded failure\nClosed wall — 34.1° span, zero winding',loc='left',fontsize=11,weight='bold')
for ax,layer in zip(axs[1:],[0,8]):
 outline(ax);paths=list(radial_paths(c,[records[layer]],S,a));segments=[];values=[]
 for p,m in paths:
  if p.role!='wall' and p.role!='solid':continue
  segments.append(m.points[:,:2]);values.append(len(values))
 lc=LineCollection(segments,cmap='viridis',linewidths=1.1,alpha=.86);lc.set_array(np.array(values));ax.add_collection(lc)
 ax.set_title(f'{"B" if layer==0 else "C"}  |  computed radial layer {layer}\n'+('Follow available annular arcs' if layer==0 else 'Separate tooth spans; no extrusion across gaps'),loc='left',fontsize=11,weight='bold')
 if layer==8:
  start,end,cut=A['wedge'];th=np.linspace((start-.5)*2*np.pi/c.N,(end-.5)*2*np.pi/c.N,80);rlo=cut/np.cos(np.pi/c.N);rhi=c.high+1;xy=np.vstack((np.c_[rlo*np.cos(th),rlo*np.sin(th)],np.c_[rhi*np.cos(th[::-1]),rhi*np.sin(th[::-1])]))
  xyz=f.backward(np.c_[xy,np.zeros(len(xy))]);ax.add_patch(Patch(xyz[:,:2],closed=True,facecolor='#eab65b',edgecolor='#b48625',alpha=.22,label='Localized deferred sector'));ax.legend(loc='lower left',fontsize=8)
 fig.colorbar(lc,ax=ax,shrink=.54,label='Path order within radial layer')
fig.suptitle('Stress 15 / 06  •  actual archived model vs computed annular geometry',fontsize=16,weight='bold');fig.savefig('gear_annular_comparison_v143.png',dpi=180)
