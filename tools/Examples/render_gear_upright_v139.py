"""Kinematic illustration of the real benchmark mesh with A=90 and B varied.

Uses the archived model and eight-axis machine fixture. These are example
endpoint poses, not a certified deposition or travel sequence.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from sn_slicer.config import Machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import transform_points,unit
import json

k=Kinematics(Machine.model_validate_json((ROOT/'tests/fixtures/recorded_eight_axis_machine_v23.json').read_text()))
mesh=np.load(ROOT/'tests/Examples/fixtures/recorded_gear_seam_v136.model.npz')
V,F=mesh['vertices'],mesh['faces']
data=json.loads((ROOT/'tests/Examples/fixtures/recorded_gear_upright_v139.json').read_text());p=np.asarray(data['point'])
# Orthographic projection; the camera is fixed across panels.
view=unit([1.,-1.4,.95]);right=unit(np.cross([0.,0.,1.],view));up=unit(np.cross(view,right));camera=np.array([right,up,view]).T
fig,axes=plt.subplots(1,3,figsize=(13,5.1),facecolor='#f8fafc')
for ax,B in zip(axes,[-40.,0.,40.]):
    q=k.home.copy();q[3]=90.;q[4]=B
    pose=k.forward(q);bed=pose.frames[k.machine.bed]
    target=transform_points(bed,p);W=transform_points(bed,V)
    # Orthographic painter's algorithm: the cropped bed and mesh use actual FK.
    crop=transform_points(bed,np.array([[-22,-22,0],[22,-22,0],[22,22,0],[-22,22,0]]))
    triangles=W[F];normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]);norms=np.linalg.norm(normals,axis=1)
    normal=np.divide(normals,norms[:,None],out=np.zeros_like(normals),where=norms[:,None]>0)
    light=unit([.2,-.6,1.]);shade=.56+.44*np.abs(normal@light)
    colors=np.array([.24,.48,.67])[None,:]*shade[:,None]+np.array([.15,.17,.18])
    P=triangles@camera;bed2=crop@camera
    polys=[*P[:,:,:2],bed2[:,:2]];depth=np.r_[P[:,:,2].mean(axis=1),bed2[:,2].mean()];colors=np.vstack([colors,[.75,.81,.86]])
    order=np.argsort(depth);ax.add_collection(PolyCollection([polys[i] for i in order],facecolors=colors[order],edgecolors='none',rasterized=True))
    ax.plot(*np.vstack([bed2,bed2[:1]])[:,:2].T,color='#526879',linewidth=1.2,alpha=.85)
    # Nozzle axis and target are marked in world coordinates; body drawing is
    # schematic and not intended as a swept-collision certificate.
    T=target@camera;U=(target+12*np.array([0.,0.,1.]))@camera
    ax.scatter(T[0],T[1],s=26,color='#d14b3b',zorder=10)
    ax.annotate('',xy=U[:2],xytext=T[:2],arrowprops={'arrowstyle':'-|>','color':'#b3232b','lw':3},zorder=12)
    ax.annotate('Upright nozzle',xy=U[:2],xytext=(U[0]+4,U[1]+5),fontsize=9,color='#a11f26',ha='left',arrowprops={'arrowstyle':'-','color':'#a11f26','lw':.7})
    O=np.zeros(3)@camera;Z=np.array([0.,0.,20.])@camera
    ax.annotate('',xy=Z[:2],xytext=O[:2],arrowprops={'arrowstyle':'-|>','color':'#12766c','lw':2.3},zorder=13)
    ax.text(Z[0]-2,Z[1]+2,'B axis\n(world +Z)',ha='right',fontsize=9,color='#116960')
    ax.set_title(f'A = 90°   |   B = {B:+.0f}°',loc='left',fontsize=13,fontweight='bold',color='#172c42',pad=12)
    ax.set_xlim(-70,60);ax.set_ylim(-46,60);ax.set_aspect('equal');ax.axis('off')
fig.suptitle('Bed pitch becomes an upright turning axis',fontsize=19,fontweight='bold',x=.055,ha='left',y=.98,color='#172c42')
fig.text(.055,.885,'Actual Stress-15/06 mesh transformed by the archived machine kinematics. The nozzle axis remains vertical.',fontsize=11,color='#40566a')
fig.text(.055,.045,'Illustrative endpoints only. The bed is cropped to a 44 mm local patch; collision, joint interpolation and support are not certified by this figure.',fontsize=9,color='#40566a')
fig.subplots_adjust(left=.035,right=.985,top=.82,bottom=.11,wspace=.025)
out=ROOT/'artifacts/v139/bed_pitch_upright.png';out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=180,bbox_inches='tight',pad_inches=.18);plt.close(fig)
print(out)
