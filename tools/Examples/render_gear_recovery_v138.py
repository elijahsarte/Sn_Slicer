"""Render exact saved mesh and path; all geometry from recorded fixture."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import trimesh
root=Path(__file__).resolve().parents[2]
x=np.load(root/'tests/Examples/fixtures/recorded_gear_recovery_v138.npz');m=np.load(root/'artifacts/v138/recorded_model.npz');out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'artifacts/v138';out.mkdir(exist_ok=True,parents=True)
p=x['points'];n=x['normals'];h=x['heights'];j=int(x['edge_index']);a,b=p[j-1:j+1];d=b-a;L=np.linalg.norm(d);t=d/L;N=n[j];H=t-N*(t@N);H/=np.linalg.norm(H);V,F=m['vertices'],m['faces'];mesh=trimesh.Trimesh(V,F,process=False)
# section at end z (use part-space coordinates, not translated planar projection)
sec=mesh.section(plane_origin=[0,0,b[2]],plane_normal=[0,0,1]);fig=plt.figure(figsize=(11,6.8),layout='constrained');ax=fig.add_subplot(121,projection='3d');tri=V[F];norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-20);light=np.array([.4,-.5,.75]);shade=.48+.44*np.maximum(0,norm@light);rgba=np.c_[shade*.73,shade*.84,shade,np.full(len(shade),.65)];ax.add_collection3d(Poly3DCollection(tri,facecolors=rgba,linewidths=0));ax.scatter(*b,c='#c92a39',s=55,depthshade=False);ax.scatter(*x['worker_end'],c='#e69f00',s=42,depthshade=False);ax.plot(*p[max(0,j-65):j+1].T,c='#167c8c',lw=2);ax.set_xlim(-18,18);ax.set_ylim(-18,18);ax.set_zlim(0,66);ax.set_box_aspect((36,36,66));ax.view_init(elev=24,azim=117);ax.set_title('A  |  Full recorded model');ax.set_xlabel('X (mm)');ax.set_ylabel('Y (mm)');ax.set_zlabel('Z (mm)');ax.text2D(.01,.02,'Red: fatal recovery target\nAmber: optional worker stop',transform=ax.transAxes,fontsize=10)
ax=fig.add_subplot(122); 
for q in sec.discrete:ax.plot(q[:,0],q[:,1],c='#35475e',lw=1.4)
ax.plot(p[:,0],p[:,1],c='#8db5bd',lw=.6,alpha=.6,label='Mapped contour (XY projection)');ax.plot(p[j-12:j+1,0],p[j-12:j+1,1],c='#167c8c',lw=2.5,label='Approaching path');ax.scatter(*b[:2],c='#c92a39',s=70,zorder=5,label='Fatal source-edge target');ax.annotate('(-7.909, 8.189) mm',b[:2],xytext=(-15,16),arrowprops={'arrowstyle':'->','color':'#c92a39'},fontsize=10);ax.set_aspect('equal');ax.set_xlabel('X (mm)');ax.set_ylabel('Y (mm)');ax.set_title(f'B  |  True mesh cross-section, Z = {b[2]:.3f} mm');ax.legend(loc='lower center',fontsize=8);ax.grid(alpha=.15);fig.suptitle('Stress-15 / 06 • v137 recorded recovery failure',fontsize=15,fontweight='bold');fig.savefig(out/'gear_failure_location_v138.png',dpi=190);plt.close(fig)
# exact local vector plane (t,N); no arbitrary mesh drawing.
fig=plt.figure(figsize=(11,6.4),layout='constrained');ax=fig.add_subplot(121,projection='3d'); q=p[j-5:j+5];ax.plot(*q.T,color='#a5abb4',lw=2,label='Adjacent source edges');u=np.linspace(0,1,5);pieces=a+u[:,None]*d;ax.plot(*pieces.T,'o-',c='#c92a39',lw=3,ms=5,label='Four 0.02966 mm pieces');
for vector,label,c in [(N,'field normal n','#2867b2'),(t,'raw direction t','#c47d00'),(H,'projected heading h','#14836c')]:
 ax.quiver(*b,*vector,length=.20,color=c,arrow_length_ratio=.16,lw=2);end=b+.23*vector;ax.text(*end,label,color=c,fontsize=9)
ax.set_box_aspect((1,1,1));ctr=(a+b)/2;ax.set_xlim(ctr[0]-.38,ctr[0]+.38);ax.set_ylim(ctr[1]-.38,ctr[1]+.38);ax.set_zlim(ctr[2]-.38,ctr[2]+.38);ax.view_init(elev=19,azim=40);ax.set_xlabel('X (mm)');ax.set_ylabel('Y (mm)');ax.set_zlabel('Z (mm)');ax.set_title('A  |  Recorded source edge and direction vectors');ax.legend(loc='upper left',fontsize=8)
ax=fig.add_subplot(222);ax.plot(u*L,(1-u)*h[j-1]+u*h[j],'o-',c='#2867b2');ax.set_ylabel('Bead height (mm)');ax.set_xlabel('Distance along source edge (mm)');ax.set_title('B  |  Four scalar-height intervals');ax.grid(alpha=.25)
ax=fig.add_subplot(224);theta=np.arcsin(abs(t@N));ax.arrow(0,0,1,0,width=.014,color='#14836c',length_includes_head=True);ax.arrow(0,0,0,1,width=.014,color='#2867b2',length_includes_head=True);ax.arrow(0,0,np.cos(theta),np.sin(theta),width=.014,color='#c47d00',length_includes_head=True);angles=np.linspace(0,theta,80);ax.plot(.4*np.cos(angles),.4*np.sin(angles),c='#c92a39');ax.text(.43*np.cos(theta/2),.43*np.sin(theta/2),f'{np.degrees(theta):.2f}°',color='#c92a39');ax.text(1.02,0,'h');ax.text(0,1.02,'n');ax.text(np.cos(theta)+.025,np.sin(theta),'t');ax.set_xlim(-.12,1.22);ax.set_ylim(-.10,1.15);ax.set_aspect('equal');ax.axis('off');ax.set_title('C  |  Exact plane projection (unit vectors)');fig.suptitle('Why a valid IK heading can be rejected by a raw-tangent test',fontsize=14,fontweight='bold');fig.savefig(out/'gear_failure_vectors_v138.png',dpi=190);plt.close(fig)
