"""Tolerance-bounded analytic circles for intended smooth planar contours.

New code using SciPy circle fitting. This is geometry planning, not a comparison
metric; the independent simulator still executes only actual joints and E.
"""
import numpy as np
from scipy.optimize import least_squares


def fit_circle(points,tolerance,max_chord_error=None):
    points=np.asarray(points,float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<17 or not np.isfinite(points).all()
            or not np.isfinite(tolerance) or tolerance<=0
            or np.linalg.norm(points[0]-points[-1])>1e-8 or np.ptp(points[:,2])>1e-10):return None
    xy=points[:-1,:2];center=xy.mean(axis=0);radius=float(np.linalg.norm(xy-center,axis=1).mean())
    if radius<=tolerance*10:return None
    result=least_squares(lambda v:np.linalg.norm(xy-v[:2],axis=1)-v[2],np.r_[center,radius],max_nfev=30,
                         ftol=1e-10,xtol=1e-10,gtol=1e-10)
    if not result.success or result.x[2]<=0:return None
    # Bound the ENTIRE input polygon, not just its vertices. A coarse inscribed
    # polygon has vertices exactly on a circle but may have a large edge sag.
    a=points[:-1,:2]-result.x[:2];b=points[1:,:2]-result.x[:2];edge=b-a
    squared=np.einsum('ij,ij->i',edge,edge)
    if np.any(squared<=1e-24):return None
    u=np.clip(-np.einsum('ij,ij->i',a,edge)/squared,0,1)
    minimum=np.linalg.norm(a+u[:,None]*edge,axis=1)
    residual=float(max(np.abs(result.fun).max(),np.abs(minimum-result.x[2]).max()))
    if residual>tolerance:return None
    theta=np.unwrap(np.arctan2(points[:,1]-result.x[1],points[:,0]-result.x[0]))
    difference=np.diff(theta);direction=float(np.sign(theta[-1]-theta[0]))
    if not direction or np.any(direction*difference<-1e-8) or abs(abs(theta[-1]-theta[0])-2*np.pi)>1e-5:return None
    spans=4
    if max_chord_error is not None:
        if not np.isfinite(max_chord_error) or max_chord_error<=0:return None
        step=2*np.arccos(1-min(max_chord_error/result.x[2],1.))
        spans=max(4,int(np.ceil(2*np.pi/step)))
        if spans>4096:return None
    angles=np.linspace(theta[0],theta[0]+direction*2*np.pi,spans+1)
    anchors=np.c_[result.x[0]+result.x[2]*np.cos(angles),result.x[1]+result.x[2]*np.sin(angles),np.full(len(angles),points[0,2])]
    anchors[-1]=anchors[0]
    return anchors,{'center':[float(result.x[0]),float(result.x[1]),float(points[0,2])],
                    'radius':float(result.x[2]),'direction':direction,'fit_error_mm':residual,
                    'source_points':len(points),'spans':spans,'maximum_chord_error_mm':max_chord_error,
                    'fitted_by':'scipy.optimize.least_squares'}


def circle_fraction(start,end,fraction,curve):
    center=curve['center'];normal=curve['normal'];radius=curve['radius']
    a=np.asarray(start)-center;b=np.asarray(end)-center
    a-=normal*np.dot(a,normal);b-=normal*np.dot(b,normal)
    a/=np.linalg.norm(a);b/=np.linalg.norm(b)
    theta=np.arctan2(np.dot(normal,np.cross(a,b)),np.dot(a,b))
    # Every source span is at most a quarter turn; subdivisions retain that
    # signed short arc, never introduce an extra winding.
    return center+radius*(a*np.cos(fraction*theta)+np.cross(normal,a)*np.sin(fraction*theta))


def circle_length(start,end,curve):
    a=np.asarray(start)-curve['center'];b=np.asarray(end)-curve['center']
    angle=np.arctan2(abs(np.dot(curve['normal'],np.cross(a,b))),np.dot(a,b))
    return float(curve['radius']*angle)
