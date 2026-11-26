"""Rebuild source-STL workload proxies from the separate testing-model ZIP.
No slicer execution, no extraction to disk. Binary and ASCII STL, original orientation.
"""
import argparse, hashlib, json, struct, zipfile, re
from pathlib import Path
import numpy as np

DT=np.dtype([('normal','<f4',(3,)),('tri','<f4',(3,3)),('attribute','<u2')])

def analyze(raw, name, h=.4, spacing=2., walls=2):
    n=struct.unpack_from('<I',raw,80)[0]
    if len(raw)==84+50*n:
        tri=np.frombuffer(raw,dtype=DT,offset=84,count=n)['tri']
    else:
        vertices=re.findall(rb'^\s*vertex[ \t]+([^\r\n]+)',raw,re.MULTILINE)
        if not vertices or len(vertices)%3: raise ValueError(f'Invalid ASCII STL: {name}')
        tri=np.fromstring(b' '.join(vertices).decode('ascii'),sep=' ',dtype=float).reshape(-1,3,3); n=len(tri)
    lo=tri[:,:,2].min(axis=1).astype(float);hi=tri[:,:,2].max(axis=1).astype(float)
    zmin=float(lo.min());zmax=float(hi.max());layers=max(1,int(np.ceil((zmax-zmin)/h)))
    # Same midpoint convention as centered planar slicing, including partial top layer.
    offsets=np.arange(layers)*h; planes=zmin+offsets+np.minimum(h,zmax-zmin-offsets)/2
    # Strict crossings (not coplanar or endpoint touches). Count each triangle once per plane.
    hits=int(np.sum(np.searchsorted(planes,hi,side='left')-np.searchsorted(planes,lo,side='right'),where=hi>lo,dtype=np.int64))
    # Stratified sample of up to 31 actual layer planes. Length of every strict intersection segment.
    # Samples at exact vertex heights use half-open crossings to avoid duplicate vertices.
    indices=np.unique(np.linspace(0,layers-1,min(31,layers),dtype=int));lengths=[]
    for i in indices:
        z=planes[i]; selected=tri[(lo<z)&(hi>z)].astype(float); v=selected; a=v; b=np.roll(v,-1,axis=1)
        az=a[:,:,2];bz=b[:,:,2];mask=((az<=z)&(bz>z))|((bz<=z)&(az>z)); rr,cc=np.nonzero(mask)
        if len(rr)==0:lengths.append(0.);continue
        x=a[rr,cc];y=b[rr,cc];t=(z-x[:,2])/(y[:,2]-x[:,2]);p=x+t[:,None]*(y-x)
        # Strictly crossing triangles have exactly two half-open edge intersections.
        counts=np.bincount(rr,minlength=len(v)); valid=counts[rr]==2;p=p[valid]
        lengths.append(float(np.linalg.norm(p[::2]-p[1::2],axis=1).sum()))
    # Interpolate sampled lengths over the full discrete layer schedule, not full 3D slicing.
    perimeter=float(np.interp(np.arange(layers),indices,lengths).sum())
    return dict(model=name.removeprefix('examples/'),sha256=hashlib.sha256(raw).hexdigest(),triangles=n,layers=layers,height_mm=zmax-zmin,plane_triangle_hits=hits,section_length_sampled_planes=len(indices),estimated_total_source_contour_mm=round(perimeter,2),perimeter_samples_proxy=round(walls*perimeter/spacing))

def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('output');a=p.parse_args()
    with zipfile.ZipFile(a.archive) as z:
        rows=[analyze(z.read(n),n) for n in sorted(z.namelist()) if n.lower().endswith('.stl') and 'old' not in n.lower().split('/')]
    out={'assumptions':{'layer_height_mm':.4,'wall_count':2,'path_sample_spacing_mm':2.,'orientation':'source Z; no decomposition, no rotation, no caching','plane_triangle_hits':'exact count of strict triangle/plane overlaps on midpoint grid; not CPU calls','perimeter_samples_proxy':'2 × estimated sum of source section lengths / 2 mm; offset, infill, skin, hollow, supports, adaptive subdivisions and shortcuts omitted'},'models':rows}
    Path(a.output).write_text(json.dumps(out,indent=2),encoding='utf-8')
if __name__=='__main__':main()
