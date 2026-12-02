"""Compare original and compacted prepared contours; no machine motion is certified."""
import argparse,io,json,time,zipfile
import numpy as np
from sn_slicer.config import Settings
from sn_slicer.deposition_resolution import compact_indices,localize_micro_intervals

def main():
    parser=argparse.ArgumentParser();parser.add_argument('prepared');a=parser.parse_args();s=Settings(layer_height=.4,line_width=.45)
    result={k:0 for k in ['contours','before_short','after_short','before_edges','after_edges','before_pieces','after_pieces','removed_vertices','localized_transitions']};result.update(min_after=float('inf'),min_piece_after=float('inf'));start=time.perf_counter();rows=[]
    with zipfile.ZipFile(a.prepared) as z:
        for i in range(json.loads(z.read('count.json'))):
            m=json.loads(z.read(f'{i}/meta.json'));x={k:np.load(io.BytesIO(z.read(f'{i}/{k}.npy')),allow_pickle=False) for k in m['arrays']};p,n,src,v=[x[k] for k in ('points','normals','mapped_source','scales')]
            if len(p)<2:continue
            h0=m.get('thickness') or s.layer_height;h=h0*x['thickness_scales'] if 'thickness_scales' in x else None
            length=np.linalg.norm(np.diff(p,axis=0),axis=1);sl=np.linalg.norm(np.diff(src,axis=0),axis=1)
            # This scan uses nominal constant-width extrusion for all paths. The
            # planner uses actual source widths/extrusion if supplied instead.
            b=sl*h0*s.line_width/(np.pi*(1.75/2)**2);e=b*(v[:-1]+v[1:])*.5
            def stats(ll,hh):
                valid=ll>=1e-8;pieces=np.maximum(1,np.ceil(abs(np.diff(hh))/(min(.03,h0*.05)*.25))) if hh is not None else np.ones(len(ll));return (int(np.sum((ll>0)&(ll<.005))),int(np.sum(ll>0)),int(pieces[valid].sum()),float(np.min(ll[ll>0],initial=np.inf)),float(np.min((ll/pieces)[ll>0],initial=np.inf)))
            before=stats(length,h);idx=compact_indices(p,src,n,h,e,s,h0,lengths=length,scales=v);orig_n=len(p)
            p,src,n=p[idx],src[idx],n[idx];h=None if h is None else h[idx];e,b,sl=[np.add.reduceat(a,idx[:-1]) for a in (e,b,sl)]
            loc=localize_micro_intervals(p,src,n,h,e,b,sl,s,h0)
            if loc:
                keep,anchors,e,b,sl,records=loc;p=p.copy();src=src.copy()
                for a,b,c in anchors:p[a]=p[b]=p[c];src[a]=src[b]=src[c]
                p,h=p[keep],h[keep];result['localized_transitions']+=len(records)
            after=stats(np.linalg.norm(np.diff(p,axis=0),axis=1),h)
            result['contours']+=1;result['removed_vertices']+=orig_n-len(p)
            for name,val in zip(('short','edges','pieces'),before):result['before_'+name]+=val
            for name,val in zip(('short','edges','pieces'),after):result['after_'+name]+=val
            result['min_after']=min(result['min_after'],after[3]);result['min_piece_after']=min(result['min_piece_after'],after[4]);rows.append((i,m['layer'],*before,*after))
    result['geometry_scan_seconds']=time.perf_counter()-start;result['recorded_failures']=[r for r in rows if r[0] in (9,84)];result['worst_remaining']=sorted(rows,key=lambda r:r[-1])[:10];print(json.dumps(result,indent=2))
if __name__=='__main__':main()
