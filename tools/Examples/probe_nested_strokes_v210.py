"""Replay two generated straight wall contours as isolated ordered strokes.

This diagnostic never exports a job or replaces a production schedule. The
source is an indexed journal from a fresh slice, with both material prefixes.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from sn_slicer.audit import Audit, PlanningError
from sn_slicer.conventional import PathSegment
from sn_slicer.deposition_recovery import EdgeTrial, seam_overlap
from sn_slicer.field import MappedPath
from sn_slicer.math3d import transform_points
from sn_slicer.planner import Planner
from sn_slicer.recovery import load_saved_slice


def strokes(state, matrix, contour):
    if (state['role'] != 'wall' or state['field_active'] or state['curve'] is not None
            or any(state[k] is not None for k in ('widths','extrusion','thickness_scales'))
            or np.any(state['strategies'])):
        raise ValueError('Need undirected, unprofiled straight walls')
    source = np.asarray(state['source_points'])
    points = np.asarray(state['points'])
    normals = np.asarray(state['normals']) @ matrix[:3,:3]
    scales = np.asarray(state['scales'])
    if not (np.allclose(source[0],source[-1]) and np.allclose(transform_points(matrix,source),points)
            and np.array_equal(state['ends'],np.arange(1,len(points)))):
        raise ValueError('Need a closed mapped wall without markers')
    for i in range(len(points)-1):
        pair = slice(i,i+2)
        path = PathSegment(source[pair],state['layer'],'wall',state['thickness'],thickness=state['thickness'])
        values = MappedPath(source[pair],normals[pair],scales[pair],source[pair])
        yield (contour,i),points[pair].mean(axis=0),path,values,state['amounts'][i]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path)
    parser.add_argument('--boundary',type=int,required=True)
    parser.add_argument('--axis',type=int,choices=[0,1,2],default=1)
    parser.add_argument('--reverse',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    saved=load_saved_slice(args.session)
    last=saved.retry()
    first=saved.at(args.boundary)
    if first.verification_prefix is not None or not first.material_pages or first.checkpoint['edge_position']!=0:
        raise ValueError('Need exact first edge checkpoint')
    chunk_id=first.checkpoint['chunk']
    if last.checkpoint['chunk']!=chunk_id or first.path_state['layer']!=last.path_state['layer']:
        raise ValueError('Different layer or chunk')
    matrix=np.asarray(saved.terminal_result['data']['context']['chunk_frame'])
    chunk=SimpleNamespace(id=chunk_id,to_part=matrix,substrate=None)
    paths=[]
    for r in (first,last):
        paths.extend(strokes(r.path_state,matrix,r.checkpoint['contour']))
    paths.sort(key=lambda row: row[1][args.axis],reverse=args.reverse)
    print('order',[row[0] for row in paths],flush=True)
    audit=Audit(saved.settings,directory=args.output)
    try:
        owner=Planner(saved.document,saved.machine,saved.settings,audit,saved.component_meshes)
        owner._restore_prefix(first)
        owner._context['chunk']=chunk_id
        owner._path_support=owner.support.frozen()
        trial=EdgeTrial(owner)
        p=trial.planner
        p._in_edge_recovery=False
        p._context=dict(owner._context)
        p._resume_path_boundary=None
        spans={}
        for key,center,path,values,expected in paths:
            start=len(p.support.beads)
            before=len(p.plan.instructions)
            try:
                with p.audit.deadline(45,operation='nested_stroke_probe'):
                    ok=p._plan_path_impl(chunk,path,values,np.pi*(p.machine.filament_diameter/2)**2,key[0])
            except PlanningError as exc:
                print('declined',key,exc.code,exc.details,flush=True)
                return
            actual=sum(c.extrusion for c in p.plan.instructions[before:] if c.kind=='extrude')
            if not ok or len(p.support.beads)<=start or not np.isfinite(actual) or abs(actual-expected)>expected*.05+1e-12:
                raise ValueError('Incomplete stroke or volume mismatch')
            if not p.world.check_pose(p.kinematics.forward(p.q),p.current_point).clear:
                print('exit obstructed',key,flush=True)
                return
            spans[key]=(p.support.beads[start],p.support.beads[-1])
            print('stroke',key,'center',center,'filament',actual,flush=True)
        # Preserve exact endpoint prisms even if the sufficient seam
        # test declines. These are private proposals, never a printable job.
        payload = {}
        for (contour,i),(begin,end) in spans.items():
            for name,bead in (('begin',begin),('end',end)):
                for part,value in zip(('center','axes','half'),bead):
                    payload[f'{contour}_{i}_{name}_{part}'] = value
        np.savez_compressed(audit.directory/'private_endpoints.npz',**payload)
        declined = False
        for (contour,i),(begin,end) in spans.items():
            following=spans.get((contour,i+1),spans[contour,0])[0]
            if not seam_overlap(end,following):
                print('uncertified seam',contour,i,flush=True)
                declined = True
        if not declined:
            print('all strokes and seams checked in private suffix')
    finally:
        audit.close()


if __name__=='__main__':
    main()
