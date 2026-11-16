"""Render an actual saved slice from the terminal, without desktop automation.

python -B tools/render_slice_run.py path/to/session.snlog --output preview.png
Use --instruction to inspect a prefix and --segments to bound render memory.
"""
from pathlib import Path
import argparse
import json
import sys
from collections import deque

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sn_slicer.geometry import allowed_path
from sn_slicer.snapshot import StateReader


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',help='A session.snlog file or its run directory')
    parser.add_argument('--output',required=True)
    parser.add_argument('--instruction',type=int,default=None,help='Number of commands in the displayed prefix')
    parser.add_argument('--segments',type=int,default=20000)
    args=parser.parse_args()
    source=allowed_path(args.run)
    if source.is_dir():source=source/'session.snlog'
    output=allowed_path(args.output)
    if args.instruction is not None and args.instruction<0:parser.error('instruction must be nonnegative')
    if not 1<=args.segments<=200000:parser.error('segments must be between 1 and 200000')
    reader=StateReader(source,recover=True)
    spans=deque(maxlen=args.segments)
    bead_dimensions={}
    try:
        document=reader.state('document');settings=reader.state('settings')
        result=reader.state('result',{})
        total=reader.db.execute('SELECT count(*) FROM instructions').fetchone()[0]
        count=min(total,args.instruction) if args.instruction is not None else total
        previous=None
        for index,command in enumerate(reader.instructions()):
            if index>=count:break
            point=np.asarray(command['point'])
            if previous is not None and command['kind']=='extrude' and np.linalg.norm(point-previous)>1e-7:
                spans.append((index,command['mode'],previous,point,command['normal'],command.get('role','wall')))
            previous=point
        first=spans[0][0] if spans else count
        for seq, in reader.db.execute("SELECT sequence FROM events WHERE stage='resume_checkpoint' ORDER BY sequence"):
            data=reader.event(seq)['data']
            for index,height,width in data.get('beads',[]):
                if first<=index<count:bead_dimensions[index]=(height,width)
    finally:
        reader.close()
    # Reading ends before rendering, so an active writer is never held behind
    # a SQLite read transaction while OpenGL builds its scene.
    import pyvista as pv
    from sn_slicer.rendering import bead_mesh
    plotter=pv.Plotter(off_screen=True,window_size=(1400,1000))
    plotter.set_background('#f5f7fb')
    mesh=pv.PolyData(np.asarray(document['vertices']),
                     np.c_[np.full(len(document['faces']),3),document['faces']].ravel())
    plotter.add_mesh(mesh,color='#647b86',opacity=.15)
    colors={'conventional':'#15966c','rotary':'#d47812','planar_fallback':'#c13d57','transition':'#477da3'}
    for mode,color in colors.items():
        selected=[s for s in spans if s[1]==mode]
        if not selected:continue
        edges=np.array([[s[2],s[3]] for s in selected]).reshape(-1,3)
        normals=np.array([s[4] for s in selected])
        dimensions=np.array([bead_dimensions.get(s[0],(settings['layer_height'],settings['line_width'])) for s in selected])
        plotter.add_mesh(bead_mesh(edges,normals,dimensions[:,1],dimensions[:,0]),color=color)
    plotter.add_axes();plotter.view_isometric();plotter.reset_camera()
    status=result.get('stage','running / paused')
    marker=source.parent/'terminal-session.json'
    if not result and marker.is_file():
        from sn_slicer.terminal_recovery import process_stamp
        record=json.loads(marker.read_text(encoding='utf-8'))
        if record.get('status')=='interrupted' or (record.get('status')=='active' and process_stamp(record.get('pid',0)) is None):
            status='interrupted; incomplete slice'
    plotter.add_text(f"{Path(document['source']).name} | {count:,}/{total:,} commands | {status}",font_size=12,color='black')
    output.parent.mkdir(parents=True,exist_ok=True)
    plotter.screenshot(str(output));plotter.close()
    summary={'source':str(source),'image':str(output),'instructions':count,'available_instructions':total,
             'visible_deposition_segments':len(spans),'status':status,
             'saved_bead_dimensions':len(bead_dimensions),
             'nominal_dimension_fallback_segments':sum(s[0] not in bead_dimensions for s in spans),
             'nominal_width_mm':settings['line_width'],'nominal_height_mm':settings['layer_height']}
    output.with_suffix('.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
