"""Extract .106 run evidence, without modifying the journals or inventing a prefix."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from sn_slicer.snapshot import StateReader
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import transform_points

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('runs',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    for name,run in [('stress03','20261126T055044-4472057e'),('stress04','20261126T055051-74b0f60b')]:
        root=a.runs/run;f=json.loads((root/'failure.json').read_text());(a.output/(name+'_failure_v108.json')).write_text(json.dumps({'run':run,'algorithm_revision':'2026-11-26.106','failure':f},indent=2),encoding='utf8')
    r=StateReader((a.runs/'20261126T055051-74b0f60b'/'session.snlog').resolve());machine=r.state('machine');settings=r.state('settings');pending=r.state('pending_segment');doc=r.state('document');chunks=r.state('chunks');root=chunks[0];current=chunks[1]
    np.savez_compressed(a.output/'stress04_geometry_v108.npz',vertices=doc['vertices'],faces=doc['faces'],root_vertices=root['vertices'],root_faces=root['faces'],current_vertices=current['vertices'],current_faces=current['faces'],root_frame=root['frame'],current_frame=current['frame'])
    commands=list(r.instructions());beads={};last=None
    for seq, in r.db.execute("select e.sequence from event_records e join event_types t on e.type_id=t.id where t.stage in ('resume_checkpoint','resume_edge_checkpoint') order by e.sequence"):
        data=r.event_data(seq)[1];beads.update({int(i):(float(h),float(w)) for i,h,w in data.get('beads',[])});last=data
    kin=Kinematics(Machine.model_validate(machine));cfg=Settings.model_validate(settings)
    # Use exact production sampling policy, including the joint sampling floor.
    spacing=min(cfg.line_width,cfg.layer_height)/2
    from sn_slicer.math3d import PATH_POSITION_EPSILON
    missing=[];previous_q=kin.home.copy();pose=kin.forward(previous_q);previous_p=transform_points(np.linalg.inv(pose.frames[kin.machine.bed]),pose.tip)
    for i,c in enumerate(commands):
        q=np.asarray(c['joints']);point=np.asarray(c['point'])
        if c['kind']=='extrude' and i not in beads:
            resolution=np.where(kin.rotary,min(2.,cfg.collision_step_deg),spacing);count=max(5,int(np.ceil(np.max(abs(q-previous_q)/resolution)))+1,int(np.ceil(np.linalg.norm(point-previous_p)/spacing))+1);points,_=kin.part_poses(previous_q+np.linspace(0.,1.,count)[:,None]*(q-previous_q));length=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum());assert length>PATH_POSITION_EPSILON
            height=c['bead_height'];beads[i]=(height,c['extrusion']*np.pi*(kin.machine.filament_diameter/2)**2/(length*height));missing.append(i)
        previous_q,previous_p=q,point
    assert len(commands)==pending['instruction_count']
    payload={'run':r.run_id,'machine':machine,'settings':settings,'pending':pending,'source':doc['source'],'source_sha256':doc['sha256'],'commands':commands,'beads':beads,'widths_reconstructed':missing,'recorded_regions':r.state('homogeneity/chunk-001'),'last_checkpoint':{k:last[k] for k in ('instructions','fallbacks')}}
    with gzip.open(a.output/'stress04_edge_v108.json.gz','wt',encoding='utf8') as out:json.dump(payload,out,separators=(',',':'))
    r.close();kin.close_numeric_workers();print('Extracted',len(commands),'commands',len(beads),'bead widths;',len(missing),'widths reconstructed')
if __name__=='__main__':main()
