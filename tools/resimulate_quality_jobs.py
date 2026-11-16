"""Resolution checks of actual saved jobs; never re-slice or substitute targets."""
from pathlib import Path
import gzip
import hashlib
import json
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='artifacts/quality_98/resimulated')
    parser.add_argument('--bead-model',default='nominal_height',choices=['nominal_height','legacy']);args=parser.parse_args()
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.audit import json_value
    from sn_slicer.export import load_program
    from sn_slicer.geometry import load_document
    from sn_slicer.simulation import simulate_program
    from sn_slicer.native_formats import JOB_SUFFIXES
    jobs=[('cube',ROOT/'artifacts/quality_98/optimized/cube/program.ffjob',(.16,.1,.08))]
    history=(ROOT/'artifacts/hybrid_validation/summary/report.md').read_text(encoding='utf-8')
    for value in dict.fromkeys(re.findall(r'\[Printer program\]\(<([^>]+)>\)',history)):
        path=Path(value)
        name=path.name.split('-2026')[0]
        if path.suffix.lower() in JOB_SUFFIXES and path.exists():jobs.append(('hybrid-'+name,path,(.1,)))
    output=ROOT/args.output;output.mkdir(exist_ok=True)
    for case,path,pitches in jobs:
        for pitch in pitches:
            folder=output/(case+'--'+path.stem.split('-')[-1]+f'--p{pitch:.2f}')
            if (folder/'result.json').exists():raise FileExistsError('Preserve earlier measurements; choose a new output folder')
            folder.mkdir(exist_ok=True)
            started=time.perf_counter()
            report={'case':case,'program':str(path),'attempt_kind':'independent resimulation of saved complete job',
                    'threshold':.98,'simulation_revision':ALGORITHM_REVISION,
                    'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                    'requested_pitch_mm':pitch,'complete':False,'meets_98_percent':False}
            try:
                program=load_program(path)
                if not program.complete:raise ValueError('Historical program is incomplete')
                model=ROOT/'examples'/('cube.stl' if case=='cube' else 'hybrid_validation/'+case.removeprefix('hybrid-')+'.stl')
                document=load_document(model)
                if program.source_sha256!=document.digest:raise ValueError('Saved job and reference source hashes differ')
                report.update(model=str(model),source_sha256=document.digest,
                    program_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    run_status='complete',complete=True,settings=program.settings,machine=program.machine,
                    instructions=len(program.instructions),extrusions=sum(i.kind=='extrude' for i in program.instructions),
                    algorithm_revision=program.stats.get('algorithm_revision','historical; see saved program'),
                    simulation_input='Saved joints, time and extrusion; planned points and normals are not simulation inputs')
                def checkpoint():
                    if time.perf_counter()-started>300:raise TimeoutError('Resolution study exceeded 300 seconds')
                result=simulate_program(program,document.mesh,pitch,checkpoint=checkpoint,bead_model=args.bead_model)
                report.update(simulation=result.metrics,simulation_status='complete',
                              simulation_seconds=time.perf_counter()-started)
                destination=folder/'reconstructed.stl.gz'
                with gzip.open(destination,'wb',compresslevel=3) as out:out.write(result.mesh.export(file_type='stl'))
                report.update(reconstruction=str(destination),reconstruction_triangles=len(result.mesh.faces),
                              meets_98_percent=result.metrics['similarity']>=.98)
            except Exception as exc:
                report.update(simulation_status='simulation failed',failure={'code':getattr(exc,'code',type(exc).__name__),'message':str(exc)})
            report['total_seconds']=time.perf_counter()-started
            (folder/'result.json').write_text(json.dumps(json_value(report),indent=2,allow_nan=False),encoding='utf-8')
            print(folder.name,report.get('simulation',{}).get('similarity'),report.get('failure'),flush=True)


if __name__=='__main__':main()
