"""Run genuine slicer -> saved commands -> independent material reconstruction.

Each model is an isolated process. Preserve failures and partial material rather
than inventing passing scores. Compact diagnostics are intentional on low disk.
"""
import argparse
from collections import Counter, deque
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def model_list():
    items=[]
    for i in range(1,16):
        items.append((f"stress-{i:02d}", ROOT/"examples/stress_15"/f"{i:02d}.stl"))
    for path in sorted((ROOT/"examples").glob("*.stl")):
        items.append((path.stem, path))
    for path in sorted((ROOT/"examples/hybrid_validation").glob("*.stl")):
        items.append(("hybrid-"+path.stem, path))
    return items


def atomic_json(path, value):
    from sn_slicer.audit import json_value
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(json_value(value),indent=2,allow_nan=False),encoding="utf-8")
    for attempt in range(5):
        try:temp.replace(path);break
        except PermissionError:
            if attempt==4:raise
            time.sleep(.02)


def select_engine(snapshot, required=False):
    """Load the requested frozen source, including pre-rename snapshots.

    The benchmark is serial within each isolated model process. Historical
    modules use relative imports, so they can be loaded under the current
    namespace without editing their source or invalidating recorded hashes.
    Their native worker still resolves its original package via PYTHONPATH.
    """
    snapshot=snapshot.resolve()
    if any(p.casefold()=='old' for p in snapshot.parts):raise ValueError('Old is excluded')
    if snapshot.exists() and any(name=='sn_slicer' or name.startswith('sn_slicer.') for name in sys.modules):
        raise RuntimeError('Select a frozen engine before importing slicer modules; start a fresh worker')
    if (snapshot/'sn_slicer').is_dir():
        sys.path.insert(0,str(snapshot));return False
    legacy=snapshot/'fieldforge'
    if legacy.is_dir():
        import importlib.util
        sys.path.insert(0,str(snapshot))
        spec=importlib.util.spec_from_file_location('sn_slicer',legacy/'__init__.py',
                                                   submodule_search_locations=[str(legacy)])
        module=importlib.util.module_from_spec(spec);sys.modules['sn_slicer']=module
        spec.loader.exec_module(module)
        return True
    if required or snapshot.exists():
        raise FileNotFoundError(f'No slicer package in requested engine snapshot: {snapshot}')
    return False


def worker(args):
    import faulthandler
    faulthandler.enable(all_threads=True)
    snapshot=Path(args.engine) if args.engine else Path(args.output)/'engine'
    legacy_engine=select_engine(snapshot,required=bool(args.engine))
    import numpy as np
    from scipy.spatial.distance import jaccard
    from sn_slicer.audit import Audit, PlanningError, json_value
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.config import Settings,load_machine
    from sn_slicer.export import decode_program,job_dict,load_program,save_replay
    from sn_slicer.geometry import load_document
    from sn_slicer.planner import Planner
    from sn_slicer.simulation import simulate_program

    folder=Path(args.output)/args.case;folder.mkdir(parents=True,exist_ok=True)
    job_path=folder/('program.ffjob' if legacy_engine else 'program.snjob')
    report={"case":args.case,"model":args.model,"threshold":.98,"algorithm_revision":ALGORITHM_REVISION,
            "run_status":"started","started_utc":time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            "metric":"volumetric IoU = 1 - scipy.spatial.distance.jaccard",
            "full_state_logging":False,"reason":"compact test diagnostics and saved commands; limited disk space"}
    counts=Counter();recent=deque(maxlen=25);start=time.perf_counter();phase="slice"
    phase_start=start;planner=None;audit=None;last_status=0.;last_space_check=0.
    def status(**values):
        nonlocal last_status
        now=time.perf_counter()
        if now-last_status<1.:return
        last_status=now
        try:atomic_json(folder/"progress.json",{**values,"phase":phase,"elapsed_seconds":now-start})
        except PermissionError:pass  # A transient Windows reader must not abort a simulation.
    def checkpoint():
        nonlocal last_space_check
        limit=args.seconds if phase=="slice" else args.sim_seconds
        if time.perf_counter()-phase_start>limit:
            raise PlanningError("BENCHMARK_TIME_LIMIT",f"The {phase} phase reached its benchmark time budget",phase=phase,seconds=limit)
        now=time.perf_counter()
        if now-last_space_check>1.:
            last_space_check=now
            if shutil.disk_usage(folder).free<20_000_000:
                raise PlanningError("BENCHMARK_STORAGE_LIMIT","Less than 20 MB remains on the benchmark output drive")
    def callback(event):
        counts[event['stage']]+=1
        if event['level'] in ('WARNING','ERROR') or event['stage'] in ('instruction','strategy','chunks','machine','rotation_field','deformation'):
            summary={k:event[k] for k in ('sequence','stage','message','context')}
            if event['stage']=='instruction':summary['index']=event['data']['index']
            elif event.get('data') is not None:
                text=json.dumps(json_value(event['data']))
                summary['data']=json.loads(text) if len(text)<2500 else text[:2500]
            recent.append(summary)
            if event['stage']!='instruction' or event['data']['index']%250==0:
                status(stage=event['stage'],message=event['message'],instructions=len(planner.plan.instructions) if planner else 0)
    class CompactAudit(Audit):
        def emit(self,stage,message,**kwargs):
            kwargs.pop('visual',None)
            event=super().emit(stage,message,**kwargs)
            if args.recoverable and stage=='instruction':
                with self._lock:self._file.write(json.dumps(event,separators=(',',':'))+'\n')
            return event
        def checkpoint(self):
            super().checkpoint();checkpoint()

    try:
        profile=Path(args.profile) if args.profile else ROOT/'profiles/compact_head_demo.json'
        machine=load_machine(profile)
        settings=Settings(layer_height=args.layer_height,line_width=args.line_width,walls=3,infill=1.,solid_layers=3,
                          chord_tolerance=.025,segment_length=1.2,record_state=False,
                          record_replay=False,visual_enabled=False,state_solver_iterations=False,
                          log_level="WARNING",log_math=False,log_solver_iterations=False,
                          output_directory=str(folder),max_chunk_depth=3)
        settings.segment_time_limit=args.segment_seconds;settings.arrival_time_limit=args.segment_seconds
        settings.field_meshing_time_limit=args.meshing_seconds
        settings.max_chunk_depth=args.chunk_depth
        if args.field_max_cells:settings.field_max_cells=args.field_max_cells
        if args.preflight:
            if 'geometry_preflight' not in Settings.model_fields:raise ValueError('This frozen engine does not support geometry preflight')
            settings.geometry_preflight=True
        if args.no_chunking:settings.chunking=False
        if args.adaptive_gap_fill:
            if 'adaptive_gap_fill' not in Settings.model_fields:raise ValueError('This frozen engine has no adaptive gap pass')
            settings.adaptive_gap_fill=True
        if args.recoverable:settings.record_replay=True
        saved=None
        if args.resume:
            from sn_slicer.recovery import load_saved_slice
            saved=load_saved_slice(args.resume);machine=saved.machine;settings=saved.settings
            settings.output_directory=str(folder)
            settings.segment_time_limit=args.segment_seconds;settings.arrival_time_limit=args.segment_seconds
            settings.field_meshing_time_limit=args.meshing_seconds
            report['resumed_from']=str(Path(args.resume).resolve())
            report['source_replay_instruction_count']=len(saved.instructions)
        report.update(machine_file=str(profile),machine=machine.model_dump(),settings=settings.model_dump(),
                      slice_budget_seconds=args.seconds,simulation_budget_seconds=args.sim_seconds)
        import sn_slicer
        package=Path(sn_slicer.__file__).parent
        if snapshot.exists() and not package.resolve().is_relative_to(snapshot.resolve()):
            raise PlanningError('ENGINE_SNAPSHOT_MISMATCH','The loaded package does not match the requested engine snapshot',
                                requested=str(snapshot),loaded=str(package))
        report['engine_directory']=str(package)
        report['engine_snapshot_verified']=snapshot.exists()
        report['source_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.glob('*.py'))}
        audit=CompactAudit(settings,folder,callback)
        document=saved.document if saved is not None else load_document(args.model,audit=audit)
        report.update(source_sha256=document.digest,source_volume_mm3=float(document.mesh.volume),
                      source_bounds_mm=document.mesh.bounds,source_triangles=len(document.mesh.faces))
        planner=Planner(document,machine,settings,audit,component_meshes=saved.component_meshes if saved is not None else None)
        profiler=None
        if args.cpu_profile:
            import cProfile
            profiler=cProfile.Profile();profiler.enable()
        try:
            planner.run(output=job_path,resume=saved.at() if saved is not None else None)
            report['run_status']='complete'
            report['program']=str(job_path)
        except Exception as exc:
            if not (getattr(exc,'_sn_slicer_logged',False) or getattr(exc,'_fieldforge_logged',False)):audit.failure(exc)
            report.update(run_status='slice_failed',failure={'code':getattr(exc,'code',type(exc).__name__),
                          'message':str(exc),'details':getattr(exc,'details',{}),
                          'context':(audit.in_memory_failure or {}).get('context',{})})
        finally:
            if profiler:
                profiler.disable();profiler.dump_stats(str(folder/'slicing.pstats'))
        report['slice_seconds']=time.perf_counter()-start
        program=planner.plan
        report.update(complete=program.complete,instructions=len(program.instructions),
                      extrusions=sum(i.kind=='extrude' for i in program.instructions),stats=program.stats)
        # Persist commands before any simulation failure. Partial files remain
        # explicitly incomplete and are not exported as printable programs.
        if program.complete:
            program=load_program(job_path)
        else:
            partial=folder/'partial-program.json.gz'
            with gzip.open(partial,'wt',encoding='utf-8',compresslevel=3) as out:
                json.dump(job_dict(program),out,separators=(',',':'),allow_nan=False)
            report['partial_program']=str(partial)
            with gzip.open(partial,'rt',encoding='utf-8') as source:program=decode_program(json.load(source))
        report['simulation_input']='saved joint, time and extrusion commands; planned XYZ/normals are not read by simulator'
        if args.recoverable:
            audit._file.flush()
            replay=folder/('resume.ffreplay' if legacy_engine else 'resume.snreplay')
            save_replay(replay,document,machine,settings,audit.events_path,program)
            report['resume_file']=str(replay)
        if not report['extrusions']:
            report['simulation_status']='empty reconstruction: no extrusion commands'
            report['simulation']={'similarity':1.-float(jaccard([False],[True])),
                'similarity_method':'SciPy Jaccard: empty deposited set vs nonempty reference',
                'partial':True,'coverage':0.,'simulated_material_mm3':0.}
        else:
            phase='simulation';phase_start=time.perf_counter()
            # The same finite comparison pitch is retained on every attempt.
            pitch=args.pitch
            if pitch is None:
                pitch=.16 if float(document.mesh.extents.max())<20 else .3
            report['requested_pitch_mm']=pitch
            try:
                status(stage='simulation',message='Executing saved printer commands')
                result=simulate_program(program,document.mesh,pitch,checkpoint=checkpoint,
                    progress=lambda message,fraction:status(stage='simulation',message=message,fraction=fraction))
                report['simulation']=result.metrics;report['simulation_status']='complete' if program.complete else 'partial program reconstructed'
                # Compressed output saves the actual generated surface, not
                # the reference mask. PLY inside gzip is losslessly retrievable.
                destination=folder/('reconstructed.stl.gz' if program.complete else 'partial-reconstruction.stl.gz')
                with gzip.open(destination,'wb',compresslevel=3) as out:out.write(result.mesh.export(file_type='stl'))
                report['reconstruction']=str(destination)
                report['reconstruction_triangles']=len(result.mesh.faces)
            except Exception as exc:
                report['simulation_status']='simulation failed'
                report['simulation_failure']={'code':getattr(exc,'code',type(exc).__name__),'message':str(exc),'details':getattr(exc,'details',{})}
            report['simulation_seconds']=time.perf_counter()-phase_start
    except Exception as exc:
        report.update(run_status='worker_failed',failure={'code':getattr(exc,'code',type(exc).__name__),
                      'message':str(exc),'details':getattr(exc,'details',{})})
    finally:
        if audit:audit.close()
        score=report.get('simulation',{}).get('similarity')
        report['meets_98_percent']=bool(report.get('complete') and report.get('simulation_status')=='complete' and score is not None and score>=.98)
        report['stage_counts']=dict(counts);report['last_evaluations']=list(recent)
        report['total_seconds']=time.perf_counter()-start
        atomic_json(folder/'result.json',report)
        print(args.case,report['run_status'],report.get('failure',{}).get('code'),score,report['meets_98_percent'],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',action='store_true');parser.add_argument('--model');parser.add_argument('--case')
    parser.add_argument('--output',required=True);parser.add_argument('--profile')
    parser.add_argument('--seconds',type=float,default=90);parser.add_argument('--sim-seconds',type=float,default=120)
    parser.add_argument('--segment-seconds',type=float,default=180)
    parser.add_argument('--meshing-seconds',type=float,default=120)
    parser.add_argument('--chunk-depth',type=int,default=3)
    parser.add_argument('--pitch',type=float);parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--cpu-profile',action='store_true')
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--no-chunking',action='store_true')
    parser.add_argument('--field-max-cells',type=int)
    parser.add_argument('--adaptive-gap-fill',action='store_true')
    parser.add_argument('--recoverable',action='store_true')
    parser.add_argument('--resume');parser.add_argument('--engine')
    parser.add_argument('--layer-height',type=float,default=.3);parser.add_argument('--line-width',type=float,default=.45)
    parser.add_argument('--only',nargs='+');args=parser.parse_args()
    args.output=str(Path(args.output).resolve())
    if args.resume:args.recoverable=True
    if any(p.casefold()=='old' for p in Path(args.output).parts):raise ValueError('Old is excluded')
    if args.worker:return worker(args)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    if not args.profile and not args.resume:
        from sn_slicer.machine_profile import load_active_machine, save_machine_profile
        profile=output/'active-machine.json'
        if not profile.exists():
            machine=load_active_machine()
            if machine is not None:
                save_machine_profile(machine,profile)
        if profile.exists():
            args.profile=str(profile)
    if not args.engine and not (output/'engine').exists():
        # Freeze before dispatch, so subsequent source edits cannot change a
        # queued worker's engine or silently substitute the active package.
        import sn_slicer
        package=Path(sn_slicer.__file__).parent
        destination=output/'engine/sn_slicer';destination.mkdir(parents=True)
        for source in package.glob('*.py'):shutil.copy2(source,destination/source.name)
    todo=[(name,path) for name,path in model_list() if not args.only or name in args.only]
    pending=list(todo);active=[];finished=[]
    import concurrent.futures
    def run(item):
        name,path=item;folder=output/name;folder.mkdir(exist_ok=True)
        command=[sys.executable,__file__,'--worker','--model',str(path),'--case',name,'--output',str(output),
                 '--seconds',str(args.seconds),'--sim-seconds',str(args.sim_seconds)]
        command+=['--segment-seconds',str(args.segment_seconds),'--meshing-seconds',str(args.meshing_seconds),'--chunk-depth',str(args.chunk_depth)]
        if args.profile:command+=['--profile',args.profile]
        if args.pitch is not None:command+=['--pitch',str(args.pitch)]
        if args.cpu_profile:command+=['--cpu-profile']
        if args.preflight:command+=['--preflight']
        if args.no_chunking:command+=['--no-chunking']
        if args.field_max_cells:command+=['--field-max-cells',str(args.field_max_cells)]
        if args.adaptive_gap_fill:command+=['--adaptive-gap-fill']
        if args.recoverable:command+=['--recoverable']
        if args.resume:command+=['--resume',args.resume]
        if args.engine:command+=['--engine',args.engine]
        command+=['--layer-height',str(args.layer_height),'--line-width',str(args.line_width)]
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
        with (folder/'console.txt').open('w',encoding='utf-8') as log:
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,creationflags=flags,cwd=ROOT,env=env)
            try:process.wait(timeout=args.seconds+args.sim_seconds+60)
            except subprocess.TimeoutExpired:
                process.kill();process.wait()
                result={'case':name,'model':str(path),'run_status':'process_timeout','complete':False,
                        'meets_98_percent':False,'failure':{'code':'PROCESS_TIME_LIMIT','message':'Native computation exceeded the hard process budget'}}
                atomic_json(folder/'result.json',result)
        if not (folder/'result.json').exists():
            atomic_json(folder/'result.json',{'case':name,'model':str(path),'run_status':'process_failed',
                        'complete':False,'meets_98_percent':False,'failure':{'code':'PROCESS_EXIT','message':f'Worker exited {process.returncode}'}})
        result=json.loads((folder/'result.json').read_text(encoding='utf-8'))
        print(name,result['run_status'],result.get('failure',{}).get('code'),result.get('simulation',{}).get('similarity'),flush=True)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run,item):item[0] for item in todo}
        for future in concurrent.futures.as_completed(futures):
            finished.append(future.result())
            atomic_json(output/'results.json',{'threshold':.98,'requested_models':[name for name,_ in todo],
                        'results':sorted(finished,key=lambda r:r['case'])})
    print('FINISHED',len(finished),'models; passes',sum(r['meets_98_percent'] for r in finished),flush=True)


if __name__=='__main__':main()
