"""Reproducible, uninstrumented hotspot timings with exact-output witnesses.

Run from Python. Pass --source to compare two isolated source trees, and
--fixtures to include arbitrary NPZ files containing source triangle patches.
The AABB adapter is independent of the optional R-tree library; it is not a
benchmark of the native R-tree itself. No timings are used as test assertions.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--fixtures',type=Path)
    p.add_argument('--rounds',type=int,default=5);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();sys.path.insert(0,str(args.source.resolve()))
    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation
    from sn_slicer.audit import Audit,json_value
    from sn_slicer.collision import CollisionWorld,box_overlap,signed_shape_distance
    from sn_slicer.config import Geometry,Settings,default_machine
    from sn_slicer.export import export_program,gcode,job_dict,save_replay
    from sn_slicer.kinematics import Kinematics
    from sn_slicer.math3d import unit
    from sn_slicer.proximity import surface_contacts
    from sn_slicer.snapshot import StateLog,StateReader,pack_array,unpack_array
    from sn_slicer.algorithm import ALGORITHM_REVISION

    rng=np.random.default_rng(2494); results={}
    def sha(x):return hashlib.sha256(x).hexdigest()
    def jhash(x):return sha(json.dumps(json_value(x),sort_keys=True,allow_nan=False,separators=(',',':')).encode())
    def bench(name,quantity,func,witness=lambda x:x,units='operations'):
        func() # warm caches and imports
        timings=[]; signatures=[]
        for _ in range(args.rounds):
            t=time.perf_counter();output=func();timings.append(time.perf_counter()-t)
            signatures.append(witness(output))
        if any(x!=signatures[0] for x in signatures):raise RuntimeError('Output changed between rounds: '+name)
        results[name]={'quantity':quantity,'units':units,'seconds':timings,'median_s':statistics.median(timings),'minimum_s':min(timings),'signature':signatures[0]}
        print(f'{name}: {statistics.median(timings):.6f}s',flush=True)

    vectors=rng.uniform(-1,1,(30000,3));vectors[:100]*=1e-300;vectors[100:200]*=1e300
    bench('unit_scalar',len(vectors),lambda:np.array([unit(v) for v in vectors]),lambda x:sha(x.tobytes()),'vectors')
    bench('unit_batch',len(vectors),lambda:unit(vectors),lambda x:sha(x.tobytes()),'vectors')
    class AABBAdapter:
        def __init__(self,tri):
            self.triangles=tri;self.faces=np.arange(len(tri));self.triangles_tree=self
            self.bounds=np.array([tri.min(axis=(0,1)),tri.max(axis=(0,1))]);self.low=tri.min(axis=1);self.high=tri.max(axis=1)
        def intersection(self,box):return iter(np.flatnonzero(((self.low<=box[3:])&(self.high>=box[:3])).all(axis=1)))
    if args.fixtures:
        patches=[]
        for path in sorted(args.fixtures.glob('*.npz')):
            with np.load(path,allow_pickle=False) as archive:tri=archive['triangles']
            mesh=AABBAdapter(tri);centers=tri.mean(axis=1);normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.linalg.norm(normal,axis=1)[:,None]
            for t in (.0001,.035,.3):
                samples=np.concatenate([centers+normal*t*k for k in (0.,.25,2.,-2.)]+[tri[:,0]])
                patches.append((mesh,samples,t))
        bench('surface_model_patches',sum(len(x[1]) for x in patches),lambda:np.concatenate([surface_contacts(*x) for x in patches]),lambda x:sha(x.tobytes()),'point queries')
    mesh=AABBAdapter(trimesh.creation.icosphere(subdivisions=3).triangles);tri=mesh.triangles
    p=tri[:900].mean(axis=1);points=np.vstack((p,p*1.03,rng.uniform(-1.1,1.1,(600,3))))
    bench('surface_large_adapter',len(points),lambda:surface_contacts(mesh,points,.025),lambda x:sha(x.tobytes()),'point queries')
    # Dense contact pairs with arbitrary independent orientations and boxes.
    n=6000;axes=Rotation.random(n,random_state=rng).as_matrix();axes2=Rotation.random(n,random_state=rng).as_matrix();a=rng.normal(size=(n,3));b=a+rng.normal(size=(n,3))*3;h=rng.uniform(.1,4,(n,3));h2=rng.uniform(.1,4,(n,3))
    bench('oriented_box_sat',n,lambda:np.array([box_overlap(a[i],axes[i],h[i],b[i],axes2[i],h2[i],.05) for i in range(n)]),lambda x:sha(x.tobytes()),'box pairs')
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    machine=default_machine();tool=next(c for c in machine.components if c.name==machine.tool)
    tool.geometry=Geometry(kind='cone',radius=2.,height=4.,offset=(0.,0.,4.));machine.tcp=(0.,0.,0.);machine.tool_up=(0.,0.,1.)
    for component in machine.components:
        if component.name!=machine.tool:component.collision=False
    with tempfile.TemporaryDirectory() as d:
        path=Path(d);audit=Audit(settings,path)
        try:
            kin=Kinematics(machine);world=CollisionWorld(kin,settings,audit);pose=kin.forward(kin.home)
            bench('collision_empty_pose',3000,lambda:[world.check_pose(pose).clear for _ in range(3000)],jhash,'pose checks')
            material=rng.uniform(-10,10,(5000,3));radii=np.full(len(material),.3)
            world.centers.extend(material);world.radii.extend(radii);world._include_material(material,radii);world._index_pending()
            query_points=np.vstack((rng.uniform(-7,7,(800,3)),rng.uniform(100,150,(800,3))));ups=Rotation.random(len(query_points),random_state=rng).apply([0.,0.,1.])
            bench('axial_collision_mixed',len(query_points),lambda:[world.axisymmetric_tool_material_clear(x,u) for x,u in zip(query_points,ups)],jhash,'material queries')
            points=rng.uniform(-5,5,(10000,3));g=Geometry(kind='cylinder',radius=2.,height=4.)
            bench('cylinder_distances',len(points),lambda:signed_shape_distance(points,g,None),lambda x:sha(x.tobytes()),'distances')
        finally:audit.close()
        # Include both small native arrays and ordinary diagnostic lists.
        payload={'q':np.arange(9,dtype=float),'residual':np.linspace(-.1,.1,18),'frames':{'part':np.eye(4),'tool':np.eye(4)},'score':[0.0,1.0,2.0,3.0], 'point': [0.1,0.2,0.3], 'mode':'conventional','valid':True,'reason':'candidate'}
        bench('diagnostic_value_conversion',10000,lambda:[json_value(payload) for _ in range(10000)],jhash,'records')
        events=2500
        def state_write():
            file=path/'benchmark.snlog';file.unlink(missing_ok=True);w=StateLog(file)
            for i in range(1,events+1):
                w.append({'sequence':i,'elapsed':i*.001,'utc':'2026-11-25T00:00:00+00:00','stage':'ik_candidate','level':'INFO','message':'Evaluate pose','run_id':'benchmark','context':{'chunk':'c','layer':i//100},'math':payload,'data':{'index':i,'score':i*.125}})
            w.close();return file
        def state_witness(file):
            reader=StateReader(file)
            try:
                count=reader.db.execute('SELECT count(*) FROM events').fetchone()[0]
                return {'events':count,'sample_sha256':jhash([reader.event(i) for i in (1,128,256,events)])}
            finally:reader.close()
        bench('full_state_log',events,state_write,state_witness,'events including close')
        results['full_state_log']['file_bytes']=(path/'benchmark.snlog').stat().st_size
        fullsettings=Settings(record_state=True,record_replay=False,visual_enabled=False,log_steps=True,log_level='DEBUG',log_math=True)
        def audit_write():
            a=Audit(fullsettings,path)
            for i in range(events):a.emit('ik_candidate','Evaluate pose',level='DEBUG',data={'point':payload['point'],'score':payload['score'],'iteration':i},math=payload)
            a.close();return a
        def audit_witness(a):
            reader=StateReader(a.state_path)
            try:
                sample=[]
                for i in (2,100,events+1):
                    e=reader.event(i);sample.append({k:e[k] for k in ('stage','level','message','math','data')})
                return {'events':reader.db.execute('SELECT count(*) FROM events').fetchone()[0],'text_lines':sum(1 for _ in a.events_path.open(encoding='utf8')),'sample_sha256':jhash(sample)}
            finally:reader.close()
        bench('audit_full_logging',events,audit_write,audit_witness,'events including close')
        arrays=[rng.normal(size=(180000,3)),np.arange(540000,dtype=np.int32).reshape(-1,3)]
        bench('large_array_compression',sum(x.nbytes for x in arrays),lambda:[pack_array(x) for x in arrays],lambda x:[sha(unpack_array(y).tobytes()) for y in x],'uncompressed bytes')
        results['large_array_compression']['compressed_bytes']=[len(pack_array(x)) for x in arrays]
        machine=default_machine();joints=[a.home for a in machine.axes]
        instructions=[SimpleNamespace(kind='extrude' if i%3 else 'travel',joints=joints,point=[i*.003,-0.,.4],normal=[0.,0.,1.],seconds=.8,extrusion=.1,chunk='c'+str(i//5000),layer=i//500,mode='conventional',role='wall',bead_height=.4) for i in range(30000)]
        plan=SimpleNamespace(instructions=instructions,machine=machine.model_dump(),settings=settings.model_dump(),source='source',source_sha256='digest',complete=True,preview=False,stats={'deposition_support':{'checked':True}})
        bench('job_column_encoding',len(instructions),lambda:job_dict(plan),jhash,'instructions')
        bench('native_job_export',len(instructions),lambda:export_program(plan,path/'benchmark.snjob'),lambda x:sha(x.read_bytes()),'instructions including validation and file write')
        if all(a.letter for a in machine.axes):
            bench('gcode_export',len(instructions),lambda:export_program(plan,path/'benchmark.gcode'),lambda x:sha(x.read_bytes()),'instructions including validation and file write')
        document=SimpleNamespace(mesh=trimesh.creation.icosphere(subdivisions=5),source='source',digest='digest')
        events_path=path/'empty.jsonl';events_path.write_text('',encoding='utf8')
        import zipfile
        def replay_witness(file):
            with zipfile.ZipFile(file) as z:
                import io
                with np.load(io.BytesIO(z.read('model.npz')),allow_pickle=False) as data:
                    return [sha(data[k].tobytes()) for k in ('vertices','faces')]
        bench('replay_mesh_export',len(document.mesh.faces),lambda:save_replay(path/'benchmark.snreplay',document,machine,settings,events_path),replay_witness,'faces')
    meta={'revision':ALGORITHM_REVISION,'python':sys.version.split()[0],'platform':platform.platform(),'rounds':args.rounds,'source':str(args.source.resolve()),'results':results,'threads':{k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')}}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(meta,indent=2),encoding='utf8')

if __name__=='__main__':main()
