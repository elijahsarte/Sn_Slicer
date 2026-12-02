"""Recorded contour 36, production path planner with full prior command/material prefix.
Native meshing is not needed once the source contour has already been prepared.
The native spatial index is used by default; optional independent exhaustive index
is for localized tests in environments without the native geometry libraries.
"""
import gzip,json,sys,subprocess,importlib.util,types
from pathlib import Path
from types import SimpleNamespace
if __name__=="__main__":sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pytest
from sn_slicer.config import Machine,Settings
from sn_slicer.audit import Audit
from sn_slicer.geometry import Document
from sn_slicer.support import bead_extent
from test_stress04_arrival_v106 import F,inputs

FIX=Path(__file__).parent/'fixtures'

class ExactIndex:
    def __init__(self):self.lo=np.empty((0,3));self.hi=np.empty((0,3))
    def insert(self,i,box):
        assert i==len(self.lo);self.lo=np.vstack((self.lo,box[:3]));self.hi=np.vstack((self.hi,box[3:]))
    def intersection(self,box):return iter(np.flatnonzero(np.all((self.lo<=box[3:])&(self.hi>=box[:3]),axis=1)))
    def close(self):pass

def test_recorded_contour36_production_path_continues(tmp_path,monkeypatch):
    pytest.importorskip('manifold3d');pytest.importorskip('rtree')
    run_path(tmp_path,monkeypatch)

def test_recorded_contour36_production_path_with_independent_index(tmp_path):
    # Run in a child test interpreter, never install a substitute into the
    # application or into the shared pytest process. No native meshing is
    # permitted in this prepared-contour-only check.
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(tmp_path)],cwd=FIX.parents[2],capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+result.stderr
    assert "COMPLETED_CONTOUR" in result.stdout

def run_path(tmp_path,monkeypatch=None,exhaustive=False):
    import trimesh
    import sn_slicer.support as support_module
    from sn_slicer.planner import Planner,Instruction
    if exhaustive:
        support_module._new_spatial_index=ExactIndex
        trimesh.proximity.closest_point=trimesh.proximity.closest_point_naive
    with np.load(FIX/'stress04_arrival_scene_v107.npz') as a:
        mesh=trimesh.Trimesh(a['vertices'],a['faces'],process=False)
        parent=trimesh.Trimesh(a['parent_vertices'],a['parent_faces'],process=False)
    frame=np.asarray(F['failure']['context']['chunk_frame']);parent.apply_transform(np.linalg.inv(frame))
    with gzip.open(FIX/'stress04_arrival_commands_v107.json.gz','rt') as f:history=json.load(f)
    machine=Machine.model_validate(F['machine']);settings=Settings.model_validate(F['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_steps':False,'performance_profiling':False})
    audit=Audit(settings,tmp_path)
    p=Planner(Document(mesh,history['source'],history['source_sha256'],np.zeros(3)),machine,settings,audit)
    try:
        p.plan.instructions=[Instruction(**c) for c in history['commands']]
        assert len(p.plan.instructions)==21357
        p.q=np.asarray(p.plan.instructions[-1].joints);p.current_point=np.asarray(p.plan.instructions[-1].point);p._context={'chunk':'chunk-003','layer':5,'role':'wall'}
        with np.load(FIX/'stress04_arrival_prefix_v106.npz') as a:
            s,r,c,axes,h=(a[n] for n in ('sphere_centers','sphere_radii','centers','axes','halves'))
        p.world.centers.extend(s);p.world.radii.extend(r);p.world._include_material(s,r);p.world._index_pending()
        p.support.beads.extend(zip(c,axes,h));ext=bead_extent(axes,h)
        if exhaustive:p.support.index.lo=c-ext;p.support.index.hi=c+ext
        else:
            p.support.index.close();p.support.index=support_module._new_spatial_index((i,tuple(lo)+tuple(hi),None) for i,(lo,hi) in enumerate(zip(c-ext,c+ext)))
        p.world.register_material_geometry(p.support)
        path,mapped=inputs();chunk=SimpleNamespace(id='chunk-003',to_part=frame,substrate=parent)
        result=p._plan_path(chunk,path,mapped,np.pi*(machine.filament_diameter/2)**2,36)
        new=p.plan.instructions[21357:];assert result
        extrusion=[x for x in new if x.kind=="extrude"]
        assert len(extrusion)>=2 and all(x.extrusion>0 for x in extrusion)
        area=np.pi*(machine.filament_diameter/2)**2
        expected=np.sum(np.linalg.norm(np.diff(path.points,axis=0),axis=1)*path.widths*path.thickness*(mapped.volume_scales[:-1]+mapped.volume_scales[1:])*.5)/area
        print("VOLUME_CHECK", sum(x.extrusion for x in extrusion), expected, 100*(sum(x.extrusion for x in extrusion)/expected-1),flush=True)
        from sn_slicer.math3d import transform_points
        assert np.linalg.norm(np.asarray(extrusion[-1].point)-transform_points(frame,mapped.points[-1]))<=settings.position_tolerance
        print('COMPLETED_CONTOUR',len(new),sum(x.extrusion for x in new if x.kind=='extrude'),flush=True)
        return result
    finally:
        print('NEW_COMMANDS',[(x.kind,x.point) for x in p.plan.instructions[21357:]],flush=True)
        p.kinematics.close_numeric_workers();audit.close()

if __name__=="__main__":
    # Test-only import sentinel. If the real path tries to mesh or Boolean-cut
    # anything, it raises rather than inventing geometry or bypassing a check.
    import trimesh
    if importlib.util.find_spec('manifold3d') is None:
        m=types.ModuleType('manifold3d')
        class Unavailable:
            def __init__(self,*a,**k):raise RuntimeError('Native meshing unavailable in prepared-path test')
        m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
    run_path(Path(sys.argv[1]),exhaustive=True)
