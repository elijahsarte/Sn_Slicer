import numpy as np
import trimesh

from sn_slicer.audit import Audit
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings
from sn_slicer.core_staging import stage_supported_cores
from sn_slicer.conventional import conventional_paths
from sn_slicer.math3d import frame
from sn_slicer.preparation import certify_chunks
from sn_slicer.solid_boolean import boolean


def test_supported_core_releases_branches_before_continuing(tmp_path):
    settings=Settings(layer_height=.5,line_width=.4,record_state=False)
    root=trimesh.creation.box([4,4,12]);root.apply_translation([0,0,6])
    chunks=[Chunk('root',root,np.eye(4))]
    parts=[root]
    for name,z in [('low',3),('high',7)]:
        part=trimesh.creation.box([4,2,2]);part.apply_translation([4,0,z]);parts.append(part)
        matrix=frame([2,0,z],[1,0,0]);local=part.copy();local.apply_transform(np.linalg.inv(matrix))
        support=local.vertices[np.abs(local.vertices[:,2])<1e-8]
        chunks.append(Chunk(name,local,matrix,'root',support))
    audit=Audit(settings,tmp_path)
    try:
        result=stage_supported_cores(chunks,settings,audit)
        assert len(result)==5
        assert [c.source_id for c in result]==['root','low','root','high','root']
        assert [result[i].mesh.extents[2] for i in (0,2,4)]==[4,4,4]
        assert result[2].after==(result[1].id,)
        assert result[4].after==(result[3].id,)
        assert result[2].parent==result[0].id
        assert result[2].internal_bottom and result[2].internal_top
        assert result[2].layer_offset==8
        assert sum(c.mesh.volume for c in result)==224
        certificate=certify_chunks(result,boolean(parts,'union'),settings,audit)
        assert all(c['eligible'] for c in certificate['chunks'])
        assert result[1].id in certificate['chunks'][2]['prerequisites']
        assert result[1].id in certificate['chunks'][4]['prerequisites']
    finally:audit.close()


def test_internal_core_cut_preserves_skin_and_global_infill_parity(tmp_path):
    settings=Settings(layer_height=.5,line_width=.4,walls=1,hollow=False,infill=.2,solid_layers=2,fast_slicing=False,record_state=False)
    full=trimesh.creation.box([6,6,10]);full.apply_translation([0,0,1.5])
    stage=trimesh.creation.box([6,6,2]);stage.apply_translation([0,0,1])
    audit=Audit(settings,tmp_path)
    try:
        paths=list(conventional_paths(stage,settings,audit,centered_sections=True,
                                     internal_bottom=True,internal_top=True,layer_offset=3,skin_context=full))
        assert not any(p.role=='solid' for p in paths)
        first=next(p for p in paths if p.layer==0 and p.role=='infill')
        assert np.ptp(first.points[:,0])<1e-8
        assert np.ptp(first.points[:,1])>1
    finally:audit.close()
