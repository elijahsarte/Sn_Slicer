"""Recorded two-branch geometry timeout following the live-visualization change.

The original Windows keys and full archive hashes are retained in recorded.json.
The compact first-path excerpts use local keys over representative mesh inputs:
Windows dependency versions and exact decomposed substrate arrays are unavailable.
This exercises the real historical selector without pretending to reconstruct
those Windows fingerprints or to validate the complete branch geometry anew.
"""
import json
from pathlib import Path
from types import SimpleNamespace
import shutil
import numpy as np
import trimesh
import pytest
from sn_slicer.config import Settings
from sn_slicer.prepared_cache import PreparedCache
from sn_slicer.historical_preparation import recover_historical_geometry
from sn_slicer.layer_schedule import atomic_chunk_schedule

F=Path(__file__).parent/'fixtures/geometry_vis_v206_diagnostics'


def test_recorded_both_failed_workers_recover_verified_geometry(tmp_path):
    d=json.loads((F/'recorded.json').read_text()); old,new=d['prior'],d['failed']
    assert old['model_npz_sha256']==new['model_npz_sha256']
    assert old['source_sha256']==new['source_sha256']
    assert old['chunks']==new['chunks']
    assert {k for k,v in old['settings'].items() if new['settings'][k]!=v}=={'visual_enabled'}
    assert old['settings']['visual_enabled'] and not new['settings']['visual_enabled']
    failed={e['data']['chunk'] for e in new['events'] if e['stage']=='parallel_chunk_failed' and e['data']['code']=='FIELD_SEARCH_TIME_LIMIT'}
    assert failed==set(old['index'])=={'chunk-002','chunk-003'}
    assert new['empty_archives']=={c:22 for c in failed}
    assert old['counts']=={'chunk-002':6460,'chunk-003':6465}
    p=tmp_path/old['run']; n=tmp_path/new['run']; current=tmp_path/'20261211T190000-12345678'
    for a in (p,n,current):(a/'prepared').mkdir(parents=True)
    s=Settings.model_validate(old['settings']); t=Settings.model_validate(new['settings'])
    previous=PreparedCache(s,p,index_name='prepared-parallel-cache.json'); latest=PreparedCache(t,n,index_name='prepared-parallel-cache.json')
    chunks=[]
    for row in old['chunks']:
        if row['id'] not in failed:continue
        c=SimpleNamespace(id=row['id'],mesh=trimesh.creation.box(),substrate=trimesh.creation.box(),
            support_points=np.empty((0,3)),to_part=np.array(row['to_part']),skin_context=None,parent=row['parent'],
            internal_bottom=False,internal_top=False,layer_offset=0,classification={'field':True},homogeneity=[])
        chunks.append(c);target=p/'prepared'/old['index'][c.id]['file'];shutil.copyfile(F/(c.id+'-excerpt.snpaths'),target);previous.record(c,target)
        # Actual failed worker output is an empty zip; must not win selection.
        from zipfile import ZipFile
        empty=n/'prepared'/target.name
        with ZipFile(empty,'w'):pass
        latest.record(c,empty)
        assert previous.key(c)!=latest.key(c)
    events=[];audit=SimpleNamespace(directory=current,checkpoint=lambda:None,emit=lambda stage,msg,**kw:events.append((stage,kw)))
    recovered,_=recover_historical_geometry(chunks,t,audit)
    assert set(recovered)==failed
    for c in chunks:
        assert recovered[c.id].read_bytes()==(p/'prepared'/recovered[c.id].name).read_bytes()
        assert json.loads((current/'prepared-parallel-cache.json').read_text())[c.id]['key']==latest.key(c)
    assert len(events)==2 and all(e[1]['data']['visualization_only_key_match'] for e in events)
    assert atomic_chunk_schedule(True,False,recovered)
