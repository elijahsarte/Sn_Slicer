"""Display mode alone may not invalidate complete historical geometry."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from sn_slicer.config import Settings
from sn_slicer.historical_preparation import recover_historical_geometry
from sn_slicer.prepared_cache import PreparedCache, geometry_modules


def branch(name='branch'):
    return SimpleNamespace(id=name, mesh=trimesh.creation.box(),
        support_points=np.empty((0,3)), to_part=np.eye(4),
        substrate=trimesh.creation.box(), skin_context=None, parent='base',
        internal_bottom=False, internal_top=False, layer_offset=0,
        classification={'field':True}, homogeneity=[])


def dirs(tmp):
    past=tmp/'20261211T120000-00000001'; now=tmp/'20261211T130000-00000002'
    for p in (past,now): (p/'prepared').mkdir(parents=True)
    return past,now


def audit(now, events):
    return SimpleNamespace(directory=now, checkpoint=lambda:None,
        emit=lambda stage,msg,**kw:events.append((stage,kw)))


def archive(past, c, settings):
    from zipfile import ZipFile
    p=past/'prepared'/(c.id+'.snpaths')
    with ZipFile(p,'w') as z:
        z.writestr('count.json','1'); z.writestr('0/meta.json','{}')
    PreparedCache(settings,past,index_name='prepared-parallel-cache.json').record(c,p)
    return p


@pytest.mark.parametrize('previous_visual', [True,False])
def test_bidirectional_exact_legacy_key_recovery(tmp_path,previous_visual):
    past,now=dirs(tmp_path);c=branch();s=Settings(visual_enabled=previous_visual)
    source=archive(past,c,s); current=s.model_copy(update={'visual_enabled':not previous_visual})
    old=PreparedCache(s,past,index_name='prepared-parallel-cache.json')
    new=PreparedCache(current,now,index_name='prepared-parallel-cache.json')
    assert old.key(c)!=new.key(c)
    events=[]; recovered,_=recover_historical_geometry([c],current,audit(now,events))
    assert recovered[c.id].read_bytes()==source.read_bytes()
    assert json.loads((now/'prepared-parallel-cache.json').read_text())[c.id]['key']==new.key(c)
    assert events[0][1]['data']['visualization_only_key_match']
    assert current.visual_enabled is not previous_visual


@pytest.mark.parametrize('mismatch', ['geometry','layer_height','overhang','hash','empty','native','homogeneous'])
def test_only_display_mode_may_differ(tmp_path,mismatch):
    past,now=dirs(tmp_path);c=branch();s=Settings(visual_enabled=True);source=archive(past,c,s)
    current=s.model_copy(update={'visual_enabled':False})
    if mismatch=='geometry':c.mesh.apply_translation([.1,0,0])
    elif mismatch=='layer_height':current.layer_height=.3
    elif mismatch=='overhang':current.max_overhang=30
    elif mismatch=='hash':source.write_bytes(b'corrupt')
    elif mismatch=='empty':
        from zipfile import ZipFile
        with ZipFile(source,'w'):pass
        PreparedCache(s,past,index_name='prepared-parallel-cache.json').record(c,source)
    elif mismatch=='native':c.mesh.metadata['native_section']={'sha256':'external'}
    elif mismatch=='homogeneous':c.homogeneity=[object()]
    assert recover_historical_geometry([c],current,audit(now,[]))[0]=={}
    assert not (now/'prepared'/source.name).exists()


def test_historical_policy_remains_outside_geometry_fingerprint():
    assert 'historical_preparation' not in {p.stem for p in geometry_modules()}
