"""Render history and candidate ordering invariants, without requiring Qt."""
from types import SimpleNamespace as NS
from contextlib import nullcontext
import numpy as np
from sn_slicer import rendering
from sn_slicer.rendering import PathBatches
from sn_slicer.replay_view import ReplayView
from sn_slicer.routing import ArrivalSearch

class Mapper:
    def SetInputData(self,data):self.data=data
    def SetResolveCoincidentTopologyToPolygonOffset(self):self.offset=True
    def SetRelativeCoincidentTopologyPolygonOffsetParameters(self,*v):self.polygon=v
    def SetRelativeCoincidentTopologyLineOffsetParameters(self,*v):self.line=v
class Plotter:
    def __init__(self):self.actors=[]
    def add_mesh(self,data,**kw):
        a=NS(mapper=Mapper(),prop=NS(line_width=kw['line_width']),color=kw['color']);a.mapper.SetInputData(data);self.actors.append(a);return a
    def remove_actor(self,actor,**kw):self.actors.remove(actor)

def test_solid_wall_history_and_role_depth(monkeypatch):
    monkeypatch.setattr(rendering,'bead_mesh',lambda p,n,w,h:('solid',p.copy(),w,h))
    monkeypatch.setattr(rendering,'line_mesh',lambda p:('line',p.copy()))
    plot=Plotter();paths=PathBatches(plot,{'rotary':'yellow','conventional':'green'},limit=4,batch_size=2,preserve_history=True,solid_wall_history=True)
    for i in range(12):paths.append('rotary',[i,0,0],[i+1,0,0],kind='extrude',role='wall')
    for i in range(12):paths.append('conventional',[i,.4,0],[i+1,.4,0],kind='extrude',role='solid')
    paths.flush();wall=[b for b in paths.history if b['group']=='wall'];interior=[b for b in paths.history if b['group']=='solid']
    assert wall and interior and all(b['normals'] is not None for b in wall)
    assert all(b['actor'].mapper.data[0]=='solid' and b['actor'].mapper.polygon==(0.,-4.) and b['actor'].color=='yellow' for b in wall)
    assert all(b['actor'].mapper.data[0]=='line' and b['actor'].mapper.line==(0.,4.) for b in interior)
    paths.set_dimensions(.6,.3);paths.flush();assert all(b['actor'].mapper.data[2:]==(.6,.3) for b in wall)
    assert paths.counts()=={'rotary':12,'conventional':12}

def test_replay_seek_preserves_wall_normals(monkeypatch):
    monkeypatch.setattr(rendering,'bead_mesh',lambda p,n,w,h:('solid',p.copy()))
    monkeypatch.setattr(rendering,'line_mesh',lambda p:('line',p.copy()))
    index=ReplayView()
    for i in range(30):index.motion(i,{'point':[float(i),0.,0.],'normal':[0.,0.,1.],'kind':'extrude','mode':'rotary','role':'wall'})
    paths=PathBatches(Plotter(),{'rotary':'yellow'},limit=4,batch_size=2,preserve_history=True,solid_wall_history=True)
    _,start,end=index.window(29,paths.limit);paths.seek(index,start,end);paths.flush();assert paths.history
    assert all(b['normals'] is not None and b['actor'].mapper.data[0]=='solid' for b in paths.history)

def test_pending_ideal_precedes_inferior_quick_route():
    p=NS(settings=NS(arrival_time_limit=30.),audit=NS(emit=lambda *a,**k:None,optional_search_deadline=lambda s:nullcontext()))
    ideal=NS(orientation_error=0.,score=(0.,0.,0.,1.,1),pose=NS(q=np.array([1.])))
    worse=NS(orientation_error=0.,score=(0.,.1,0.,.1,1),pose=NS(q=np.array([2.])))
    p._travel_routes=lambda q,*a:None if p._arrival_quick_route else [q]
    s=ArrivalSearch(p,np.zeros(3),np.ones(3));assert s.quick(ideal,'conventional') is None
    candidate,route,mode=s.prefer_ideal_before(worse);assert candidate is ideal and route and mode=='conventional'
    assert s.prefer_ideal_before(worse) is None

def test_failed_preferred_probe_does_not_remove_fallback():
    p=NS(settings=NS(arrival_time_limit=30.),audit=NS(emit=lambda *a,**k:None,optional_search_deadline=lambda s:nullcontext()))
    ideal=NS(orientation_error=0.,score=(0.,0.,0.,1.,1),pose=NS(q=np.array([1.])))
    worse=NS(orientation_error=0.,score=(0.,.1,0.,.1,1),pose=NS(q=np.array([2.])))
    p._travel_routes=lambda q,*a:None
    s=ArrivalSearch(p,np.zeros(3),np.ones(3));s.quick(ideal,'conventional');assert s.prefer_ideal_before(worse) is None
    assert len(s.pending)==1 and s.pending[0][0] is ideal
