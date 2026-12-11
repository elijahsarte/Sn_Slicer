"""New eligibility is limited to monotone, straight generated open walls."""
from types import SimpleNamespace as NS
from contextlib import nullcontext
import numpy as np
import pytest
from sn_slicer import coherent_wall as cw
from sn_slicer.config import Settings

@pytest.mark.parametrize('kind,expected',[('straight',True),('bend',False),('backtrack',False),('front',False),('profile',False),('explicit',False),('curved',False)])
def test_open_stroke_eligibility(monkeypatch,kind,expected):
    points=np.array([[0.,0.,1.],[1.,0.,1.],[2.,0.,1.],[3.,0.,1.]])
    if kind=='bend':points[2,1]=.001
    if kind=='backtrack':points[2,0]=.5
    path=NS(role='wall',arc=None,front=object() if kind=='front' else None,extrusion=np.ones(4) if kind=='explicit' else None,widths=np.array([.2,.3,.4]))
    mapped=NS(thickness_scales=np.ones(4) if kind=='profile' else None)
    candidate=NS(pose=NS(q=np.zeros(1)),score=(0.,0.,0.,0.,0.),orientation_error=0.)
    p=NS(settings=Settings(),kinematics=NS(generic_ik=NS(affine_translation_axes=[0],upright_arrival_candidates=lambda *a,**k:[candidate])),world=NS(has_material_geometry=lambda:True,assumed_solids=[],check_pose=lambda *a:NS(clear=True)),support=NS(spacing=.2),deposition_support=NS(contacts=lambda a,*b:np.ones(len(a),bool)),audit=NS(optional_search_deadline=lambda x:nullcontext(),checkpoint=lambda:None),q=np.zeros(1))
    monkeypatch.setattr(cw,'rigid_tool_normal_obstruction',lambda *a:None)
    monkeypatch.setattr(cw,'wall_directions',lambda n:iter([n]))
    monkeypatch.setattr(cw,'_held_wall_candidate',lambda *a:None)
    monkeypatch.setattr(cw,'_fixed_wall_preflight',lambda *a:True)
    calls=[]
    amounts=np.array([.1,.2,.3])
    def trial(p,c,pts,n,flow,thickness):
        np.testing.assert_array_equal(pts,points);np.testing.assert_array_equal(flow,amounts);calls.append(1);return True
    monkeypatch.setattr(cw,'_fixed_wall_trial',trial)
    result=cw.try_coherent_wall(p,path,mapped,points,np.tile([0.,0.,-1.],(4,1)),np.arange(1,4),np.full(3,kind=='curved'),amounts,.4)
    assert result==expected and bool(calls)==expected
