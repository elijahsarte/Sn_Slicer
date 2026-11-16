from dataclasses import asdict
import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit
from sn_slicer.config import Settings,default_machine
from sn_slicer.conventional import conventional_paths
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner


def test_midpoint_sections_reduce_taper_bias_without_moving_layer_tops(tmp_path):
    theta=np.linspace(0,2*np.pi,64,endpoint=False)
    vertices=np.vstack([np.c_[r*np.cos(theta),r*np.sin(theta),np.full(len(theta),z)] for r,z in ((4.,0.),(2.,2.))])
    faces=[]
    for i in range(64):
        j=(i+1)%64
        faces.extend(((i,j,64+j),(i,64+j,64+i)))
    side=trimesh.Trimesh(vertices,faces)
    mesh=side.convex_hull
    settings=Settings(layer_height=1.,line_width=.4,walls=1,infill=0,solid_layers=0,record_state=False,record_replay=False)
    areas=[];heights=[]
    for centered in (False,True):
        events=[];audit=Audit(settings,tmp_path,events.append)
        try:paths=list(conventional_paths(mesh,settings,audit,centered_sections=centered))
        finally:audit.close()
        areas.append(sum(e['data']['area'] for e in events if e['stage']=='section'))
        heights.append(sorted({p.height for p in paths}))
    assert heights[0]==heights[1]==pytest.approx([1.,2.-1e-6])
    assert abs(areas[1]-mesh.volume)<abs(areas[0]-mesh.volume)*.1


def test_serial_preflight_does_not_change_executed_instructions(tmp_path):
    mesh=trimesh.creation.box([2.,2.,.5]);mesh.apply_translation([0,0,.25])
    instructions=[]
    for enabled in (False,True):
        settings=Settings(layer_height=.5,line_width=.5,walls=1,infill=1.,solid_layers=0,
                          geometry_preflight=enabled,record_state=False,record_replay=False,visual_enabled=False)
        audit=Audit(settings,tmp_path)
        try:plan=Planner(Document(mesh,'preflight','test',np.zeros(3)),default_machine(),settings,audit).run()
        finally:audit.close()
        assert plan.complete
        instructions.append([asdict(i) for i in plan.instructions])
    assert instructions[0]==instructions[1]
