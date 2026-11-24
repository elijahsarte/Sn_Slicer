"""General, model-independent regression tests for first-boundary instruction reuse.

No assertions depend on any named test model, particular radius, fixed layer
number or forbidden fallback mode. These test the cursor/commit contract,
including failure without mutating already-accepted machine instructions.
"""
# These tests exercise cursor and instruction-commit orchestration, not the
# native R-tree implementation. Supply a minimal import-only stand-in when the
# optional C library is absent on a test runner; the production runtime still
# requires its normal collision dependencies.
import importlib.util
import sys
if importlib.util.find_spec('rtree') is None:
    import types
    spatial = types.ModuleType('rtree.index')
    spatial.Index = type('UnavailableNativeIndex', (), {})
    spatial.Property = type('UnavailableNativeProperty', (), {})
    package = types.ModuleType('rtree')
    package.index = spatial
    sys.modules['rtree'] = package
    sys.modules['rtree.index'] = spatial

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from sn_slicer.instruction_shortcuts import PathCursor, CopyResult
from sn_slicer import speculative_cycle as sc


@dataclass
class Path:
    layer: int
    role: str = 'wall'


class Skippable:
    can_skip = True
    def __init__(self, count_per_layer=3, first=1, last=10):
        self.layer_paths = [((Path(j), SimpleNamespace()), i)
                            for j in range(first,last+1)
                            for i in range(count_per_layer)]
        self.offset=0
        self.skipped=None
    def __iter__(self):return self
    def __next__(self):
        if self.offset>=len(self.layer_paths):raise StopIteration
        item=self.layer_paths[self.offset][0]
        self.offset+=1
        return item
    def skip_layers(self,last_layer,path_count,previous):
        self.skipped=(last_layer,path_count,list(previous))
        self.offset=next((i for i,(entry,_) in enumerate(self.layer_paths)
                          if entry[0].layer>last_layer),len(self.layer_paths))


class Audit:
    def __init__(self):self.events=[]
    def checkpoint(self):pass
    def deadline(self,*args,**kwargs):return nullcontext()
    def transaction(self):return nullcontext()
    def emit(self,stage,message,**kwargs):self.events.append((stage,message,kwargs))


@dataclass
class Region:
    first_layer: int
    last_layer: int
    def record(self):return {'first_layer':self.first_layer,'last_layer':self.last_layer}


def fake_shortcuts():
    audit=Audit()
    machine=SimpleNamespace(bed='bed')
    kin=SimpleNamespace(forward=lambda q:SimpleNamespace(frames={'bed':np.eye(4)}))
    planner=SimpleNamespace(q=np.zeros(8),current_point=np.array([0.,0.,0.4]),
                            _retracted=False, settings=SimpleNamespace(instruction_shortcut_version=6,
                            arrival_time_limit=12.,segment_time_limit=8.,layer_height=.4),
                            audit=audit,kinematics=kin,machine=machine,world=SimpleNamespace(centers=[],
                            material_bounds=None), support=SimpleNamespace(beads=[]))
    region=Region(1,8)
    shortcuts=SimpleNamespace(planner=planner,chunk=SimpleNamespace(id='unit',
                              homogeneity=[region]),retry_regions={},
                              speculative_attempted=set(),axis=np.array([0.,0.,1.]),
                              joint_axis=np.zeros(8),eligible=lambda:True,
                              _project_bounds=lambda x:(0.,0.),
                              retry_after_material_collision=lambda *args,**kwargs:False)
    def certify(copies,height,reg,**kwargs):
        assert copies==3 and height==.8 and reg is region
        return SimpleNamespace(commands=kwargs['_commands'],shapes=kwargs['_shapes'],
                               traces={},closure=[])
    shortcuts._certify_cycle=certify
    return shortcuts,region


class FirstBoundaryTests(unittest.TestCase):
    def test_read_two_parities_while_restoring_uncommitted_lookahead(self):
        path_stream=Skippable(count_per_layer=2)
        cursor=PathCursor(path_stream)
        first=next(cursor)
        items,extra=sc._first_two_layers(first,cursor,8,Audit())
        self.assertEqual([entry[1][0].layer for entry in items],[1,1,2,2])
        self.assertEqual(len(extra),1)
        self.assertEqual(extra[0][1][0].layer,3)

    def test_success_after_first_preexisting_layer_bulk_skips_remaining(self):
        shortcuts,region=fake_shortcuts()
        cursor=PathCursor(Skippable(count_per_layer=2))
        current=next(cursor)
        sent=[]
        with patch.object(sc,'certified_xyz_carriage_equivariance',return_value=True),\
             patch.object(sc,'_new_cycle',return_value=(['rotary-program'],{0:(.4,.45)},1,0)),\
             patch.object(sc,'_commit',side_effect=lambda *args: (sent.append(args),
                  CopyResult([],[],{'chunk':'unit','first_contour':0,'last_contour':15,
                                    'first_layer':1,'last_layer':8,'path_count':16,
                                    'region':region.record(),'previous':[0.,0.,3.2],
                                    'last_role':'wall'}))[1]):
            result=sc.try_speculative(shortcuts,current,cursor)
        self.assertEqual(result.path_block['first_layer'],1)
        self.assertEqual(result.path_block['last_layer'],8)
        self.assertEqual(len(sent),1)
        self.assertEqual(cursor.index,16)
        self.assertEqual(cursor.source.skipped[0],8)
        self.assertEqual(cursor.source.skipped[1],12)
        self.assertEqual(next(cursor)[1][0].layer,9)

    def test_failed_virtual_ik_restores_all_paths_for_ordinary_planner(self):
        shortcuts,_=fake_shortcuts()
        cursor=PathCursor(Skippable(count_per_layer=2))
        current=next(cursor)
        with patch.object(sc,'certified_xyz_carriage_equivariance',return_value=True),\
             patch.object(sc,'_new_cycle',side_effect=ValueError('No valid rotary arrival')):
            result=sc.try_speculative(shortcuts,current,cursor)
        self.assertIsNone(result)
        self.assertIsNone(cursor.source.skipped)
        self.assertEqual([next(cursor)[1][0].layer for _ in range(4)],[1,2,2,3])
        self.assertIn(1,shortcuts.speculative_attempted)
        self.assertTrue(any(e[0]=='speculative_shortcut_declined' for e in shortcuts.planner.audit.events))

    def test_exhausted_second_layer_restores_all_consumed_paths(self):
        shortcuts,_=fake_shortcuts()
        cursor=PathCursor(Skippable(count_per_layer=2,first=1,last=2))
        current=next(cursor)
        with patch.object(sc,'certified_xyz_carriage_equivariance',return_value=True):
            self.assertIsNone(sc.try_speculative(shortcuts,current,cursor))
        self.assertEqual([next(cursor)[1][0].layer for _ in range(3)],[1,2,2])
        with self.assertRaises(StopIteration):next(cursor)

    def test_private_occupancy_fork_keeps_original_prefix_immutable(self):
        import types
        import rtree.index as spatial_index
        class Plan:
            def __init__(self,machine,settings,source,source_sha256):
                self.machine,self.settings,self.source,self.source_sha256=machine,settings,source,source_sha256
                self.instructions=[]
        fake_planner_module=types.ModuleType('sn_slicer.planner')
        fake_planner_module.Plan=Plan
        audit=Audit()
        bed=SimpleNamespace()
        source_bead=(np.array([0.,0.,0.2]), np.eye(3),np.array([1.,.2,.2]))
        support=SimpleNamespace(beads=[source_bead],_geometry_cache={},
                                _bead_limit=None,_planar_limits=None, bulk_loading=False,
                                planar_layers={},substrates=[],index=object())
        original_world=SimpleNamespace(centers=[np.array([0.,0.,.2])],radii=[.3],
                                      _index_blocks={},_block_extrema={},
                                      material_bounds=np.array([[-.3,-.3,-.1],[.3,.3,.5]]),
                                      material_geometry=support,
                                      material_geometry_sphere_count=1,audit=audit,
                                      has_material_geometry=lambda:True,
                                      register_material_geometry=lambda sup:None)
        original=SimpleNamespace(audit=audit,q=np.zeros(8),current_point=np.zeros(3),
                                 _context={'chunk':'unit'},_path_beads=[],
                                 _verify_prefix=None,_quality_reported=set(),
                                 _fallback_reported=set(),_retracted=False,
                                 plan=Plan({}, {}, 'mesh', 'digest'),world=original_world,
                                 support=support)
        class FakeIndex:
            def __init__(self,*args,**kwargs):pass
        with patch.object(spatial_index,'Index',FakeIndex),\
             patch.object(spatial_index,'Property',lambda **kwargs:None),\
             patch.dict(sys.modules,{'sn_slicer.planner':fake_planner_module}):
            fork=sc._private_machine(original)
        fork.support.beads.append(source_bead)
        fork.world.centers.append(np.array([1.,1.,1.]))
        fork.world.material_bounds[0,0]=-50.
        fork.q[0]=99.
        self.assertEqual(len(original.support.beads),1)
        self.assertEqual(len(original.world.centers),1)
        self.assertEqual(original.world.material_bounds[0,0],-.3)
        self.assertEqual(original.q[0],0.)

    def test_disabling_shortcut_does_not_consume_any_new_paths(self):
        shortcuts,_=fake_shortcuts()
        shortcuts.eligible=lambda:False
        cursor=PathCursor(Skippable(count_per_layer=2))
        current=next(cursor)
        with patch.object(sc,'certified_xyz_carriage_equivariance',return_value=True):
            self.assertIsNone(sc.try_speculative(shortcuts,current,cursor))
        self.assertEqual(cursor.index,1)
        self.assertIsNone(cursor.source.skipped)

    def test_commit_writes_instructions_and_material_before_visual_jump(self):
        import sys, types
        from dataclasses import dataclass
        @dataclass
        class Instruction:
            kind:str
            joints:list
            point:list
            normal:list
            seconds:float
            extrusion:float
            chunk:str
            layer:int
            mode:str
            role:str
            bead_height:float|None=None
        module=types.ModuleType('sn_slicer.planner')
        module.Instruction=Instruction
        q=np.zeros(8);q1=q.copy();q1[2]=.4
        normal=[0.,0.,1.]
        source=[Instruction('extrude',q1.tolist(),[0.,0.,.4],normal,1.,.05,
                            'unit',1,'rotary','wall',.4),
                Instruction('travel',(q1+np.array([0.,0.,.8,0.,0.,0.,0.,0.])).tolist(),
                            [0.,0.,1.2],normal,1.,0.,'unit',2,'transition','wall')]
        proof=SimpleNamespace(commands=source,traces={0:(np.array([[0.,0.,.4],[.2,0.,.4]]),
                                                          np.array([normal,normal]))},
                              shapes={0:(.4,.45)})
        events=[]
        class Sink:
            def __init__(self):self.centers=[];self.material_geometry=None
            def copy_material(self,first,offsets):
                events.append('world_copy');self.centers.extend([np.array([0.,0.,1.2])])
            def register_material_geometry(self,support):pass
        world=Sink()
        support=SimpleNamespace(beads=[],copy_material=lambda first,offsets: events.append('support_copy'))
        world.material_geometry=support
        audit=Audit()
        audit.set_state=lambda *args: events.append('state')
        original_emit=audit.emit
        def emit(stage,*args,**kwargs):
            if stage=='instruction_cycle':
                events.append(('visual',len(planner.plan.instructions),len(world.centers)))
            original_emit(stage,*args,**kwargs)
        audit.emit=emit
        planner=SimpleNamespace(plan=SimpleNamespace(instructions=[],stats={}),world=world,
                                support=support,audit=audit,q=q,current_point=np.array([0.,0.,0.]),fallback_count=0,
                                _context={},_retracted=False,_bulk_cycles=[],
                                _deposit_trace=lambda *args,**kwargs:(world.centers.append(np.zeros(3)),
                                                                     support.beads.append(object())),
                                _target_start_normal=None,_field_active=False,_contour_fallback=False)
        shortcut=SimpleNamespace(planner=planner,chunk=SimpleNamespace(id='unit'),
                                 axis=np.array([0.,0.,1.]),joint_axis=np.r_[0.,0.,1.,np.zeros(5)],
                                 retracted=False)
        items=[(0,(SimpleNamespace(points=np.zeros((2,3)),role='wall'),None)),
               (1,(SimpleNamespace(points=np.zeros((2,3)),role='wall'),None))]
        region=Region(1,4)
        with patch.dict(sys.modules,{'sn_slicer.planner':module}):
            result=sc._commit(shortcut,region,items,proof,2,.8,fallbacks=2)
        self.assertEqual(len(planner.plan.instructions),4)
        self.assertEqual(planner.plan.stats['shortcut_layers'],4)
        self.assertEqual(planner.fallback_count,4)
        self.assertEqual(result.path_block['path_count'],4)
        self.assertIn('world_copy',events)
        self.assertIn('support_copy',events)
        self.assertEqual(events[-1],('visual',4,2))

    def test_odd_terminal_layer_remains_for_ordinary_planning(self):
        shortcuts,region=fake_shortcuts()
        region.last_layer=9
        cursor=PathCursor(Skippable(count_per_layer=2))
        current=next(cursor)
        with patch.object(sc,'certified_xyz_carriage_equivariance',return_value=True),\
             patch.object(sc,'_new_cycle',return_value=(['rotary-program'],{0:(.4,.45)},1,0)),\
             patch.object(sc,'_commit',return_value=CopyResult([],[],{
                 'first_contour':0,'last_contour':15,'first_layer':1,'last_layer':8,
                 'path_count':16,'previous':[0.,0.,3.2],'last_role':'wall',
                 'region':region.record(),'chunk':'unit'})):
            result=sc.try_speculative(shortcuts,current,cursor)
        self.assertIsNotNone(result)
        self.assertEqual(next(cursor)[1][0].layer,9)

if __name__=='__main__':unittest.main()
