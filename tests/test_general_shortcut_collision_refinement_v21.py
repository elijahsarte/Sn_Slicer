"""General reusable-cycle regression tests, independent of individual shapes.

Covers exact collision material representation, collision-checked non-extruding
transition repair, and instruction/bead index preservation when legs are added.
No model-specific branches are required by the runtime implementation.
"""
import importlib.util
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

if importlib.util.find_spec('rtree') is None:
    support_stub = types.ModuleType('sn_slicer.support')
    support_stub.MaterialSupport = object
    sys.modules.setdefault('sn_slicer.support', support_stub)

import numpy as np
from sn_slicer.instruction_shortcuts import InstructionShortcuts, CycleCertificate


@dataclass
class Command:
    kind: str
    joints: list
    point: list
    normal: list
    seconds: float
    extrusion: float = 0.
    chunk: str = 'generic'
    layer: int = 1
    mode: str = 'transition'
    role: str = 'wall'
    bead_height: float = .4


class Kinematics:
    rotary = np.array([False, False, False, False, False, True])
    minimum = np.array([-50., -50., -50., -360., -360., -720.])
    maximum = np.array([50., 50., 50., 360., 360., 720.])

    def duration(self, a, b):
        return float(np.max(np.abs(np.asarray(b)-a)) / 10.)

    def forward(self, q):
        bed = np.eye(4)
        tool = np.eye(4)
        tool[:3, 3] = np.asarray(q)[:3]
        return SimpleNamespace(tip=np.asarray(q)[:3], frames={'bed': bed, 'tool': tool})


def setup():
    kin = Kinematics()
    calls = []
    def travel_routes(destination, point, normal):
        calls.append((np.asarray(destination), np.asarray(point)))
        start = np.asarray(planner.q)
        end = np.asarray(destination)
        above_start = start.copy(); above_start[2] += 3.
        above_end = end.copy(); above_end[2] += 3.
        return [above_start, above_end, end]
    planner = SimpleNamespace(
        kinematics=kin, machine=SimpleNamespace(bed='bed',tool='tool'),
        audit=SimpleNamespace(checkpoint=lambda: None),
        settings=SimpleNamespace(travel_speed=40.,position_tolerance=1e-5),
        q=np.zeros(6), current_point=np.zeros(3),
        world=SimpleNamespace(), _travel_routes=travel_routes,
    )
    short = InstructionShortcuts.__new__(InstructionShortcuts)
    short.planner = planner
    short.q0 = planner.q.copy()
    short.point0 = planner.current_point.copy()
    return short,calls


def test_all_generic_nonextruding_moves_can_be_replanned_without_changing_extrusions():
    short,calls=setup()
    extrude=Command('extrude', [2.,0.,0.,0.,0.,0.], [2.,0.,0.], [0.,0.,1.], .2, 1.)
    transfer=Command('transform',[4.,0.,0.,0.,0.,5.],[4.,0.,0.],[0.,0.,1.],1.)
    another=Command('extrude',[5.,0.,0.,0.,0.,5.],[5.,0.,0.],[0.,0.,1.],.2, .5)
    close=Command('travel',[0.,0.,.8,0.,0.,0.],[0.,0.,.8],[0.,0.,1.],1.)
    source=[extrude,transfer,another,close]
    shapes={0:(.4,.5),2:(.4,.5)}
    rebuilt=short._repair_template_transition(source,shapes,list(range(4)),3,1,SimpleNamespace())
    assert rebuilt is not None
    commands,beads,origins,source_end=rebuilt
    assert len(commands)==6 and source_end==5
    assert [c.kind for c in commands[1:4]]==['travel','transform','travel']
    assert all(c.extrusion==0 for c in commands[1:4])
    assert [(c.joints,c.extrusion) for c in commands if c.kind=='extrude']==[(extrude.joints,1.),(another.joints,.5)]
    assert beads=={0:(.4,.5),4:(.4,.5)}
    assert origins==[0,1,1,1,2,3]
    assert commands[source_end:]==[close]
    assert calls and calls[0][0].tolist()==transfer.joints


def test_repairing_original_closure_does_not_move_boundary_into_source_cycle():
    short,_=setup()
    commands=[Command('extrude',[1.,0.,0.,0.,0.,0.],[1.,0.,0.],[0,0,1],.1,1),
              Command('transform',[2.,0.,0.,0.,0.,0.],[2.,0.,0.],[0,0,1],.1)]
    repaired=short._repair_template_transition(commands,{0:(.4,.5)},[0,1],1,1,SimpleNamespace())
    assert repaired is not None
    out,beads,ids,source_end=repaired
    assert source_end==1
    assert len(out[source_end:])==3
    assert out[0]==commands[0]
    assert beads=={0:(.4,.5)}


def test_no_route_never_turns_off_fallback_or_accepts_unsafe_motion():
    short,_=setup()
    short.planner._travel_routes=lambda *args: None
    commands=[Command('transform',[1.,0.,0.,0.,0.,0.],[1.,0.,0.],[0,0,1],.1)]
    assert short._repair_template_transition(commands,{},[0],0,0,SimpleNamespace()) is None


def test_certificate_carries_distinct_first_cycle_closure_and_repaired_copy():
    stretch=[Command('travel',[1.,0.,2.,0.,0.,0.],[1.,0.,2.],[0,0,1],.1)]
    certificate=CycleCertificate(stretch*3,{},{},stretch,1)
    assert len(certificate.commands)==3 and len(certificate.closure)==1
    assert certificate.repaired_transitions==1


def test_real_recorded_template_transition_is_clear_with_oriented_beads_not_spheres():
    """A recorded false rejection, evaluated through the ordinary collision engine.

    This fixture stores nearby deposited bead geometry and the machine pose,
    not an algorithm-specific acceptance rule. Both checks use identical
    machine definitions and path; only the collision representation changes.
    """
    import json
    from pathlib import Path
    from sn_slicer.config import Machine,Settings
    from sn_slicer.kinematics import Kinematics
    from sn_slicer.collision import CollisionWorld
    def bead_extent(axes, half):
        return (half[0]*np.abs(axes[:,0])+half[1]*np.sqrt(axes[:,0]**2+axes[:,1]**2)
                +half[2]*np.abs(axes[:,2]))

    fixture = Path(__file__).parent/'fixtures'
    machine = Machine.model_validate(json.loads((fixture/'stress01_eight_axis_machine.json').read_text()))
    values = np.load(fixture/'shortcut_false_collision_material_v21.npz')

    class GeometryArrayIndex:
        def __init__(self,centers,axes,half):
            self.bounds=[]
            for center,rotation,extent in zip(centers,axes,half):
                span=bead_extent(rotation,extent)
                self.bounds.append(np.r_[center-span,center+span])
        def intersection(self,bounds):
            low,high=np.asarray(bounds[:3]),np.asarray(bounds[3:])
            return (i for i,b in enumerate(self.bounds)
                    if np.all(b[:3]<=high) and np.all(b[3:]>=low))

    material=SimpleNamespace(
        beads=[None]*len(values['bead_centers']),bulk_loading=False,
        _bead_limit=None,
        index=GeometryArrayIndex(values['bead_centers'],values['bead_axes'],values['bead_half']),
        geometry_arrays=lambda indices: (values['bead_centers'][indices],
                                         values['bead_axes'][indices],values['bead_half'][indices]),
    )
    settings=Settings(layer_height=.4,line_width=.45,collision_step_mm=1.5,collision_step_deg=3,
                      record_state=False,record_replay=False,visual_enabled=False)
    audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *args,**kwargs:None)
    world=CollisionWorld(Kinematics(machine),settings,audit)
    world.centers=list(values['centers'])
    world.radii=list(values['radii'])
    world._include_material(values['centers'],values['radii'])

    start,end,contact=values['start_q'],values['end_q'],values['contact']
    raw_spheres=world.sweep(start,end,contact,travel=True)
    assert not raw_spheres.clear
    assert raw_spheres.pair==('nozzle','printed_material')

    world.register_material_geometry(material)
    accepted=world.sweep(start,end,contact,travel=True)
    assert accepted.clear, f'Existing ordinary collision engine unexpectedly rejected real bead geometry: {accepted}'
