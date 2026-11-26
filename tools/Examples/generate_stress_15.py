"""Reproducible, numerically named stress geometry; no slicer changes.

All geometry here is new benchmark code. No notebook code is extracted.
Uses Manifold solid booleans, analytic sweeps, NumPy and Trimesh validation.
Run from any directory with this workspace's Python environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import manifold3d as m
import numpy as np
import trimesh

from sn_slicer.config import Axis, Settings, Transform, default_machine
from sn_slicer.geometry import allowed_path, load_document
from sn_slicer.audit import PlanningError

ROOT = Path(__file__).resolve().parents[2]
TAU = 2*np.pi
CONSTRUCTION_CHECKS = {}


def union(parts):
    return m.Manifold.batch_boolean(parts, m.OpType.Add)


def cut(solid, cutters):
    return m.Manifold.batch_boolean([solid, *cutters], m.OpType.Subtract)


def box(size, center):
    return m.Manifold.cube(tuple(size), True).translate(tuple(center))


def cylinder(radius, low, high, xy=(0., 0.), segments=96):
    return m.Manifold.cylinder(high-low, radius, circular_segments=segments).translate((*xy, low))


def ball(center, radius, segments=32):
    return m.Manifold.sphere(radius, segments).translate(tuple(center))


def beam(a, b, width, depth=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    matrix = trimesh.geometry.align_vectors([0, 0, 1], (b-a)/np.linalg.norm(b-a))
    matrix[:3, 3] = (a+b)/2
    return m.Manifold.cube((width, width if depth is None else depth, np.linalg.norm(b-a)), True).transform(matrix[:3].tolist())


def from_arrays(vertices, faces):
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    if mesh.volume < 0: mesh.invert()
    solid = m.Manifold(m.Mesh64(np.array(mesh.vertices, dtype=np.float64, order="C"),
                                np.array(mesh.faces, dtype=np.uint64, order="C")))
    if solid.status() != m.Error.NoError:
        raise ValueError(f"Invalid analytic sweep: {solid.status()}")
    return solid


def condition_junctions(solid, number):
    """Make coincident implicit-surface junctions physical finite-width joins.

    This constructs tiny explicit fillets in new benchmark geometry, not a
    slicer repair or a replacement of user geometry. Open boundaries are never
    accepted or silently capped. Every inserted junction is recorded.
    """
    for attempt in range(4):
        raw=solid.to_mesh64()
        mesh=trimesh.Trimesh(np.array(raw.vert_properties)[:,:3],np.array(raw.tri_verts),process=True)
        if mesh.is_watertight:return solid
        edges,counts=np.unique(mesh.edges_sorted,axis=0,return_counts=True)
        selected=counts!=2
        if not np.any(selected) or np.any(counts[selected]%2) or np.any(counts[selected]<4) or selected.sum()>128:
            raise ValueError(f"{number:02d}: unexpected open or invalid implicit boundary")
        bad=edges[selected]
        radius=.02
        inserts=[ball(mesh.vertices[v],radius,16) for v in np.unique(bad)]
        for a,b in mesh.vertices[bad]:
            if np.linalg.norm(b-a)>1e-8:inserts.append(beam(a,b,2*radius))
        before=solid.volume()
        solid=union([solid,*inserts]).simplify(.002)
        CONSTRUCTION_CHECKS.setdefault(number,{}).setdefault("implicit_junction_fillets",[]).append(
            {"edges":len(bad),"radius_mm":radius,"edge_endpoints_mm":mesh.vertices[bad].tolist(),
             "volume_change_mm3":solid.volume()-before})
    raise ValueError(f"{number:02d}: implicit junctions did not become watertight")


def finish_implicit_components(solid, number):
    # Cropping a periodic sheet with cage windows can create microscopic
    # unattached specks or sealed pockets. They are not designed test features.
    # Retain the main solid and record every removed/filled sub-0.5 mm^3 shell;
    # larger disconnected material is a construction failure, never discarded.
    bodies=sorted(solid.decompose(),key=lambda part:part.volume(),reverse=True)
    if not bodies:raise ValueError("Empty implicit model")
    if any(abs(body.volume())>.5 for body in bodies[1:]):
        raise ValueError(f"{number:02d}: disconnected designed geometry")
    if len(bodies)>1:
        CONSTRUCTION_CHECKS.setdefault(number,{})["implicit_crop_artifacts"]=[
            {"signed_volume_mm3":body.volume(),"bounds_mm":body.bounding_box(),
             "action":"filled closed pocket" if body.volume()<0 else "removed unattached crop speck"}
            for body in bodies[1:]]
    return bodies[0]


def rings_solid(rings, closed=False):
    rings = np.asarray(rings)
    count, sides, _ = rings.shape
    vertices = list(rings.reshape(-1, 3))
    faces = []
    for i in range(count if closed else count-1):
        following = (i+1) % count
        for j in range(sides):
            k = (j+1) % sides
            a, b, c, d = i*sides+j, i*sides+k, following*sides+k, following*sides+j
            faces.extend(((a,b,c), (a,c,d)))
    if not closed:
        vertices.extend((rings[0].mean(axis=0), rings[-1].mean(axis=0)))
        for j in range(sides):
            k = (j+1) % sides
            faces.extend(((count*sides,k,j), (count*sides+1,(count-1)*sides+j,(count-1)*sides+k)))
    return from_arrays(vertices, faces)


def tube(path, radius, sides=24, closed=False):
    path = np.asarray(path, float)
    if closed and np.linalg.norm(path[0]-path[-1]) < 1e-9: path = path[:-1]
    tangent = np.roll(path,-1,axis=0)-np.roll(path,1,axis=0) if closed else np.gradient(path,axis=0)
    tangent /= np.linalg.norm(tangent,axis=1)[:,None]
    normal = np.zeros_like(tangent)
    reference = np.eye(3)[np.argmin(np.abs(tangent[0]))]
    normal[0] = np.cross(tangent[0], reference); normal[0] /= np.linalg.norm(normal[0])
    for i in range(1,len(path)):
        v = normal[i-1]-tangent[i]*np.dot(normal[i-1],tangent[i])
        if np.linalg.norm(v) < 1e-9: raise ValueError("Sweep has an unresolved sharp tangent")
        normal[i] = v/np.linalg.norm(v)
    if closed:
        last = normal[-1]-tangent[0]*np.dot(normal[-1],tangent[0]); last /= np.linalg.norm(last)
        residual = np.arctan2(np.dot(tangent[0],np.cross(last,normal[0])),np.dot(last,normal[0]))
        phase = np.arange(len(path))*residual/len(path)
        normal = normal*np.cos(phase)[:,None]+np.cross(tangent,normal)*np.sin(phase)[:,None]
    binormal = np.cross(tangent,normal)
    theta = np.linspace(0,TAU,sides,endpoint=False)
    radii = np.broadcast_to(np.asarray(radius), (len(path),))
    rings = path[:,None,:]+radii[:,None,None]*(normal[:,None,:]*np.cos(theta)[None,:,None]+binormal[:,None,:]*np.sin(theta)[None,:,None])
    return rings_solid(rings,closed)


def bezier(a,b,c,d,count=49):
    t = np.linspace(0,1,count)[:,None]
    return (1-t)**3*np.asarray(a)+3*(1-t)**2*t*np.asarray(b)+3*(1-t)*t**2*np.asarray(c)+t**3*np.asarray(d)


def radial(r, angle, z):
    return np.array([r*np.cos(angle),r*np.sin(angle),z])


def loft(heights, profile, sides=128):
    theta = np.linspace(0,TAU,sides,endpoint=False)
    return rings_solid([np.column_stack((profile(theta,z),np.full(sides,z))) for z in heights])


def tree(origin, height=65, spread=33, levels=3, heading=0., root_radius=3.5):
    origin = np.asarray(origin,float)
    pieces = []
    trunk_top = origin+[0,0,height*.32]
    pieces.append(tube(bezier(origin,origin+[0,0,height*.12],trunk_top-[1,0,3],trunk_top),root_radius))
    def grow(start, level, azimuth, width):
        step = spread*(.52**level)
        rise = height*(.26 if level == 0 else .20 if level == 1 else .13)
        for branch in range(3):
            # Break exact coplanar/tangent coincidences between distant twigs:
            # these are designed asymmetric trees, not float32 pinch points.
            fan = TAU/3 if level == 0 else .70 if level == 1 else .52
            angle = azimuth+(branch-1)*fan+level*.17+.013*np.sin(azimuth+branch)
            dz = rise*(1+.03*(branch-1)+.01*np.sin(2*azimuth+level))
            end = start+radial(step,angle,dz)
            p = bezier(start,start+radial(step*.30,angle,dz*.35),
                       end-radial(step*.25,angle,dz*.15),end,33)
            pieces.append(tube(p,np.linspace(width,max(1.05,width*.68),len(p)),20))
            pieces.append(ball(start,width*1.06,20))
            if level+1 < levels: grow(end,level+1,angle,max(1.05,width*.69))
            else: pieces.append(box((3.2,3.2,3.2),(0,0,0)).rotate((0,0,np.rad2deg(angle))).translate(tuple(end+[0,0,.5])))
    grow(trunk_top,0,heading,root_radius*.84)
    return union(pieces)


def case01():
    parts = [cylinder(13,0,4),cylinder(6,3,58),box((8,8,5),(0,0,58))]
    core = union(parts)
    for i in range(12):
        angle = i*TAU/12
        z = 16+(i%3)*12
        start,end = radial(4.5,angle,z),radial(28,angle,z+9)
        if i%2:
            parts += [beam(start,radial(24,angle,z),3.8,4),beam(radial(24,angle,z),end,3.8,4),
                      box((7,7,5),end+[0,0,1]).rotate((0,0,0))]
        else:
            p = bezier(start,radial(18,angle,z),radial(32,angle,z-9),end)
            parts += [tube(p,2.25),ball(end,3.6),box((5,5,6),end+[0,0,3])]
    result = union(parts)
    branches = [body for body in (result-core).decompose() if body.volume() > 1e-5]
    if len(branches) != 12: raise ValueError("Outrigger construction must have twelve distinct outboard branches")
    CONSTRUCTION_CHECKS[1] = {"disjoint_outboard_components_after_core":12}
    return result


def case02():
    return union([box((24,24,4),(0,0,2)),tree((0,0,3),height=88,spread=34,levels=3),
                  box((10,10,5),(0,0,18)),cylinder(6.5,25,29)])


def case03():
    parts = [cylinder(14,0,4),box((9,9,25),(0,0,15))]
    for i in range(4):
        angle = i*np.pi/2+np.pi/4
        out = radial(27,angle,43)
        parts += [tube(bezier((0,0,23),radial(18,angle,25),radial(31,angle,30),out),3),
                  box((6,6,8),out),tube(bezier(out,radial(29,angle,58),radial(13,angle,63),(0,0,66)),2.5)]
    ring = tube([radial(18,t,68) for t in np.linspace(0,TAU,193)],2.6,closed=True)
    parts += [ring,box((12,12,5),(0,0,66)),beam((-18,0,68),(18,0,68),3.5),beam((0,-18,68),(0,18,68),3.5)]
    return union(parts)


def case04():
    parts = [box((22,22,4),(0,0,2)),box((8,8,58),(0,0,31))]
    for i in range(4):
        angle = i*np.pi/2
        start = radial(2,angle,21+i*7)
        p = bezier(start,radial(38,angle,35+i*6),radial(39,angle,3+i*6),radial(24,angle,10+i*6),81)
        tip = p[-1]
        parts += [tube(p,2.7),beam(tip,tip+radial(12,angle,0),4.5,5),
                  box((6,6,7),tip+radial(12,angle,1.5))]
    return union(parts)


def case05():
    parts = [box((88,32,4),(0,0,2))]
    for i,gap in enumerate((3.5,6.,10.,16.)):
        x = -33+i*22
        radius = 8
        y = np.linspace(0,np.pi,97)
        curve = np.c_[np.full(len(y),x),radius*np.cos(y),19+radius*np.sin(y)]
        arch = tube(curve,2.1)
        walls = [box((4.2,4.2,17),(x,sign*radius,11.5)) for sign in (-1,1)]
        cap = box((16,6,4),(x,0,31))
        neck = beam((x,0,26),(x,0,31),3.5)
        # A reentrant C-channel with a deliberately controlled entrance.
        shell = cut(box((16,18,15),(x,0,14)),[box((18,12,9),(x,0,14)),box((18,gap,5),(x,-8,14))])
        parts += [arch,*walls,cap,neck,shell]
    return union(parts)


def case06():
    parts = [box((34,34,4),(0,0,2))]
    def outline(theta,z):
        t = (z-3)/51
        exponent = 2+10*np.sin(np.pi*t)**4
        radius = (np.abs(np.cos(theta))/12)**exponent+(np.abs(np.sin(theta))/10)**exponent
        radius = radius**(-1/exponent)
        radius *= 1+.035*np.cos(12*theta)*(np.sin(np.pi*t)**2)
        phase = theta+.55*np.sin(np.pi*t)
        return np.c_[radius*np.cos(phase),radius*np.sin(phase)]
    parts.append(loft(np.linspace(3,54,69),outline,192))
    teeth = np.arange(64)*TAU/64
    r = np.where(np.arange(64)%4 < 2,15.,12.)
    polygon = np.c_[r*np.cos(teeth),r*np.sin(teeth)]
    parts += [m.Manifold.extrude(m.CrossSection([polygon]),5).translate((0,0,53)),
              box((9,9,12),(0,0,60))]
    return cut(union(parts),[cylinder(2.5,-1,70),box((3,9,3),(12,0,57.4))])


def case07():
    parts = [box((42,42,4),(0,0,2)),box((6,6,82),(0,0,43))]
    for phase in (0.,np.pi):
        t = np.linspace(0,TAU*3,385)
        p = np.c_[14*np.cos(t+phase),14*np.sin(t+phase),4+24*t/TAU]
        parts.append(tube(p,1.8))
        for j in range(13):
            a = j*np.pi/2+phase; z = 4+j*6
            parts.append(box((4.8,4.8,3.8),radial(14,a,z)))
    for z in (5,29,53,77):
        for angle in (0.,np.pi): parts.append(beam((0,0,z),radial(14,angle,z),2.6))
    return union(parts)


def case08():
    parts = [box((150,150,4),(0,0,2))]
    for row in range(3):
        for col in range(3):
            local = tree((0,0,0),height=46,spread=10.5,levels=2,
                         heading=(row*3+col)*TAU/9,root_radius=2.4)
            local = local.rotate(((-1)**row*6,(-1)**col*7,0)).translate((-50+col*50,-50+row*50,3))
            parts.append(local)
    bounds = [np.array(part.bounding_box()).reshape(2,3) for part in parts[1:]]
    clearance = min(np.linalg.norm(np.maximum(np.maximum(a[0,:2]-b[1,:2],b[0,:2]-a[1,:2]),0))
                    for i,a in enumerate(bounds) for b in bounds[i+1:])
    if clearance <= .5: raise ValueError("Independent grove subtrees are not geometrically separated")
    CONSTRUCTION_CHECKS[8] = {"independent_above_base_subtrees":9,"minimum_xy_envelope_clearance_mm":float(clearance)}
    return union(parts)


def gyroid(width=44.,height=44.,pitch=17.,edge=.6):
    k = TAU/pitch
    def field(x,y,z):
        x,y,zp = k*x+.137,k*y+.271,k*z+.419
        g = math.sin(x)*math.cos(y)+math.sin(y)*math.cos(zp)+math.sin(zp)*math.cos(x)
        return .55-abs(g)
    # Let Manifold cap its sampling box. Taking min with a second clipped
    # scalar field can create under-resolved, coincident corner sheets.
    return m.Manifold.level_set(field,(-width/2,-width/2,0,width/2,width/2,height),edge,tolerance=.001)


def case09():
    parts = [box((54,54,4),(0,0,2)),gyroid().translate((0,0,3))]
    for x in (-22,22):
        for y in (-22,22): parts.append(box((4,4,47),(x,y,26)))
    for z in (4,47):
        parts += [box((48,4,4),(0,y,z)) for y in (-22,22)]
        parts += [box((4,48,4),(x,0,z)) for x in (-22,22)]
    return cut(union(parts),[box((10,8,10),(22,0,26)),box((8,10,10),(0,-22,26))])


def case10():
    t = np.linspace(0,TAU,481)
    p = np.c_[7*(2+np.cos(3*t))*np.cos(2*t),7*(2+np.cos(3*t))*np.sin(2*t),26+7*np.sin(3*t)]
    parts = [box((54,54,4),(0,0,2)),tube(p,2.0,28,closed=True)]
    for a in (0,TAU/3,2*TAU/3):
        top = np.array([21*np.cos(2*a),21*np.sin(2*a),26.])
        parts += [beam((*top[:2],3),top,4),box((6,6,5),top)]
    return union(parts)


def case11():
    dome = m.Manifold.sphere(1,64).scale((17,13,11)).translate((0,0,25))
    parts = [box((28,24,4),(0,0,2)),box((9,9,22),(0,0,14)),dome]
    for i in range(8):
        a = i*TAU/8
        start = radial(10,a,27)
        end = radial(36,a+.2,28+(i%2)*12)
        p = bezier(start,radial(22,a,43),radial(33,a+.3,7),end,65)
        parts += [tube(p,2.7),box((8,6,6),end)]
    return cut(union(parts),[cylinder(2.5,3,44)])


def case12():
    parts = [box((64,64,4),(0,0,2))]
    for r,high in ((9,72),(18,57),(27,42)):
        parts.append(cut(cylinder(r,3,high,segments=192),[cylinder(r-1.8,2,high+1,segments=192)]))
    for z in (5,22,39):
        for a in np.linspace(0,TAU,8,endpoint=False): parts.append(beam(radial(7,a,z),radial(28,a,z),2.4))
    parts += [box((9,5,8),(8,0,71)),box((6,8,7),(0,-17,56)),box((8,6,6),(-26,0,41))]
    return union(parts)


def case13():
    axis = np.array([1.,1.,0.])/np.sqrt(2)
    theta = np.linspace(0,np.deg2rad(155),137)
    v = np.array([0.,0.,-22.])
    p = np.array([v*np.cos(t)+np.cross(axis,v)*np.sin(t)+[0,0,45] for t in theta])
    parts = [box((30,30,4),(0,0,2)),box((7,7,23),(0,0,14)),tube(p,3.1,32)]
    for i in (0,34,68,102,136):
        parts.append(box((8,6,5),p[i]))
    secondary = p.copy(); secondary[:,:2] *= -1; secondary[:,2] += 8
    parts += [tube(secondary,2.4),beam((0,0,22),(0,0,32),5),box((10,8,9),secondary[-1])]
    return union(parts)


def case14():
    theta = np.linspace(0,TAU*3,577)
    center = np.c_[16*np.cos(theta),16*np.sin(theta),4+24*theta/TAU]
    r = np.c_[np.cos(theta),np.sin(theta),np.zeros(len(theta))]
    up = np.array([0.,0.,1.])
    outline = np.array([[-4,-1.5],[4,-1.5],[4,1.5],[-4,1.5]])
    rings = center[:,None,:]+r[:,None,:]*outline[None,:,0,None]+up[None,None,:]*outline[None,:,1,None]
    parts = [box((48,48,4),(0,0,2)),cylinder(4,3,81),rings_solid(rings)]
    for j in range(13):
        a = j*np.pi/2; z = 4+j*6
        parts.append(box((4.5,4.5,4),radial(20,a,z)))
    for z in (4,28,52,76): parts.append(beam((0,0,z),(16,0,z),2.8))
    return union(parts)


def case15():
    parts = [box((128,128,4),(0,0,2)),cylinder(7,3,68),gyroid(24,42,14,.6).translate((0,0,23))]
    for i,(x,y) in enumerate(((-44,-44),(-44,44),(44,-44),(44,44))):
        parts.append(tree((x,y,3),height=76,spread=16,levels=3,heading=i*np.pi/2,root_radius=3.2))
        parts.append(tube(bezier((0,0,36),(x*.2,y*.2,45),(x,y,36),(x,y,56),65),3.2))
        parts.append(tube(bezier((x,y,55),(x,y,91),(x*.3,y*.3,101),(0,0,102),81),2.8))
        tower = box((10,10,18),(x,y,82))
        parts.append(cut(tower,[box((14,4,10),(x,y,82)),box((4,14,10),(x,y,82))]))
    parts += [tube([radial(26,t,100+4*np.sin(4*t)) for t in np.linspace(0,TAU,385)],2.3,closed=True),
              beam((-26,0,100),(26,0,100),3),beam((0,-26,100),(0,26,100),3),box((14,14,8),(0,0,105))]
    return union(parts)


CASES = [
    (case01,"Twelve independent mixed outriggers",["independent attached branches","parallel eligibility","cubic/rotary alternation"],"Twelve separately rooted radial branches, three height bands, alternating square braces and doubly curved hooks. No branch-to-branch connections.","Candidate parallel branches; certify actual decomposition and intermediate frame changes first."),
    (case02,"Three-generation asymmetric tree",["recursive chunk dependencies","27 terminal branches","tapered nonplanar curves"],"Three ternary branching generations (27 terminal cubes), curved tapered limbs, square collars and a cylindrical trunk.","Children depend on completed parent limbs; sibling preparation can be independent."),
    (case03,"Four-way fork and rejoin",["shared-substrate dependencies","parallel rejection/control","loops and merged crowns"],"Four curved buttresses leave one trunk, rejoin above it and carry a circular crown with square cross braces.","Do not assume rejoining branches or the shared crown are independent from their prerequisites."),
    (case04,"Descending compound hooks",["reentrant chunks","underside access","strategy changes inside one feature"],"Four hooks curve simultaneously outward and downward, then become straight square beams ending in cubic terminals.","Independent hook candidates share the central stem; geometry availability does not establish collision clearance."),
    (case05,"Clearance ladder",["nozzle and arm interference","alternate approach directions","bounded safe failure"],"Four arch/C-channel stations with entrance widths 3.5, 6, 10 and 16 mm, square walls, return lips and crowns.","Compare identical paths with compact versus bulky head envelopes; report rejection rather than dropping blocked material."),
    (case06,"Curvature and hard-corner discriminator",["rotary/conventional detection","intent preservation","smoothing and sharp teeth"],"Circle-to-twisted-superellipse loft, low-amplitude ripples, real polygonal gear teeth, square crown, keyway and axial bore.","Circular/curved runs should not turn the deliberately sharp gear teeth and long flat edges into implied smooth curves."),
    (case07,"Double helical winding tower",["continuous rotary following","joint winding limits","rectangular interruptions"],"Two three-turn helices interleave around a square mast with quarter-turn cubic knuckles and periodic braces.","Both helices share their mast and braces; determine independent domains rather than counting visible strands."),
    (case08,"Nine-tree tilted grove",["parallel workload and scheduling","many independent roots","transformed local beds"],"Nine two-generation ternary trees, individually tilted in X/Y on one plinth, with 81 terminal cubes.","Nine separate subtrees are geometric candidates; parent limbs inside each tree retain dependencies."),
    (case09,"Gyroid inside an interrupted cubic cage",["high-genus fields","thin curved walls","many intersecting contours"],"A clipped gyroid sheet joined to a box frame and base, with flat window cuts and top/bottom rails.","Connected gyroid regions are not independent merely because a horizontal slice has separate islands."),
    (case10,"Trefoil and three square piers",["multiply connected topology","curved substrate fields","collision-routing alternatives"],"A genuine closed trefoil tube attached to three rectangular piers and reinforced by cubic nodes.","The knot reconnects distant regions: a useful control against unsafe independence claims."),
    (case11,"Curved-substrate petal crown",["nonplanar attachment charts","single-chart limitations","compound hooks"],"Eight doubly curved petals grow from an ellipsoidal crown on a square stem, ending in rectangular blocks; an axial bore remains open.","Targets the curved-attachment limitation diagnosed on Benchy. A precise chart failure is valid test evidence, not proof of machine impossibility."),
    (case12,"Nested winding shells",["repeated full rotary contours","yaw versus head spin","unwind/reorientation costs"],"Three 1.8 mm concentric shells of different heights, eight-direction rectangular ribs and interrupted square top tabs.","Keep geometry/quality fixed when comparing fast-bed, fast-head and untimed profiles; inspect winding resets and actual commanded axes."),
    (case13,"Diagonal-axis compound elbow",["oblique rotation axes","few-control time advantage","equivalent orientation quality"],"Two bent beams lie around the y=x diagonal axis, with square collars, common stem and large terminal blocks.","Compare the same target orientation with ordinary A/B combinations and the added diagonal bed rotation; require equivalent verified geometry."),
    (case14,"24 mm pitch screw ribbon",["coupled transform chains","time/transform-count ranking","sharp/curved composites"],"An exact three-turn, 24 mm pitch helicoidal square-section ribbon with a cylindrical mast, radial braces and quarter-turn teeth.","The extra screw control rotates Z and translates Z by q*24/360 together. A matching helix can potentially be followed with fewer changing controls."),
    (case15,"Joined forest cathedral",["all features combined","high branching and genus","resource and search limits"],"Four third-generation trees, windowed cubic towers, a gyroid core, bowed buttresses and a warped toroidal crown join into one solid.","Combines independent candidates with deliberate cross-links and shared upper geometry; bounded failure must retain exact state."),
]


def write_profiles(target):
    folder = target/"profiles"; folder.mkdir(exist_ok=True)
    rig = default_machine(); rig.name = "Synthetic compact nine-control stress rig"
    for c in rig.components:
        if c.name == "nozzle":
            c.parent="arm"; c.geometry.radius=1.; c.geometry.height=3.; c.geometry.offset=(0,0,3)
        if c.name == "arm": c.geometry.size=(4,4,4); c.geometry.offset=(0,0,5)
    for i,vector in enumerate((("1","0","0"),("0","1","0"),("0","0","1"))):
        rig.axes.append(Axis(name=f"Head{'XYZ'[i]}",component="arm",letter="UVW"[i],speed=60,
                             transforms=[Transform(vector=vector)]))
    profiles = {}
    for number,bed_speed,head_speed,label in ((1,120,15,"fast bed / slow head"),(2,15,120,"slow bed / fast head"),(3,None,None,"untimed transformation-count fallback")):
        machine=rig.model_copy(deep=True); machine.name=label
        for a in machine.axes[3:]: a.speed=bed_speed if a.component=="bed" else head_speed
        profiles[number]=machine
    diagonal=rig.model_copy(deep=True); diagonal.name="additional y=x diagonal bed control"
    diagonal.axes.append(Axis(name="Diagonal",component="bed",letter="D",speed=100,
                         transforms=[Transform(vector=("1","1","0"))]))
    profiles[4]=diagonal
    screw=rig.model_copy(deep=True); screw.name="additional 24 mm pitch bed screw control"
    screw.axes.append(Axis(name="Screw",component="bed",letter="D",minimum=-1080,maximum=1080,speed=120,
                      transforms=[Transform(vector=("0","0","1")),Transform(kind="translate",vector=("0","0","q*24/360"))]))
    profiles[5]=screw
    bulky=profiles[1].model_copy(deep=True);bulky.name="bulky head clearance comparison"
    for c in bulky.components:
        if c.name=="arm": c.geometry.size=(18,18,28);c.geometry.offset=(0,0,26)
        if c.name=="nozzle": c.geometry.radius=3;c.geometry.height=12;c.geometry.offset=(0,0,12)
    profiles[6]=bulky
    profiles[7]=rig.model_copy(deep=True); profiles[7].name="baseline for diagonal and screw comparisons"
    for number,machine in profiles.items():
        (folder/f"{number:02d}.json").write_text(machine.model_dump_json(indent=2),encoding="utf-8")
    folder=target/"settings";folder.mkdir(exist_ok=True)
    fine=Settings(layer_height=.3,line_width=.45,segment_length=1.2,chord_tolerance=.035,
                  state_solver_iterations=False,parallel_slicing=False)
    variants={1:fine,2:fine.model_copy(update={"parallel_slicing":True,"parallel_workers":4}),
              3:fine.model_copy(update={"layer_height":.6,"line_width":.65,"segment_length":2.5,"chord_tolerance":.06}),
              4:fine.model_copy(update={"instruction_math":True})}
    for number,settings in variants.items():
        (folder/f"{number:02d}.json").write_text(settings.model_dump_json(indent=2),encoding="utf-8")


def verify_profiles(target):
    from sn_slicer.config import Machine
    from sn_slicer.kinematics import Kinematics
    from sn_slicer.math3d import angle, transform_points
    from scipy.spatial.transform import Rotation
    machines={i:Machine.model_validate_json((target/"profiles"/f"{i:02d}.json").read_text(encoding="utf-8")) for i in range(1,8)}
    results={"scope":"analytic endpoint/transform and timing witnesses, not collision-checked printer programs",
             "executed_print_simulation":False,"planner_optimality_proven":False}
    results["yaw_choices"]=[]
    for number in (1,2):
        kin=Kinematics(machines[number]);before=kin.home.copy();before[2]=50
        bed=before.copy();bed[5]=60
        head=before.copy();head[-1]=-60
        tangent=Rotation.from_euler("Z",-60,degrees=True).apply([0,1,0])
        errors=[]
        for q in (bed,head):
            pose=kin.forward(q);matrix=pose.frames["bed"]
            errors.append({"position_mm":float(np.linalg.norm(pose.tip-transform_points(matrix,[0,0,50]))),
                           "normal_deg":angle(pose.up,matrix[:3,:3]@[0,0,1]),
                           "tangent_deg":angle(pose.frames["nozzle"][:3,:3]@kin.tool_tangent,matrix[:3,:3]@tangent)})
        assert max(value for error in errors for value in error.values())<1e-5
        results["yaw_choices"].append({"profile":f"{number:02d}","bed_only_seconds":kin.duration(before,bed),
                                       "head_only_seconds":kin.duration(before,head),"endpoint_errors":errors})
    baseline,diagonal=Kinematics(machines[7]),Kinematics(machines[4])
    rotation=Rotation.from_rotvec(np.array([1.,1.,0.])/np.sqrt(2)*np.deg2rad(65))
    euler=rotation.as_euler("XYZ",degrees=True)
    q0=baseline.home.copy();q0[2]=100
    q1=q0.copy();q1[3:6]=euler
    d0=diagonal.home.copy();d0[2]=100
    d1=d0.copy();d1[-1]=65
    baseline.check_limits(q1);diagonal.check_limits(d1)
    a,b=baseline.forward(q1),diagonal.forward(d1)
    error=max(float(np.abs(a.frames[name]-b.frames[name]).max()) for name in a.frames)
    assert error<1e-10
    results["diagonal_choice"]={"angle_deg":65,"ordinary_ABC_deg":euler.tolist(),
                               "maximum_component_matrix_error":error,"ordinary_seconds":baseline.duration(q0,q1),
                               "diagonal_seconds":diagonal.duration(d0,d1),
                               "ordinary_changed_controls":3,"diagonal_changed_controls":1}
    screw=Kinematics(machines[5]);maximum_error=0.
    for theta in np.linspace(0,6*np.pi,73):
        q=screw.home.copy();q[-1]=-np.rad2deg(theta);screw.check_limits(q)
        source=np.array([16*np.cos(theta),16*np.sin(theta),4+24*theta/TAU])
        actual=transform_points(screw.forward(q).frames["bed"],source)
        maximum_error=max(maximum_error,float(np.linalg.norm(actual-[16,0,4])))
    assert maximum_error<1e-10
    results["screw_choice"]={"pitch_mm":24,"turns":3,"samples":73,
                             "maximum_helix_cancellation_error_mm":maximum_error,"changing_control":"Screw"}
    for number in range(1,5):
        Settings.model_validate_json((target/"settings"/f"{number:02d}.json").read_text(encoding="utf-8"))
    return results


def generate(target, selected=None):
    target=allowed_path(target);target.mkdir(parents=True,exist_ok=True)
    records=[]
    for number,(create,label,features,description,expectation) in enumerate(CASES,1):
        if selected and number not in selected: continue
        start=time.perf_counter();print(f"Creating {number:02d}: {label}",flush=True)
        # Boolean sliver edges can collapse during STL's float32 conversion.
        # A 2-micrometre bounded cleanup is far below the designed features.
        solid=create().simplify(.002)
        if number in (9,15):solid=finish_implicit_components(condition_junctions(solid,number),number)
        if solid.status()!=m.Error.NoError or solid.is_empty(): raise ValueError(f"{number:02d}: invalid boolean result")
        raw=solid.to_mesh64()
        mesh=trimesh.Trimesh(np.array(raw.vert_properties)[:,:3],np.array(raw.tri_verts),process=True)
        if mesh.volume<0:mesh.invert()
        shift=-np.r_[mesh.bounds.mean(axis=0)[:2],mesh.bounds[0,2]]
        mesh.apply_translation(shift)
        if not mesh.is_volume or len(mesh.split())!=1:raise ValueError(f"{number:02d}: expected one connected, closed solid")
        destination=target/f"{number:02d}.stl"
        # Prefer compact binary STL, but preserve full precision in ASCII STL
        # when quantization would merge distinct surfaces at branch junctions.
        encoding="binary STL"
        mesh.export(destination)
        try:
            imported=load_document(destination).mesh
        except PlanningError as exc:
            if exc.code != "OPEN_MESH": raise
            encoding="full-precision ASCII STL"
            mesh.export(destination,file_type="stl_ascii")
        # Check the delivered file, not just the source CSG.
        imported=load_document(destination).mesh
        if not imported.is_volume or len(imported.split())!=1:raise ValueError(f"{number:02d}: STL round trip changed topology")
        relative_error=abs(imported.volume-mesh.volume)/mesh.volume
        if relative_error>2e-5:raise ValueError(f"{number:02d}: STL volume change {relative_error:g}")
        records.append({"id":f"{number:02d}","file":destination.name,"name":label,
                        "description":description,"targets":features,"evaluation_notes":expectation,"encoding":encoding,
                        "dimensions_mm":imported.extents.tolist(),"bounds_mm":imported.bounds.tolist(),
                        "volume_mm3":float(imported.volume),"surface_area_mm2":float(imported.area),
                        "triangles":len(imported.faces),"vertices":len(imported.vertices),
                        "euler_characteristic":int(imported.euler_number),"genus":int((2-imported.euler_number)//2),
                        "watertight":bool(imported.is_watertight),"winding_consistent":bool(imported.is_winding_consistent),
                        "connected_solids":len(imported.split()),"stl_volume_relative_error":float(relative_error),
                        "sha256":hashlib.sha256(destination.read_bytes()).hexdigest(),"bytes":destination.stat().st_size,
                        "generation_seconds":time.perf_counter()-start,"source_translation_mm":shift.tolist(),
                        "surface_simplification_tolerance_mm":.002,
                        "construction_checks":CONSTRUCTION_CHECKS.get(number,{}),
                        "slicing_status":"not certified; geometry validation only"})
        print(f"  {len(imported.faces):,} triangles, {imported.extents.round(2).tolist()} mm, genus {records[-1]['genus']}, valid",flush=True)
    path=target/"manifest.json"
    if selected and path.exists():
        old=json.loads(path.read_text(encoding="utf-8"));by_id={r["id"]:r for r in old["models"]}
        by_id.update({r["id"]:r for r in records});records=sorted(by_id.values(),key=lambda r:r["id"])
    write_profiles(target)
    profile_checks=verify_profiles(target)
    path.write_text(json.dumps({"schema":1,"units":"mm","seed":"deterministic analytic geometry",
        "generator":"tools/Examples/generate_stress_15.py","model_count":len(records),"models":records,
        "profile_checks":profile_checks},indent=2),encoding="utf-8")
    return records


def preview(target):
    import pyvista as pv
    plotter=pv.Plotter(shape=(3,5),off_screen=True,window_size=(2000,1320),border=False)
    for index in range(15):
        plotter.subplot(index//5,index%5);plotter.set_background("white")
        path=target/f"{index+1:02d}.stl"
        if not path.exists():continue
        plotter.add_mesh(pv.read(path),color="#5487a1",smooth_shading=True,split_sharp_edges=True,
                         ambient=.25,diffuse=.75,specular=.15)
        plotter.add_text(f"{index+1:02d}",position="upper_left",font_size=20,color="#202b32")
        plotter.camera_position="iso";plotter.reset_camera();plotter.camera.zoom(1.08)
    plotter.screenshot(str(target/"preview.png"));plotter.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"examples/stress_15")
    parser.add_argument("--only",nargs="+",type=int)
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args();target=allowed_path(args.output)
    if args.only and any(n<1 or n>15 for n in args.only):parser.error("Model numbers must be from 1 through 15")
    generate(target,args.only)
    if args.preview:preview(target)


if __name__=="__main__":main()
