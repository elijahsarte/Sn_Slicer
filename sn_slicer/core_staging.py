"""Stage conventional support cores before their outboard branches.

New scheduling/partition mathematics, not extracted from main.ipynb. Geometry
and support are retained; future core material is not installed as an obstacle
until its turn in the actual deposition sequence.
"""
from collections import defaultdict

import numpy as np
import trimesh

from .audit import PlanningError
from .chunks import Chunk, _unsupported
from .math3d import transform_points, translation
from .solid_boolean import boolean


def stage_supported_cores(chunks,settings,audit):
    children=defaultdict(list)
    for chunk in chunks:
        if chunk.parent:children[chunk.parent].append(chunk)
    output=[];decisions=[]
    tolerance=min(1e-6,settings.chord_tolerance*1e-3)

    def partition(node,attached):
        low,high=node.mesh.bounds[:,2]
        spans={child.id:transform_points(np.linalg.inv(node.to_part)@child.to_part,child.support_points)[:,2]
               for child in attached if len(child.support_points)}
        spans={name:(float(z.min()),float(z.max())) for name,z in spans.items()}
        flat=not len(node.support_points) or np.ptp(node.support_points[:,2])<=settings.chord_tolerance
        if (not attached or len(spans)!=len(attached) or not flat
                or _unsupported(node.mesh,settings,initial_bed=node.parent is None)):
            return None,spans
        cuts=sorted({float(low+np.ceil((b-low)/settings.layer_height)*settings.layer_height) for a,b in spans.values()})
        cuts=[z for z in cuts if low+settings.layer_height/2<z<high-settings.layer_height/2
              and not any(a+tolerance<z<b-tolerance for a,b in spans.values())]
        if not cuts:return None,spans
        parts=[];remaining=node.mesh.copy();previous=low
        for top in cuts:
            audit.checkpoint()
            padding=max(1.,settings.line_width*2)
            slab=trimesh.creation.box([* (node.mesh.extents[:2]+2*padding),top-low+padding])
            slab.apply_translation([*node.mesh.bounds.mean(axis=0)[:2],(low-padding+top)/2])
            lower=boolean([remaining,slab],'intersection')
            upper=boolean([remaining,slab],'difference')
            bound=max(1e-6,abs(remaining.volume)*1e-9)
            if (not lower.is_volume or not upper.is_volume
                    or min(lower.volume,upper.volume)<settings.minimum_chunk_volume
                    or abs(lower.volume+upper.volume-remaining.volume)>bound
                    or len(lower.split())!=1 or len(upper.split())!=1):
                audit.emit('core_staging_declined','Retained the original core after an uncertified axial split',
                           data={'chunk':node.id,'height':top})
                return None,spans
            parts.append((previous,top,lower));remaining=upper;previous=top
        parts.append((previous,high,remaining))
        if abs(sum(p.volume for _,_,p in parts)-node.mesh.volume)>max(1e-5,node.mesh.volume*1e-8):
            raise PlanningError('CORE_STAGE_VOLUME','Axial support staging did not conserve volume',chunk=node.id,
                                phase='geometry_preparation',machine_printability='undetermined')
        return parts,spans

    def make(node,mesh,to_part,parent,parent_part,support,depth,name,**extra):
        part=mesh.copy();part.apply_transform(to_part)
        substrate=None
        if parent_part is not None:
            substrate=parent_part.copy();substrate.apply_transform(np.linalg.inv(to_part))
        return Chunk(name,mesh,to_part,parent,support,depth,part_mesh=part,substrate=substrate,
                     source_id=node.id,**extra)

    def build(node,parent=None,parent_part=None,depth=0):
        attached=children[node.id]
        parts,spans=partition(node,attached)
        if parts is None:
            stage=make(node,node.mesh.copy(),node.to_part.copy(),parent,parent_part,node.support_points.copy(),depth,node.id)
            output.append(stage)
            for child in attached:build(child,stage.id,stage.part_mesh,depth+1)
            return
        released=set();previous=None;after=()
        for index,(bottom,top,raw) in enumerate(parts):
            local=raw.copy();local.apply_translation([0.,0.,-bottom])
            matrix=node.to_part@translation([0.,0.,bottom])
            if previous is None:
                support=node.support_points-[0.,0.,bottom]
                prior,prior_part=parent,parent_part
            else:
                support=local.vertices[np.abs(local.vertices[:,2])<=tolerance]
                prior,prior_part=previous.id,previous.part_mesh
                if len(support)<3:
                    raise PlanningError('CORE_STAGE_ATTACHMENT','An axial stage has no resolved supporting cap',chunk=node.id,
                                        phase='geometry_preparation',machine_printability='undetermined')
            context=node.mesh.copy();context.apply_translation([0.,0.,-bottom])
            stage=make(node,local,matrix,prior,prior_part,np.array(support),depth+index,
                       f'{node.id}.stage-{index+1:02d}',after=after,internal_bottom=index>0,
                       internal_top=index+1<len(parts),layer_offset=int(round((bottom-parts[0][0])/settings.layer_height)),
                       skin_context=context)
            output.append(stage);before=len(output)
            for child in attached:
                if child.id in released or spans[child.id][1]>top+tolerance:continue
                if spans[child.id][0]<bottom-tolerance:
                    raise PlanningError('CORE_STAGE_ATTACHMENT','A child attachment crosses an axial stage boundary',chunk=child.id,
                                        phase='geometry_preparation',machine_printability='undetermined')
                build(child,stage.id,stage.part_mesh,stage.depth+1);released.add(child.id)
            after=tuple(c.id for c in output[before:])
            decisions.append({'source_chunk':node.id,'stage':stage.id,'bottom':bottom,'top':top,
                              'released':list(after),'continuation_waits_for':list(after)})
            previous=stage
        if len(released)!=len(attached):
            raise PlanningError('CORE_STAGE_ATTACHMENT','Some child attachments were not assigned a support stage',chunk=node.id)

    for root in chunks:
        if root.parent is None:build(root)
    names={c.id:f'chunk-{i+1:03d}' for i,c in enumerate(output)}
    for c in output:
        c.id=names[c.id];c.parent=names.get(c.parent);c.after=tuple(names[name] for name in c.after)
    for record in decisions:
        record['stage']=names[record['stage']]
        record['released']=[names[name] for name in record['released']]
        record['continuation_waits_for']=[names[name] for name in record['continuation_waits_for']]
    if decisions:
        audit.emit('core_staging','Interleaved outboard branches with their required core height',data={'stages':decisions})
        audit.set_state('core_staging',decisions)
    return output
