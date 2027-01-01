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
from .math3d import frame, transform_points, translation
from .proximity import surface_contacts
from .solid_boolean import boolean


def _section_has_rotary_curvature(cross_section, settings):
    """Test shape geometry, not constant-section alone, for curved walls.

    A perfect cross-section invariant holds for both circular rods and
    polygonal prisms. Only geometrically straight-edged boundaries qualify
    as conventional terminal domains; smooth walls remain field domains.
    The contour classifier is evaluated in automatic geometric mode so the
    certificate does not depend on a user's global deposition preference.
    """
    from .contours import classify_contour
    from .geometry import polygons
    return any(classify_contour(np.asarray(ring.coords), "auto",
                                settings.chord_tolerance, settings.smoothing,
                                settings.smoothing_length).curved
               for polygon in polygons(cross_section)
               for ring in [polygon.exterior, *polygon.interiors])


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
        # Axial stages can release a child only at a stage whose top reaches
        # the child's highest support point. A refined final core can be
        # shorter than the base core used to attach outer branches, so a
        # child's support points may lie above node.mesh's top (or below its
        # bottom). Such a node cannot be certified as an axial staging tree;
        # decline staging and let build() keep the whole node and attach its
        # children unchanged instead of failing after partial splitting.
        outside={name:span for name,span in spans.items()
                 if span[0]<low-tolerance or span[1]>high+tolerance}
        if outside:
            audit.emit('core_staging_declined',
                       'Retained the original core because a child attachment lies outside its axial bounds',
                       data={'chunk': node.id, 'low': float(low), 'high': float(high),
                             'reason': 'child_support_outside_parent',
                             'outside_spans': {name: list(span) for name,span in outside.items()}})
            return None, spans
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

    def terminal_prismatic_partition(node, attached):
        """Extract a certified prismatic tip along its own build direction.

        The existing chunk frame is chosen for the *branch's* substrate, not
        necessarily for a prismatic tip that turns sideways. Examine all six
        signed directions and extreme cap normals, transform the exact surface
        into each chart, and apply the identical cross-section certificate.
        The supporting branch always retains its original field/frame. No
        assumed primitive, machine-axis name, or model-specific threshold is
        used. A failed proof simply leaves the original chunk unchanged.
        """
        if attached or node.parent is None or node.depth >= settings.max_chunk_depth:
            return None
        from .preparation import classify_chunk
        if not classify_chunk(node,settings)['field']:
            return None
        from .homogeneity import homogeneous_regions
        from .subdomain_split import terminal_cap_directions, terminal_prism_cut
        height=float(settings.layer_height)
        surface_tol=min(1e-6,settings.chord_tolerance*1e-3)
        # Rows map old local xyz to the candidate's xyz. Every rotation is
        # proper (determinant +1), so watertight volume winding is preserved.
        frames = (
            ('+Z', ((1,0,0),(0,1,0),(0,0,1))),
            ('+X', ((0,1,0),(0,0,1),(1,0,0))),
            ('-X', ((0,-1,0),(0,0,1),(-1,0,0))),
            ('+Y', ((0,0,1),(1,0,0),(0,1,0))),
            ('-Y', ((0,0,1),(-1,0,0),(0,-1,0))),
            ('-Z', ((-1,0,0),(0,1,0),(0,0,-1))),
        )
        cap_normals = terminal_cap_directions(node.mesh, [np.asarray(rows[2]) for _, rows in frames], surface_tol)
        candidates = (*frames, *((normal.tolist(), frame(np.zeros(3), normal)[:3, :3].T) for normal in cap_normals))
        for direction, rows in candidates:
            audit.checkpoint()
            rotation=np.asarray(rows,dtype=float)
            oriented=node.mesh.copy()
            oriented.vertices=np.asarray(node.mesh.vertices)@rotation.T
            if not oriented.is_volume:
                continue
            low,high=map(float,oriented.bounds[:,2])
            support=np.asarray(node.support_points,dtype=float)@rotation.T
            try:
                regions=homogeneous_regions(oriented,settings,audit)
            except PlanningError as exc:
                if exc.code != 'OPEN_CONTOUR':
                    raise
                audit.emit('terminal_prism_declined', 'Terminal proposal has an open section',
                           level='DEBUG', data={'chunk': node.id, 'direction': direction, 'details': exc.details})
                continue
            selected=terminal_prism_cut(regions,(low,high),support,height,surface_tol)
            if selected is None:
                continue
            region,cut=selected
            # Constant cross-section alone is not a conventional-motion
            # certificate: a circular rod is homogeneous along its axis too.
            # Inspect the exact certified tip section and retain rotation-
            # field treatment when the section contains coherent curvature.
            # This is independent of box/cylinder identity or chunk names.
            from .geometry import section
            sample=cut+min(height*.5,(float(region.top)-cut)*.5)
            try:
                tip_section=section(oriented,sample)
            except PlanningError as exc:
                if exc.code != 'OPEN_CONTOUR':
                    raise
                audit.emit('terminal_prism_declined', 'Terminal proposal has an open section',
                           level='DEBUG', data={'chunk': node.id, 'direction': direction, 'details': exc.details})
                continue
            if tip_section.is_empty or _section_has_rotary_curvature(tip_section,settings):
                continue
            margin=max(1.,settings.line_width*2)
            slab=trimesh.creation.box([*(oriented.extents[:2]+2*margin),
                                        cut-low+margin])
            slab.apply_translation([*oriented.bounds.mean(axis=0)[:2],
                                    (low-margin+cut)/2])
            try:
                lower_oriented=boolean([oriented,slab],'intersection')
                upper_oriented=boolean([oriented,slab],'difference')
            except (ValueError,RuntimeError) as exc:
                audit.emit('terminal_prism_declined','Exact internal cut unavailable',
                           level='DEBUG',data={'chunk':node.id,
                                               'direction':direction,'reason':str(exc)})
                continue
            bound=max(1e-6,abs(node.mesh.volume)*1e-8)
            if (not lower_oriented.is_volume or not upper_oriented.is_volume
                    or min(lower_oriented.volume,upper_oriented.volume)<settings.minimum_chunk_volume
                    or abs(lower_oriented.volume+upper_oriented.volume-node.mesh.volume)>bound
                    or len(lower_oriented.split())!=1 or len(upper_oriented.split())!=1):
                continue
            # The original supporting surface must remain with the branch.
            # A separate prismatic tip is supported by the exact cut cap.
            lower=lower_oriented.copy()
            matrix=np.eye(4);matrix[:3,:3]=rotation.T
            lower.apply_transform(matrix)
            # The old attachment lies strictly below the selected plane by
            # at least half a deposition layer (terminal_prism_cut). Exact
            # lower = original ∩ halfspace therefore preserves that entire
            # contact patch without a second expensive spatial-index query.
            upper=upper_oriented.copy()
            upper.apply_translation([0.,0.,-cut])
            cap=upper.vertices[np.abs(upper.vertices[:,2])<=max(tolerance,1e-6)]
            if len(cap)<3:
                continue
            upper_transform=matrix.copy()
            upper_transform[:3,3]=rotation.T@[0.,0.,cut]
            context=oriented.copy()
            context.apply_translation([0.,0.,-cut])
            audit.emit('terminal_prism_split',
                       'Separated a certified terminal prism along its own signed attachment direction',
                       data={'chunk':node.id,'direction':direction,'cut_local_mm':cut,
                             'constant_section_start_mm':region.bottom,
                             'constant_section_end_mm':region.top,
                             'support_volume_mm3':float(lower.volume),
                             'prism_volume_mm3':float(upper.volume),
                             'original_volume_mm3':float(node.mesh.volume),
                             'geometry_changed':False,
                             'contact_type':'exact planar internal cut'})
            return {'support':lower,'tip':upper,'tip_rotation':upper_transform,
                    'tip_support':cap,'tip_context':context,'direction':direction,
                    'cut':cut}
        return None

    def make(node,mesh,to_part,parent,parent_part,support,depth,name,*,preserve_substrate=False,**extra):
        part=mesh.copy();part.apply_transform(to_part)
        substrate=None
        preserve = preserve_substrate and node.substrate is not None
        if not preserve and parent_part is not None and node.substrate is not None and len(support):
            # A staged parent slab or refined parent part can omit surfaces
            # that still exist in the child's certified attachment (for
            # example a sibling branch deposited before this child). Keep the
            # original local substrate if the rebuilt one loses support points.
            rebuilt = parent_part.copy(); rebuilt.apply_transform(np.linalg.inv(to_part))
            tolerance = min(1e-6, settings.chord_tolerance*1e-3)
            points = np.asarray(support, dtype=float)
            original_hits = int(surface_contacts(node.substrate, points, tolerance,
                                                  audit.checkpoint, inclusive=True).sum())
            rebuilt_hits = int(surface_contacts(rebuilt, points, tolerance,
                                                audit.checkpoint, inclusive=True).sum())
            preserve = original_hits > rebuilt_hits
        if preserve:
            # An unchanged parent keeps the exact saved local substrate; a
            # staged parent preserves it only when the replacement lost real
            # support contact and the saved surface remains the actual support.
            substrate=node.substrate.copy()
        elif parent_part is not None:
            substrate=parent_part.copy();substrate.apply_transform(np.linalg.inv(to_part))
        return Chunk(name,mesh,to_part,parent,support,depth,part_mesh=part,substrate=substrate,
                     source_id=node.id,**extra)

    def build(node,parent=None,parent_part=None,depth=0,parent_preserves_contact=False):
        attached=children[node.id]
        parts,spans=partition(node,attached)
        if parts is None:
            terminal=terminal_prismatic_partition(node,attached)
            if terminal is not None:
                # The branch and tip are different local build charts. Only
                # the prismatic tip inherits the new planar pseudo-bed;
                # leaving the branch's source frame intact preserves its
                # rotary-field mapping and its original parent contact.
                base=make(node,terminal['support'],node.to_part.copy(),
                          parent,parent_part,node.support_points.copy(),depth,
                          f'{node.id}.terminal-support',after=node.after,
                          preserve_substrate=parent_preserves_contact,
                          # Only an axial +Z cut creates a new local top. A
                          # transverse tip must not suppress the branch's real
                          # upper skin or change the curved field's build axis.
                          internal_top=terminal['direction']=='+Z',
                          skin_context=node.mesh.copy())
                tip_frame=node.to_part@terminal['tip_rotation']
                tip=make(node,terminal['tip'],tip_frame,
                         base.id,base.part_mesh,terminal['tip_support'],depth+1,
                         f'{node.id}.terminal-prism',internal_bottom=True,
                         skin_context=terminal['tip_context'])
                output.extend([base,tip])
                decisions.append({'source_chunk':node.id,'stage':base.id,
                                  'terminal_prism':tip.id,
                                  'direction':terminal['direction'],
                                  'cut':terminal['cut'],
                                  'released':[tip.id],
                                  'continuation_waits_for':[]})
                return
        if parts is None:
            # This node keeps its geometry. Its children's original local
            # substrates remain exact for the same parent surface; rebuilding
            # them from a refined world part can lose shared faces.
            stage=make(node,node.mesh.copy(),node.to_part.copy(),parent,parent_part,node.support_points.copy(),depth,node.id,
                       after=node.after,preserve_substrate=parent_preserves_contact)
            output.append(stage)
            for child in attached:build(child,stage.id,stage.part_mesh,depth+1,parent_preserves_contact=True)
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
                       f'{node.id}.stage-{index+1:02d}',after=tuple(node.after)+tuple(after),internal_bottom=index>0,
                       internal_top=index+1<len(parts),layer_offset=int(round((bottom-parts[0][0])/settings.layer_height)),
                       skin_context=context)
            output.append(stage);before=len(output)
            for child in attached:
                if child.id in released or spans[child.id][1]>top+tolerance:continue
                if spans[child.id][0]<bottom-tolerance:
                    raise PlanningError('CORE_STAGE_ATTACHMENT','A child attachment crosses an axial stage boundary',chunk=child.id,
                                        phase='geometry_preparation',machine_printability='undetermined')
                build(child,stage.id,stage.part_mesh,stage.depth+1,parent_preserves_contact=False);released.add(child.id)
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
        if 'terminal_prism' in record:
            record['terminal_prism']=names[record['terminal_prism']]
    if decisions:
        audit.emit('core_staging','Interleaved outboard branches with their required core height',data={'stages':decisions})
        # Staging also works with minimal audit sinks used by offline analysis
        # and geometry-only clients; saving resumable state is supported only
        # by full run auditors.
        if hasattr(audit, 'set_state'):
            audit.set_state('core_staging',decisions)
    return output
