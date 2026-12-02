"""Read-only ahead-of-front instruction-cycle planning for any certified section.

The first *eligible* section need not be printed twice before the machine can
certify repeatable instructions. Build its two parity layers in a private
machine/material state, using the exact normal deposition router (including
rotary joint motion). If the entire translated cycle passes the existing
kinematic, collision and support certificate, publish its first instance and
subsequent copies atomically. A failure restores the untouched path cursor.

No geometric primitive, model name, layer number or intent is special cased.
"""
from __future__ import annotations

from copy import copy
from dataclasses import asdict

import numpy as np

from .audit import PlanningError
from .instruction_blocks import recipe, records
from .instruction_shortcuts import CopyResult, ProofAudit, append_terminal_copy, terminal_cycle_prefix
from .math3d import transform_points
from .support import bead_extent
from .translation_symmetry import certified_xyz_carriage_equivariance


def _private_machine(planner):
    """Fork *every mutable* material/occupancy object before speculative IK.

    Sharing the predecessor's bead list or the spatial index would publish
    virtual material to the live print and make an unsuccessful shortcut
    physically change later ordinary planning.
    """
    from .support import _new_spatial_index
    from .layer_schedule import fork_world
    from .planner import Plan

    speculative = copy(planner)
    speculative.audit = ProofAudit(planner.audit)
    speculative.q = planner.q.copy()
    speculative.current_point = planner.current_point.copy()
    speculative.plan = Plan(planner.plan.machine, planner.plan.settings,
                            planner.plan.source, planner.plan.source_sha256)
    speculative._context = dict(planner._context)
    speculative._path_beads = []
    speculative._path_support = None
    speculative._verify_prefix = None
    speculative._source_calculation = None
    speculative._quality_reported = set(planner._quality_reported)
    speculative._bulk_cycles = []
    speculative._curve = None
    speculative._retracted = planner._retracted
    speculative._fallback_reported = set(planner._fallback_reported)

    support = copy(planner.support)
    support.beads = list(planner.support.beads)
    support._geometry_cache = {'owner': id(support.beads), 'count': 0, 'arrays': None}
    support._bead_limit = None
    support._planar_limits = None
    support.bulk_loading = False
    support.planar_layers = {
        key: {'centerlines': list(value['centerlines']),
              'radii': list(value['radii']), 'tree': None, 'array': None}
        for key, value in planner.support.planar_layers.items()
    }
    def spatial_records():
        for index, (center, axes, half) in enumerate(support.beads):
            extent = bead_extent(axes, half)
            yield index, tuple(center-extent)+tuple(center+extent), None
    support.index = _new_spatial_index(spatial_records())
    support.substrates = list(planner.support.substrates)
    speculative.support = support

    speculative.world = fork_world(planner.world)
    speculative.world.audit = speculative.audit
    if planner.world.has_material_geometry():
        speculative.world.register_material_geometry(support)
    else:
        speculative.world.material_geometry = None
        speculative.world.material_geometry_sphere_count = -1
    return speculative


def _first_two_layers(current, cursor, last_layer, audit, items=None, extra=None):
    """Read only the complete, next TWO parity layers and one lookahead.

    Restoration on decline is the caller's responsibility. All consumed path
    indices are immutable and are returned in their canonical stream order.
    """
    first = current[1][0].layer
    if first + 3 > last_layer:
        raise ValueError('Not enough uncommitted layers for a repeating two-layer cycle')
    if items is None:
        items = [current]
    if extra is None:
        extra = []
    try:
        while True:
            audit.checkpoint()
            item = next(cursor)
            if item[1][0].layer >= first+2:
                extra.append(item)
                break
            items.append(item)
            if len(items)>4000:
                raise ValueError('Two-layer source exceeds the bounded path count')
    except StopIteration as exc:
        raise ValueError('Source does not contain two complete layers') from exc
    if not any(item[1][0].layer==first+1 for item in items):
        raise ValueError('Second parity layer is absent')
    return items, extra


def _new_cycle(shortcuts, items, region):
    """Use ordinary checked deposition on a private snapshot, never on live p."""
    real = shortcuts.planner
    virtual = _private_machine(real)
    material_area = np.pi*(real.machine.filament_diameter/2)**2
    shapes = {}
    for path_index, (path, mapped) in items:
        real.audit.checkpoint()
        virtual._context['chunk'] = shortcuts.chunk.id
        if not virtual._plan_path(shortcuts.chunk, path, mapped, material_area, path_index):
            raise ValueError('A source path has no printable deposition program')
        shapes.update({int(i): (float(height), float(width))
                       for i, height, width in virtual._path_beads})
        if path.layer == region.first_layer:
            shortcuts._first_parity_fallbacks = virtual.fallback_count-real.fallback_count
    source = list(virtual.plan.instructions)
    if not source or not shapes:
        raise ValueError('Speculative source contains no deposited material')
    # Reuse the exact old cycle-closure router, but against the isolated state
    # AFTER both parity layers are virtually printed. The transition is
    # therefore checked against those layers before it can be copied.
    virtual_shortcuts = copy(shortcuts)
    virtual_shortcuts.planner = virtual
    closure = virtual_shortcuts._close_cycle(source, 2*real.settings.layer_height)
    commands = [*source, *closure]
    if len(commands)>4000:
        raise ValueError('Speculative instruction source exceeds the command budget')
    # Preserve the normal planner's fallback accounting. Speculation may
    # legitimately choose conventional motions; those remain available and
    # their accepted decisions must not disappear from the saved statistics.
    fallbacks = virtual.fallback_count - real.fallback_count
    return commands, shapes, len(source), fallbacks


def _commit(shortcuts, region, items, certificate, repeats, height, fallbacks=0, *, tail=0):
    """Apply the whole verified joint program and all material before display.

    The caller has consumed two source layers from the cursor. The actual
    source instructions are not printed yet, so first_copy=0 (not 1).
    """
    from .planner import Instruction
    p = shortcuts.planner
    first = region.first_layer
    start = len(p.plan.instructions)
    block = recipe(certificate.commands, repeats, height, 0, 2,
                   timing_guard=True, point_axis=shortcuts.axis,
                   joint_axis=shortcuts.joint_axis)
    expanded = [Instruction(**record) for record in records(block)]
    # All certificates and output-size checks have already succeeded. A
    # record/replay storage error propagates; never quietly retry a partially
    # committed instruction block as ordinary deposition.
    material_start = len(p.world.centers)
    bead_start = len(p.support.beads)
    p.plan.instructions.extend(expanded)
    for index, (points, normals) in certificate.traces.items():
        p.audit.checkpoint()
        thickness, width = certificate.shapes[index]
        p._deposit_trace(points, normals, thickness, width, affine=False)
    if repeats>1:
        offsets = np.arange(1, repeats)[:, None]*height*shortcuts.axis
        p.world.copy_material(material_start, offsets)
        p.support.copy_material(bead_start, offsets)
        if p.world.material_geometry is p.support:
            p.world.register_material_geometry(p.support)
    final = expanded[-1]
    p.q = np.asarray(final.joints)
    p.current_point = np.asarray(final.point)
    p._context.update(layer=final.layer, role=final.role)
    p._retracted = shortcuts.retracted
    p._target_start_normal = np.asarray(final.normal).copy()
    p._field_active = False
    p._contour_fallback = False
    p._bulk_cycles.append((start, len(p.plan.instructions), block))
    copied_shapes = [[start+j*len(certificate.commands)+i, thickness, width]
                     for j in range(repeats)
                     for i, (thickness, width) in certificate.shapes.items()]
    last_index = items[0][0]+(len(items)*repeats)-1
    final_layer = first+2*repeats-1
    previous = np.asarray(items[-1][1][0].points[-1]) + [0., 0., (repeats-1)*height]
    path_block = {'chunk': shortcuts.chunk.id,
                  'first_contour': items[0][0], 'last_contour': last_index,
                  'first_layer': first, 'last_layer': final_layer,
                  'path_count': repeats*len(items),
                  'region': getattr(region, 'source_record', region.record()),
                  'previous': previous.tolist(),
                  'last_role': items[-1][1][0].role}
    p.fallback_count += repeats*fallbacks
    p.plan.stats['shortcut_instructions'] = p.plan.stats.get('shortcut_instructions',0)+len(expanded)
    p.plan.stats['shortcut_layers'] = p.plan.stats.get('shortcut_layers',0)+2*repeats
    p.audit.set_state('planner', {'joints':p.q,'point':p.current_point,'context':p._context,
                                  'retracted':p._retracted,'field_active':False,
                                  'contour_fallback':False,'instruction_count':len(p.plan.instructions)})
    p.audit.emit('instruction_shortcut', 'Certified both parity layers with the normal machine planner in isolation',
                 data={'region':region.record(),'template_layers':[first,first+1],
                       'virtual_source_instructions':len(certificate.commands),
                       'committed_repeated_cycles':repeats,
                       'committed_layers':2*repeats,
                       'copied_fallback_decisions':repeats*fallbacks,
                       'modes': sorted(set(c.mode for c in certificate.commands if c.kind=='extrude')),
                       'certificate':'original rotary/kinematic/machine/material cycle proof'},
                 level='INFO')
    p.audit.emit('instruction_cycle', 'Committed the isolated two-parity instruction cycle and its copies',
                 data={'start_index':start,'count':len(expanded),'block':block},
                 visual={'instruction':asdict(final)})
    if tail:
        first_items = [item for item in items if item[1][0].layer == first]
        end_path = first_items[-1][1][0]
        copied_shapes.extend(append_terminal_copy(p, certificate.commands[:tail], certificate.traces,
                                                   certificate.shapes, repeats, height,
                                                   shortcuts.axis, shortcuts.joint_axis))
        p.fallback_count += getattr(shortcuts,'_first_parity_fallbacks',0)
        path_block.update(last_layer=final_layer+1, last_contour=last_index+len(first_items),
                          path_count=path_block['path_count']+len(first_items),
                          previous=(end_path.points[-1]+[0.,0.,repeats*height]).tolist(),
                          last_role=end_path.role)
    return CopyResult([], copied_shapes, path_block)


def try_speculative(shortcuts, current, cursor, *, template=None, region_override=None):
    """Try at the FIRST eligible layer, with no real two-layer warm-up."""
    p = shortcuts.planner
    if (not shortcuts.eligible() or not cursor.can_skip or p._retracted
            or p.settings.instruction_shortcut_version<6
            or not certified_xyz_carriage_equivariance(p.kinematics)):
        if template is not None:
            cursor.restore(template[0][1:]+template[1])
        return None
    region = region_override or next((r for r in [*shortcuts.chunk.homogeneity,
                              *shortcuts.retry_regions.values()]
                   if r.first_layer==current[1][0].layer
                   and r.first_layer not in shortcuts.speculative_attempted), None)
    if region is None or region.last_layer-region.first_layer+1<4:
        if template is not None:
            cursor.restore(template[0][1:]+template[1])
        return None
    shortcuts.speculative_attempted.add(region.first_layer)
    # The original template has not been printed. Its starting pose and
    # already-deposited material are exactly the live state at this boundary.
    shortcuts.q0 = p.q.copy()
    shortcuts.point0 = p.current_point.copy()
    shortcuts.retracted = p._retracted
    shortcuts.material_start = len(p.world.centers)
    shortcuts.support_start = len(p.support.beads)
    shortcuts.prefix_top = (-np.inf if p.world.material_bounds is None else
                            shortcuts._project_bounds(p.world.material_bounds)[1])
    shortcuts.joint_axis[:] = 0.
    shortcuts.joint_axis[:3] = (p.kinematics.forward(p.q).frames[p.machine.bed][:3, :3]
                                @ shortcuts.axis)
    collected, extra = template if template is not None else ([current], [])
    try:
        if template is None:
            _first_two_layers(current, cursor, region.last_layer, p.audit, collected, extra)
        count = (region.last_layer-region.first_layer+1)//2
        height = 2*p.settings.layer_height
        # Two complete geometric parity layers are planned only once. Give
        # that bounded certificate enough time for both ordinary-motion
        # searches; the single-arrival budget is not a two-layer budget.
        budget = max(p.settings.arrival_time_limit,
                     2*p.settings.arrival_time_limit+p.settings.segment_time_limit)
        with p.audit.deadline(budget,
                              operation='speculative_two_parity_shortcut'):
            commands, shapes, source_end, fallbacks = _new_cycle(shortcuts, collected, region)
            args = dict(_commands=commands, _shapes=shapes,
                        _origins=list(range(len(commands))), _source_end=source_end)
            tail = 0
            if (p.settings.instruction_shortcut_version >= 7 and
                    (region.last_layer-region.first_layer+1)%2):
                try:
                    proof = shortcuts._certify_cycle(count, height, region, **args)
                    tail = terminal_cycle_prefix(proof.commands, region.first_layer)
                except (ValueError, PlanningError) as exc:
                    if isinstance(exc,PlanningError) and exc.code in ('CANCELLED','LOG_STORAGE','DISPLAY_STORAGE'):
                        raise
                    tail = 0
            if not tail:
                proof = shortcuts._certify_cycle(count-1, height, region, **args)
        if not shortcuts.eligible():
            raise ValueError('Shortcut option changed during speculative certification')
    except (ValueError, PlanningError, StopIteration, RuntimeError) as exc:
        cursor.restore(collected[1:]+extra)
        if isinstance(exc, PlanningError) and exc.code in ('CANCELLED','LOG_STORAGE','DISPLAY_STORAGE'):
            raise
        shortcuts.retry_after_material_collision(region, str(exc), next_layer=region.first_layer+2)
        p.audit.emit('speculative_shortcut_declined',
                     'Two-parity rotary-capable shortcut unavailable; ordinary planner remains enabled',
                     level='WARNING', data={'chunk':shortcuts.chunk.id, 'first_layer':region.first_layer,
                                          'reason':str(exc)})
        return None
    # A proof has succeeded and produced all first-cycle and repeated machine
    # instructions. No speculative state is installed in the real machine
    # until this exact commit boundary.
    with p.audit.transaction():
        result = (_commit(shortcuts, region, collected, proof, count, height, fallbacks, tail=tail)
                  if tail else _commit(shortcuts, region, collected, proof, count, height, fallbacks))
    block = result.path_block
    cursor.source.skip_layers(block['last_layer'], block['path_count']-len(collected), block['previous'])
    cursor.index = block['last_contour']+1
    return result
