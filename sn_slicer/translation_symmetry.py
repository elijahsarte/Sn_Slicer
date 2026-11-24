"""Exact topology certificate for XYZ carriage translation equivariance.

This analysis is independent of the GUI, collision engine, and cached geometry.
"""

def certified_xyz_carriage_equivariance(kin):
    """Prove an upstream XYZ carriage remains a *pure translation*.

    This is an algebraic, topology-based sufficiency certificate, not an IK
    sample: the first three q-dependent operations must be the exact global
    XYZ translations on a nested tool-carriage chain, with no other axes
    acting at or above those carriage nodes. Arbitrary additional tool/bed
    axes and descendant component attachments are allowed; they keep their
    original machine definitions and limits. Unsupported topologies use the
    unrestricted planner instead of silently assuming a Cartesian machine.
    """
    from .config import default_machine
    machine = kin.machine
    if len(machine.axes) < 3:
        return False
    reference = default_machine()
    for axis, expected in zip(machine.axes[:3], reference.axes[:3]):
        if (axis.component != expected.component or axis.unit != expected.unit or
                [t.model_dump() for t in axis.transforms] !=
                [t.model_dump() for t in expected.transforms]):
            return False
    components = {c.name: c for c in machine.components}
    chain = ('carriage_x', 'carriage_y', 'carriage_z')
    if any(name not in components for name in chain):
        return False
    if any(components[name].parent != parent for name,parent in
           (('carriage_x','world'),('carriage_y','carriage_x'),('carriage_z','carriage_y'))):
        return False
    # The carriage translations must affect the tool but not the bed.
    def ancestry(name):
        visited = set()
        while name != 'world':
            if name not in components or name in visited:
                return None
            visited.add(name)
            name = components[name].parent
        return visited
    tool = ancestry(machine.tool)
    bed = ancestry(machine.bed)
    if tool is None or bed is None or not set(chain).issubset(tool) or set(chain) & bed:
        return False
    # A later q-dependent operation on any carriage would invalidate the
    # constant world-X/Y/Z displacement of its descendants.
    if any(a.component in chain for a in machine.axes[3:]):
        return False
    # The XYZ axes may be translated in arbitrary independent machines in
    # other ways, but only this closed-form family has this shortcut proof.
    return True

