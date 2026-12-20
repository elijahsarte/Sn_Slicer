"""Independent separating planes for the two disputed .116 nozzle poses.

Run from the repository root with python -m tools.Examples.check_stress04_clearance.
This checks only the recorded bead solids and cone at isolated endpoints.
"""
import json
from pathlib import Path

import numpy as np

from sn_slicer.config import Machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import transform_points


def projection_gap(center, axes, half, direction, radius, height):
    """Minimum bead projection minus maximum closed-cone projection."""
    unit = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
    cone = np.maximum(0., height*unit[..., 2]+radius*np.linalg.norm(unit[..., :2], axis=-1))
    local = np.einsum('...i,...ij->...j', unit, axes)
    extent = (half[..., 0]*abs(local[..., 0])
              + half[..., 1]*np.linalg.norm(local[..., :2], axis=-1)
              + half[..., 2]*abs(local[..., 2]))
    return np.sum(center*unit, axis=-1)-extent-cone


def verify(indices=(1, 2)):
    base = Path(__file__).resolve().parents[2]/'tests/Examples/fixtures'
    name = 'stress04_edge18_material_order_v125'
    record = json.loads((base/f'{name}.json').read_text())
    machine = Machine.model_validate(record['machine'])
    kinematics = Kinematics(machine)
    geometry = next(c.geometry for c in machine.components if c.name == machine.tool)
    assert geometry.kind == 'cone'
    radius, height = geometry.radius, geometry.height
    apex = np.asarray(geometry.offset)-[0.,0.,height]
    with np.load(base/f'{name}.npz') as data:
        centers, axes, halves, joints = (data[k] for k in
            ('bead_centers','bead_axes','bead_halves','joints'))
    assert len(centers) == record['terminal_sizes'][1]
    for i in indices:
        pose = kinematics.forward(joints[i])
        matrix = np.linalg.inv(pose.frames[machine.tool]) @ pose.frames[machine.bed]
        c = transform_points(matrix, centers)-apex
        a = matrix[:3,:3] @ axes
        r = np.linalg.norm(c[:,:2], axis=1)
        slope = radius/height
        z = np.clip((slope*r+c[:,2])/(1+slope*slope), 0., height)
        radial = c[:,:2]/np.maximum(r[:,None],1e-20)
        directions = c-np.column_stack((radial*(z*slope)[:,None],z))
        gaps = projection_gap(c,a,halves,directions,radius,height)
        # Each sampled direction is a candidate separating plane. Only
        # a verified full-solid projection gap certifies separation.
        angle = np.arange(8192)*2*np.pi/8192
        side = np.column_stack((np.cos(angle),np.sin(angle),np.full(len(angle),-slope)))
        for j in np.flatnonzero(gaps <= machine.clearance):
            gaps[j] = projection_gap(c[j],a[j],halves[j],side,radius,height).max()
        if not np.all(gaps > machine.clearance+1e-8):
            raise ValueError(f'Unresolved pose {i}, bead {gaps.argmin()}')
        yield i, len(gaps), int(gaps.argmin()), float(gaps.min()), machine.clearance


if __name__ == '__main__':
    for index, count, bead, gap, required in verify():
        print(f'Pose {index} has {count} separating planes. Minimum certified gap '
              f'{gap:.9f} mm at bead {bead}, required {required:g} mm.')
