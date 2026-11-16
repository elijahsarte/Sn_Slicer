"""Editor diagnostics over the existing component graph and collision engine.

These checks find counterexamples, not a continuous-motion or structural proof.
Parent attachment and forward kinematics remain owned by Machine/Kinematics.
"""
from dataclasses import asdict, dataclass, field
from itertools import combinations, product
import hashlib
import json

import numpy as np

from .collision import CollisionWorld, box_overlap
from .config import Settings
import trimesh
from .geometry import geometry_mesh
from .kinematics import Kinematics
from .math3d import transform_points


def machine_key(machine):
    return hashlib.sha256(machine.model_dump_json().encode()).hexdigest()


@dataclass
class MachineIssue:
    code: str
    message: str
    components: tuple = ()
    motion: str = ""
    joints: dict = field(default_factory=dict)

    @property
    def severity(self):
        return "fatal" if self.code in {"ATTACHMENT_GAP", "POSSIBLE_DETACHMENT", "INVALID_MACHINE", "TRANSFORM_DOMAIN", "MOTION_DOMAIN", "ROTATION_AXIS_ZERO", "NONFINITE_POSE"} else "warning"

    @property
    def key(self):
        return self.code, tuple(sorted(self.components)), self.motion


@dataclass
class MachineReport:
    fingerprint: str
    issues: list = field(default_factory=list)
    checked_poses: int = 0
    coverage: str = "Home, individual axis ranges, pairwise limit combinations, and simultaneous range samples."
    limited: bool = False
    machine: dict = field(default_factory=dict)

    def to_dict(self):
        data=asdict(self)
        for entry, issue in zip(data["issues"],self.issues): entry["severity"]=issue.severity
        return data

    def text(self):
        lines = [f"Checked {self.checked_poses} poses.", self.coverage,
                 "Sampled conservative geometry checks; this is not continuous clearance or physical joint certification.", ""]
        for issue in self.issues:
            lines.extend([f"{issue.severity.upper()} / {issue.code}: {issue.message}", f"Motion: {issue.motion or 'home'}",
                          "Joints: "+json.dumps(issue.joints), ""])
        return "\n".join(lines)


class MachineInspector:
    def __init__(self, machine, checkpoint=lambda: None):
        self.machine = machine
        self.kin = Kinematics(machine)
        self.checkpoint = checkpoint
        # check_pose reuses the slicer's component collision predicates.
        self.world = CollisionWorld(self.kin, Settings(record_state=False), None)
        self.components = {c.name: c for c in machine.components}
        self.meshes = dict(self.world.meshes)
        self.bounds = dict(self.world.bounds)
        for c in machine.components:
            checkpoint()
            if c.geometry.kind != "none" and c.name not in self.bounds:
                self.meshes[c.name] = geometry_mesh(c.geometry)
                self.bounds[c.name] = self.meshes[c.name].bounds
        self.home = self.kin.forward(self.kin.home)
        self.connections = {}
        for child in machine.components:
            if child.name not in self.bounds:
                continue
            parent = child.parent
            while parent != "world" and parent not in self.bounds:
                parent = self.components[parent].parent
            if parent != "world":
                self.connections[tuple(sorted((parent, child.name)))] = "declared"
        # Existing adjacent siblings can share a virtual carriage. If their
        # relative motion later separates their envelopes, flag the missing
        # modeled connection, without silently changing their parent relation.
        for a, b in combinations(self.bounds, 2):
            ca, cb = self.components[a], self.components[b]
            shared = set(self.ancestors(a)) & set(self.ancestors(b)) - {"world"}
            excluded = b in ca.ignore_collisions_with or a in cb.ignore_collisions_with
            if (shared or excluded) and self.gap(self.home, a, b) <= self.contact_tolerance:
                self.connections.setdefault(tuple(sorted((a, b))), "adjacent at home")
        for component in machine.components:
            for target in component.attachments:
                if target != "world" and component.name in self.bounds and target in self.bounds:
                    self.connections[tuple(sorted((component.name,target)))] = "declared"
        self.contacts = {}
        for pair in self.connections:
            a,b=pair
            # Track actual home contact surfaces, not a rigid point identity:
            # a nozzle may swivel or slide while its base remains in contact.
            for source,target in ((a,b),(b,a)):
                vertices=self.meshes[source].vertices
                if len(vertices)>256: vertices=vertices[np.linspace(0,len(vertices)-1,256).astype(int)]
                local=transform_points(np.linalg.solve(self.home.frames[target],self.home.frames[source]),vertices)
                _,distance,_=trimesh.proximity.closest_point(self.meshes[target],local)
                anchors=vertices[distance<=self.contact_tolerance]
                if len(anchors):
                    self.contacts[pair]=(source,target,anchors[::max(1,int(np.ceil(len(anchors)/16)))])
                    break
        self.home_overlap = {pair: self.overlap(self.home, *pair) for pair in self.connections}

    @property
    def contact_tolerance(self):
        # A collision safety margin must not hide a separated attachment.
        return .01

    def ancestors(self, name):
        result = []
        while name != "world":
            result.append(name)
            name = self.components[name].parent
        return result+["world"]

    def box(self, pose, name):
        bounds, matrix = self.bounds[name], pose.frames[name]
        return transform_points(matrix, bounds.mean(axis=0)), matrix[:3, :3], (bounds[1]-bounds[0])/2

    def gap(self, pose, a, b):
        # Separation of enclosing world boxes is a lower bound on the gap.
        boxes = []
        for name in (a, b):
            center, axes, half = self.box(pose, name)
            extent = np.abs(axes) @ half
            boxes.append((center-extent, center+extent))
        separation = np.maximum(np.maximum(boxes[0][0]-boxes[1][1], boxes[1][0]-boxes[0][1]), 0)
        return float(np.linalg.norm(separation))

    def overlap(self, pose, a, b):
        # Shrink very slightly to distinguish intended joint contact from
        # penetrating envelopes. This is the existing oriented-box predicate.
        aa, bb = self.box(pose, a), self.box(pose, b)
        margin = -min(1e-5, float(min(aa[2].min(), bb[2].min()))*.01)
        return box_overlap(*aa, *bb, margin)

    def inspect_pose(self, q, motion=""):
        self.checkpoint()
        pose = self.kin.forward(q)
        if any(not np.isfinite(matrix).all() for matrix in pose.frames.values()):
            raise ValueError("A component transform produced a nonfinite pose")
        joints = {axis.name: float(value) for axis, value in zip(self.machine.axes, q)}
        issues = []
        collision = self.world.check_pose(pose)
        if not collision.clear:
            issues.append(MachineIssue("COMPONENT_COLLISION",
                f"Potential collision between {collision.pair[0]} and {collision.pair[1]}: {collision.reason}.",
                collision.pair, motion, joints))
        for pair, relation in self.connections.items():
            a, b = pair
            gap = self.gap(pose, a, b)
            if gap > self.contact_tolerance:
                issues.append(MachineIssue("ATTACHMENT_GAP" if relation == "declared" else "POSSIBLE_DETACHMENT",
                    f"{a} and {b} ({relation}) have separated geometry envelopes by at least {gap:.3f} mm. "
                    "Check Attached to, the joint pivot and offsets, or model the missing connector.",
                    pair, motion, joints))
            relative = np.linalg.solve(pose.frames[a], pose.frames[b])
            home_relative = np.linalg.solve(self.home.frames[a], self.home.frames[b])
            changed = not np.allclose(relative, home_relative, atol=1e-7, rtol=1e-9)
            if changed and gap <= self.contact_tolerance and pair in self.contacts:
                source,target,anchors=self.contacts[pair]
                local=transform_points(np.linalg.solve(pose.frames[target],pose.frames[source]),anchors)
                _,distance,_=trimesh.proximity.closest_point(self.meshes[target],local)
                # Interpenetration is a collision warning, not detachment.
                inside=self.meshes[target].contains(local)
                if np.all(distance>self.contact_tolerance) and not inside.any():
                    issues.append(MachineIssue("ATTACHMENT_GAP",f"The contact surface connecting {source} to {target} is completely separated. Correct the joint pivot, attachment or motion.",pair,motion,joints))
            if changed and self.overlap(pose, a, b):
                issues.append(MachineIssue("ARTICULATION_CLEARANCE" if self.home_overlap[pair] else "JOINT_INTERFERENCE",
                    f"{a} and {b} move relative to each other inside overlapping envelopes. "
                    "Their joint/contact exemption does not establish articulation clearance.",
                    pair, motion, joints))
        return issues


def verify_machine(machine, checkpoint=lambda: None, sample_budget=2400, per_axis_limit=361):
    report = MachineReport(machine_key(machine), machine=machine.model_dump())
    for axis in machine.axes:
        if (axis.unit == "mm" and len(axis.transforms) == 1
                and axis.transforms[0].kind == "rotate" and axis.transforms[0].amount == "q"):
            report.issues.append(MachineIssue(
                "ROTATION_UNIT",
                f"{axis.name} directly uses q as a rotation angle but its unit is mm. "
                "Check whether its unit should be deg. This setting affects motion sampling "
                "and eligibility for analytic inverse kinematics.",
                components=(axis.component,), motion=axis.name))
    inspector = MachineInspector(machine, checkpoint)
    seen, poses = set(), set()

    def check(q, motion):
        checkpoint()
        if len(poses) >= sample_budget:
            report.limited = True
            return False
        q = np.asarray(q, dtype=float)
        signature = q.tobytes()
        if signature in poses:
            return True
        poses.add(signature)
        try:
            issues = inspector.inspect_pose(q, motion)
        except InterruptedError:
            raise
        except Exception as exc:
            issues = [MachineIssue(getattr(exc, "code", "MOTION_DOMAIN"), str(exc), motion=motion,
                                   joints={a.name: float(v) for a, v in zip(machine.axes, q)})]
        for issue in issues:
            if issue.key not in seen:
                seen.add(issue.key); report.issues.append(issue)
        report.checked_poses += 1
        return True

    check(inspector.kin.home, "Home")
    for i, axis in enumerate(machine.axes):
        requested = max(17, int(np.ceil((axis.maximum-axis.minimum)/(3 if axis.unit == "deg" else 1.5)))+1)
        count = min(per_axis_limit, requested)
        for value in np.linspace(axis.minimum, axis.maximum, count):
            q = inspector.kin.home.copy(); q[i] = value
            if not check(q, axis.name):
                break
    for i, j in combinations(range(len(machine.axes)), 2):
        for a, b in product((0., 1.), repeat=2):
            q = inspector.kin.home.copy()
            for index, fraction in ((i, a), (j, b)):
                axis = machine.axes[index]; q[index] = axis.minimum+(axis.maximum-axis.minimum)*fraction
            if not check(q, f"{machine.axes[i].name} + {machine.axes[j].name}"):
                break
        if report.limited:
            break
    for fraction in (0., .25, .5, .75, 1.):
        if not check(inspector.kin.minimum+(inspector.kin.maximum-inspector.kin.minimum)*fraction, "All axes"):
            break
    if report.limited:
        report.issues.append(MachineIssue("VERIFICATION_BUDGET",
            "The pose-check budget was reached. Some axis ranges or combinations remain unchecked."))
    disabled = [c.name for c in machine.components if not c.collision and c.geometry.kind != "none"]
    if disabled:
        report.issues.append(MachineIssue("COLLISION_DISABLED",
            "Collision checking is disabled for: "+", ".join(disabled), tuple(disabled)))
    priority = {"INVALID_MACHINE": 0, "TRANSFORM_DOMAIN": 0, "MOTION_DOMAIN": 0,
                "ATTACHMENT_GAP": 1, "POSSIBLE_DETACHMENT": 1, "JOINT_INTERFERENCE": 2}
    report.issues.sort(key=lambda i: (i.severity != "fatal", priority.get(i.code, 3)))
    return report
