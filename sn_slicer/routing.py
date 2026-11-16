"""Deterministic, bounded bidirectional configuration-space travel search."""
import numpy as np


def find_route(kinematics, world, start, goal, contact, budget, audit):
    """RRT-Connect fallback after direct/lifted/parked routes fail.

    Every accepted edge uses the same sampled collision checker as all other
    motion. This is a feasible-route search, not a global optimality proof.
    """
    if budget <= 0:
        return None
    rng = np.random.default_rng(713)
    scale = np.where(kinematics.rotary, 18., 20.)
    trees = [([np.array(start, copy=True)], [-1]), ([np.array(goal, copy=True)], [-1])]
    audit.emit("route_search", "Searching alternate joint-space travel routes", data={"sample_budget": budget})

    def extend(tree, target):
        nodes, parents = tree
        distance = np.linalg.norm((np.asarray(nodes)-target)/scale, axis=1)
        near = int(np.argmin(distance))
        if distance[near] < 1e-8:
            return near, True
        q = nodes[near]+(target-nodes[near])/max(1., distance[near])
        if not world.sweep(nodes[near], q, contact, travel=True).clear:
            return None, False
        nodes.append(q); parents.append(near)
        return len(nodes)-1, distance[near] <= 1

    def branch(tree, index):
        result = []
        while index >= 0:
            result.append(tree[0][index]); index = tree[1][index]
        return result[::-1]

    for iteration in range(budget):
        audit.checkpoint()
        a, b = iteration % 2, 1-iteration % 2
        target = trees[b][0][0] if rng.random() < .25 else rng.uniform(kinematics.minimum, kinematics.maximum)
        index_a, _ = extend(trees[a], target)
        if index_a is None:
            continue
        meeting = trees[a][0][index_a]
        for _ in range(8):
            index_b, reached = extend(trees[b], meeting)
            if index_b is None:
                break
            if reached:
                left, right = branch(trees[a], index_a), branch(trees[b], index_b)
                route = left+right[-2::-1] if a == 0 else right+left[-2::-1]
                # Deterministic collision-checked shortcuts reduce transform
                # count and traversal time without changing endpoint quality.
                compact = [route[0]]; i = 0
                while i < len(route)-1:
                    j = len(route)-1
                    while j > i+1 and not world.sweep(route[i], route[j], contact, travel=True).clear:
                        j -= 1
                    compact.append(route[j]); i = j
                audit.emit("route_search", "Found collision-checked alternate travel route", data={"samples": iteration+1, "waypoints": len(compact)-1}, math={"joint_waypoints": compact})
                return compact[1:]
            if sum(len(t[0]) for t in trees) >= budget*2:
                break
        if sum(len(t[0]) for t in trees) >= budget*2:
            break
    audit.emit("route_search", "Alternate travel search exhausted its sample budget", level="WARNING", data={"samples": budget, "nodes": sum(len(t[0]) for t in trees)})
    return None
