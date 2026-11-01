"""Hard grid-label inference with tree-decomposition energy bounds.

The certificate concerns a supplied finite labeling problem. It says nothing
about the photographic correctness or geometric injectivity of its labels.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JointMapResult:
    labels: np.ndarray
    energy: float
    lower_bound: float
    gap: float
    independent_energy: float
    iterations: int
    optimal_for_supplied_costs: bool


def grid_edges(grid_hw):
    height, width = map(int, grid_hw)

    if min(height, width) < 1:
        raise ValueError("Grid dimensions must be positive")

    edges = []

    for y in range(height):
        for x in range(width):
            node = y * width + x

            if x + 1 < width:
                edges.append((node, node + 1))

            if y + 1 < height:
                edges.append((node, node + width))

    return np.asarray(edges, dtype=np.int64).reshape(-1, 2)


def _validated_costs(unary, edges, pairwise):
    unary = np.asarray(unary, dtype=np.float64)
    raw_edges = np.asarray(edges)
    pairwise = np.asarray(pairwise, dtype=np.float64)

    if unary.ndim != 2 or min(unary.shape) < 1:
        raise ValueError("Unary costs must have nonempty shape (nodes, labels)")

    if raw_edges.ndim != 2 or raw_edges.shape[1] != 2:
        raise ValueError("Edges must have shape (edges, 2)")

    if not np.issubdtype(raw_edges.dtype, np.integer):
        raise ValueError("Graph endpoints must be integers")

    edges = raw_edges.astype(np.int64)
    nodes, labels = unary.shape

    if (edges < 0).any() or (edges >= nodes).any():
        raise ValueError("Graph endpoints are outside the node range")

    if any(a == b for a, b in edges):
        raise ValueError("Self edges are unsupported")

    if len({tuple(sorted(edge)) for edge in edges}) != len(edges):
        raise ValueError("Graph edges must be unique")

    if pairwise.shape != (len(edges), labels, labels):
        raise ValueError("Pairwise costs must agree with edge and label counts")

    if not np.isfinite(unary).all() or not np.isfinite(pairwise).all():
        raise ValueError("All costs must be finite")

    return unary, edges, pairwise


def labeling_energy(unary, edges, pairwise, labels):
    unary, edges, pairwise = _validated_costs(unary, edges, pairwise)
    labels = np.asarray(labels)

    if labels.shape != (len(unary),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("A labeling needs one integer per node")

    if (labels < 0).any() or (labels >= unary.shape[1]).any():
        raise ValueError("A label is outside the allowed range")

    total = unary[np.arange(len(unary)), labels].sum()

    if len(edges):
        total += pairwise[
            np.arange(len(edges)), labels[edges[:, 0]], labels[edges[:, 1]]
        ].sum()

    return float(total)


def _adjacency(nodes, edges):
    adjacency = [[] for _ in range(nodes)]

    for edge_index, (first, second) in enumerate(edges):
        adjacency[first].append((second, edge_index, False))
        adjacency[second].append((first, edge_index, True))

    return adjacency


def tree_map(unary, edges, pairwise):
    """Exact min-sum inference for a connected tree, including asymmetric costs."""
    unary, edges, pairwise = _validated_costs(unary, edges, pairwise)
    nodes = len(unary)

    if len(edges) != nodes - 1:
        raise ValueError("Tree inference requires exactly nodes minus one edges")

    adjacency = _adjacency(nodes, edges)
    parent = np.full(nodes, -2, dtype=np.int64)
    parent[0] = -1
    order = [0]
    parent_edges = {}

    for node in order:
        for neighbor, edge_index, transpose in adjacency[node]:
            if neighbor == parent[node]:
                continue

            if parent[neighbor] != -2:
                raise ValueError("The supplied edges contain a cycle")

            parent[neighbor] = node
            parent_edges[neighbor] = (edge_index, not transpose)
            order.append(neighbor)

    if len(order) != nodes:
        raise ValueError("The supplied tree is disconnected")

    accumulated = unary.copy()
    backpointers = {}

    for node in reversed(order[1:]):
        edge_index, transpose = parent_edges[node]
        cost = pairwise[edge_index].T if transpose else pairwise[edge_index]
        candidates = accumulated[node, :, None] + cost
        backpointers[node] = np.argmin(candidates, axis=0)
        accumulated[parent[node]] += np.min(candidates, axis=0)

    labels = np.zeros(nodes, dtype=np.int64)
    labels[0] = int(np.argmin(accumulated[0]))

    for node in order[1:]:
        labels[node] = backpointers[node][labels[parent[node]]]

    return labels, labeling_energy(unary, edges, pairwise, labels)


def _improve_labeling(unary, edges, pairwise, initial, sweeps=4):
    labels = initial.copy()
    adjacency = _adjacency(len(unary), edges)

    for _ in range(sweeps):
        changed = False

        for node, neighbors in enumerate(adjacency):
            costs = unary[node].copy()

            for neighbor, edge_index, transpose in neighbors:
                pair = pairwise[edge_index].T if transpose else pairwise[edge_index]
                costs += pair[:, labels[neighbor]]

            selected = int(np.argmin(costs))

            if costs[selected] < costs[labels[node]] - 1e-12:
                labels[node] = selected
                changed = True

        if not changed:
            break

    return labels


def _comb_trees(grid_hw, edges):
    height, width = grid_hw
    horizontal_tree = []
    vertical_tree = []

    for edge_index, (first, second) in enumerate(edges):
        y1, x1 = divmod(int(first), width)
        y2, x2 = divmod(int(second), width)

        if y1 == y2 or x1 == x2 == 0:
            horizontal_tree.append(edge_index)

        if x1 == x2 or y1 == y2 == 0:
            vertical_tree.append(edge_index)

    trees = [
        np.array(indices, dtype=int) for indices in (horizontal_tree, vertical_tree)
    ]
    counts = np.zeros(len(edges), dtype=int)

    for tree in trees:
        if len(tree) != height * width - 1:
            raise ValueError("The grid tree decomposition is invalid")

        counts[tree] += 1

    if (counts == 0).any():
        raise ValueError("The tree decomposition omits a grid edge")

    return trees, counts


def joint_grid_map(unary, pairwise, grid_hw, *, iterations=100, step_size=1.0):
    """Select discrete labels with a valid dual lower bound and a primal result.

    Loopy grid inference can have a nonzero gap. No exactness is claimed unless
    the returned primal and dual costs agree to numerical tolerance.
    """
    grid_hw = tuple(map(int, grid_hw))
    edges = grid_edges(grid_hw)
    unary, edges, pairwise = _validated_costs(unary, edges, pairwise)

    if len(unary) != int(np.prod(grid_hw)):
        raise ValueError("Unary node count differs from the grid dimensions")

    if iterations < 1 or not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("Iterations and step size must be positive")

    independent = np.argmin(unary, axis=1)
    independent_energy = labeling_energy(unary, edges, pairwise, independent)
    best_labels = _improve_labeling(unary, edges, pairwise, independent)
    best_energy = labeling_energy(unary, edges, pairwise, best_labels)
    trees, counts = _comb_trees(grid_hw, edges)
    split_pairwise = pairwise / counts[:, None, None]
    dual = np.zeros_like(unary)
    best_bound = -np.inf
    performed = 0

    for iteration in range(iterations):
        first, first_energy = tree_map(
            unary / 2 + dual, edges[trees[0]], split_pairwise[trees[0]]
        )
        second, second_energy = tree_map(
            unary / 2 - dual, edges[trees[1]], split_pairwise[trees[1]]
        )
        best_bound = max(best_bound, first_energy + second_energy)
        performed = iteration + 1

        for labels in (first, second):
            candidate = _improve_labeling(unary, edges, pairwise, labels)
            energy = labeling_energy(unary, edges, pairwise, candidate)

            if energy < best_energy:
                best_labels, best_energy = candidate, energy

        if best_bound > best_energy + 1e-7 * max(1, abs(best_energy)):
            raise ArithmeticError("The dual bound exceeds the primal energy")

        if best_energy - best_bound <= 1e-8:
            break

        scale = step_size / np.sqrt(iteration + 1)
        nodes = np.arange(len(unary))
        dual[nodes, first] += scale
        dual[nodes, second] -= scale

    gap = max(0.0, float(best_energy - best_bound))
    return JointMapResult(
        labels=best_labels,
        energy=best_energy,
        lower_bound=float(best_bound),
        gap=gap,
        independent_energy=independent_energy,
        iterations=performed,
        optimal_for_supplied_costs=gap <= 1e-8,
    )


def decode_candidate_map(labels, candidates):
    labels = np.asarray(labels)
    candidates = np.asarray(candidates, dtype=np.float64)

    if candidates.ndim != 3 or candidates.shape[-1] != 2:
        raise ValueError("Source candidates must have shape (nodes, labels, 2)")

    if labels.shape != (len(candidates),):
        raise ValueError("One label is needed per paper node")

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Candidate labels must be integers")

    if (labels < 0).any() or (labels >= candidates.shape[1]).any():
        raise ValueError("A candidate label is outside its range")

    if not np.isfinite(candidates).all():
        raise ValueError("Source candidates must be finite")

    return candidates[np.arange(len(labels)), labels].copy()
