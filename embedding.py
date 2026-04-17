"""Generate and visualize minor embeddings for complete graphs.

Given K_n and a target topology, the script builds a physical graph, computes
an embedding (chain-based for king/lattice), and writes a PNG image.

Supported topologies:
- king: 8-neighbor grid (fixed column count, rows grow as needed)
- lattice: 4-neighbor grid (fixed column count, rows grow as needed)
- complete: fully connected graph

Label modes:
- number: 1, 2, 3, ...
- alpha: A, B, C, ...

Examples:
    python3 embedding.py 8 --topology king
    python3 embedding.py 8 --topology king --label-mode alpha
    python3 embedding.py 12 --topology lattice --output-dir ./out --prefix demo
"""

from __future__ import print_function

import argparse
import math
import os
import sys
from collections import deque
from itertools import combinations

import matplotlib.pyplot as plt

try:
    import minorminer
except ImportError:  # pragma: no cover - environment-dependent optional dependency
    minorminer = None


TOPOLOGY_EDGE_COLOR = "black"
ROUTE_EDGE_COLOR = TOPOLOGY_EDGE_COLOR
TOPOLOGY_EDGE_LINEWIDTH = 2
ROUTE_EDGE_LINEWIDTH = TOPOLOGY_EDGE_LINEWIDTH
USED_NODE_SIZE = 1000
UNUSED_NODE_SIZE = USED_NODE_SIZE
MAX_GRID_SIDE_MULTIPLIER = 8
GRID_COLUMNS = 6


class PhysicalNode(object):
    def __init__(self, idx, x, y):
        self.idx = idx
        self.x = x
        self.y = y


def ensure_python3():
    """Fail fast with a clear message when invoked with python2."""
    if sys.version_info[0] < 3:
        raise RuntimeError(
            "This script requires Python 3. Run it with 'python3 embedding.py ...' "
            "and install dependencies with 'python3 -m pip install minorminer matplotlib'."
        )


def build_physical_topology(topology, logical_node_count, rows=None):
    """Build a physical topology large enough to host the logical nodes."""
    if topology == "complete":
        physical_count = logical_node_count
        rows = 1
        cols = logical_node_count
    else:
        cols = GRID_COLUMNS
        if rows is None:
            rows = max(1, int(math.ceil(float(logical_node_count) / cols)))
        physical_count = rows * cols

    nodes = {}
    adjacency = {}

    if topology == "complete":
        for idx in range(physical_count):
            nodes[idx] = PhysicalNode(idx=idx, x=idx, y=0)
            adjacency[idx] = set(j for j in range(physical_count) if j != idx)
        return nodes, adjacency, rows, cols

    for idx in range(physical_count):
        x = idx % cols
        y = idx // cols
        nodes[idx] = PhysicalNode(idx=idx, x=x, y=y)
        adjacency[idx] = set()

    for idx, node in nodes.items():
        for other_idx, other in nodes.items():
            if idx == other_idx:
                continue
            dx = abs(node.x - other.x)
            dy = abs(node.y - other.y)
            if topology == "king":
                is_neighbor = dx <= 1 and dy <= 1 and (dx + dy) > 0
            elif topology == "lattice":
                is_neighbor = (dx + dy) == 1
            else:
                raise ValueError("Unsupported topology: {}".format(topology))

            if is_neighbor:
                adjacency[idx].add(other_idx)

    return nodes, adjacency, rows, cols


def bfs_shortest_path(adjacency, start, goal):
    """Return the shortest path between two physical nodes."""
    if start == goal:
        return [start]

    queue = deque([start])
    parent = {start: None}

    while queue:
        current = queue.popleft()
        for neighbor in adjacency[current]:
            if neighbor in parent:
                continue
            parent[neighbor] = current
            if neighbor == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                path.reverse()
                return path
            queue.append(neighbor)

    raise ValueError("No path found from {} to {}".format(start, goal))


def adjacency_edge_list(adjacency):
    edges = []
    for left, neighbors in adjacency.items():
        for right in neighbors:
            if right > left:
                edges.append((left, right))
    return edges


def find_chain_coupler(chain_left, chain_right, adjacency):
    for left in chain_left:
        for right in chain_right:
            if right in adjacency[left]:
                return [left, right]
    return None


def build_embedding(logical_node_count, topology):
    """Map logical nodes to physical chains and route all logical edges."""
    if logical_node_count < 1:
        raise ValueError("node count must be at least 1")

    routes = {}

    if topology == "complete":
        nodes, adjacency, rows, cols = build_physical_topology(topology, logical_node_count)
        logical_to_physical_chains = dict((logical, [logical]) for logical in range(logical_node_count))
    else:
        if minorminer is None:
            raise ImportError(
                "minorminer is required for king/lattice minor embedding. "
                "Install it with the same interpreter used to run this script, "
                "for example: python3 -m pip install minorminer"
            )

        source_edges = list(combinations(range(logical_node_count), 2))
        min_rows = max(1, int(math.ceil(float(logical_node_count) / GRID_COLUMNS)))
        max_rows = max(min_rows, min_rows * MAX_GRID_SIDE_MULTIPLIER)

        embedding = None
        selected = None
        for candidate_rows in range(min_rows, max_rows + 1):
            candidate_nodes, candidate_adjacency, _, _ = build_physical_topology(
                topology,
                logical_node_count,
                rows=candidate_rows,
            )
            target_edges = adjacency_edge_list(candidate_adjacency)
            candidate_embedding = minorminer.find_embedding(source_edges, target_edges)

            if all(candidate_embedding.get(node) for node in range(logical_node_count)):
                embedding = candidate_embedding
                selected = (candidate_nodes, candidate_adjacency, candidate_rows, GRID_COLUMNS)
                break

        if embedding is None or selected is None:
            raise ValueError(
                "Could not find a minor embedding for K{} in {} with 8 columns and up to {} rows."
                .format(logical_node_count, topology, max_rows)
            )

        nodes, adjacency, rows, cols = selected
        logical_to_physical_chains = {}
        for logical in range(logical_node_count):
            logical_to_physical_chains[logical] = sorted(set(int(physical) for physical in embedding[logical]))

    for left, right in combinations(range(logical_node_count), 2):
        left_chain = logical_to_physical_chains[left]
        right_chain = logical_to_physical_chains[right]
        coupler_path = find_chain_coupler(left_chain, right_chain, adjacency)

        if coupler_path is not None:
            routes["{}-{}".format(left, right)] = coupler_path
        else:
            # Fallback path for visualization if a direct coupler was not found.
            routes["{}-{}".format(left, right)] = bfs_shortest_path(adjacency, left_chain[0], right_chain[0])

    solution = {
        "logical_node_count": logical_node_count,
        "topology": topology,
        "physical_node_count": len(nodes),
        "grid_rows": rows,
        "grid_cols": cols,
        "logical_to_physical_chains": logical_to_physical_chains,
        "routes": routes,
    }
    return nodes, adjacency, solution


def logical_label(logical_index, label_mode):
    """Return display label for a logical spin index."""
    if label_mode == "number":
        return str(logical_index + 1)

    # Excel-like alphabetic labels: A..Z, AA..AZ, BA..
    value = logical_index + 1
    letters = []
    while value > 0:
        value -= 1
        letters.append(chr(ord("A") + (value % 26)))
        value //= 26
    letters.reverse()
    return "".join(letters)


def draw_embedding(nodes, adjacency, solution, output_path, label_mode):
    """Render the physical topology and the routed logical edges."""
    topology = solution["topology"]
    logical_count = solution["logical_node_count"]
    physical_count = solution["physical_node_count"]

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_aspect("equal")
    ax.axis("off")

    physical_positions = dict((idx, (node.x, node.y)) for idx, node in nodes.items())

    if topology == "complete":
        radius = max(2.0, logical_count / 2.5)
        angle_step = 2.0 * math.pi / max(1, physical_count)
        physical_positions = {}
        for idx in range(physical_count):
            physical_positions[idx] = (
                radius * math.cos(idx * angle_step),
                radius * math.sin(idx * angle_step),
            )

    # Draw topology edges first.
    edge_color = TOPOLOGY_EDGE_COLOR
    for left in adjacency:
        for right in adjacency[left]:
            if right <= left:
                continue
            x1, y1 = physical_positions[left]
            x2, y2 = physical_positions[right]
            ax.plot(
                [x1, x2],
                [y1, y2],
                color=edge_color,
                linewidth=TOPOLOGY_EDGE_LINEWIDTH,
                alpha=0.35,
                zorder=1,
            )

    # Draw routed logical edges on top.
    route_color = ROUTE_EDGE_COLOR
    for route in solution["routes"].values():
        xs = [physical_positions[idx][0] for idx in route]
        ys = [physical_positions[idx][1] for idx in route]
        ax.plot(xs, ys, color=route_color, linewidth=ROUTE_EDGE_LINEWIDTH, alpha=0.55, zorder=2)

    # Highlight used physical nodes.
    used_physical = set()
    for chain in solution["logical_to_physical_chains"].values():
        for physical in chain:
            used_physical.add(physical)

    physical_to_spin_labels = {}
    for logical, chain in solution["logical_to_physical_chains"].items():
        for physical in chain:
            if physical not in physical_to_spin_labels:
                physical_to_spin_labels[physical] = []
            physical_to_spin_labels[physical].append((int(logical), logical_label(int(logical), label_mode)))

    for idx, (x, y) in physical_positions.items():
        if idx in used_physical:
            ax.scatter(x, y, s=USED_NODE_SIZE, c="#1f77b4", edgecolors="black", linewidths=0.8, zorder=3)
            labels = []
            seen = set()
            for logical_idx, text in sorted(physical_to_spin_labels.get(idx, []), key=lambda pair: pair[0]):
                if logical_idx in seen:
                    continue
                seen.add(logical_idx)
                labels.append(text)
            label_text = "/".join(labels) if labels else ""
            ax.text(x, y, label_text, fontsize=9, ha="center", va="center", color="white", zorder=4)
        else:
            ax.scatter(x, y, s=UNUSED_NODE_SIZE, c="#d9e2ec", edgecolors="#7b8794", linewidths=0.5, zorder=2)

    title = "Embedding of K{} into {} topology".format(logical_count, topology.title())
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a minor-embedding visualization for K_n on the selected topology."
    )
    parser.add_argument("node_num", type=int, help="Number of logical nodes in the complete graph")
    parser.add_argument(
        "--topology",
        choices=("king", "lattice", "complete"),
        default="king",
        help="Target physical topology",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for the generated embedding image",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="File name prefix for the generated outputs",
    )
    parser.add_argument(
        "--label-mode",
        choices=("number", "alpha"),
        default="number",
        help="Spin label mode: number (1,2,3) or alpha (A,B,C)",
    )
    return parser.parse_args()


def main():
    ensure_python3()

    args = parse_args()
    output_dir = args.output_dir
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    prefix = args.prefix or "k{}_{}".format(args.node_num, args.topology)
    image_path = os.path.join(output_dir, "{}_embedding.png".format(prefix))

    nodes, adjacency, solution = build_embedding(args.node_num, args.topology)

    draw_embedding(nodes, adjacency, solution, image_path, args.label_mode)

    print("image: {}".format(image_path))


if __name__ == "__main__":
    main()
