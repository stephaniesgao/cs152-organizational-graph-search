# who can see what: clearance levels and the one access rule everything else uses

from __future__ import annotations

import networkx as nx

CLEARANCE_NAMES = {1: "General", 2: "Internal", 3: "Confidential", 4: "Restricted"}
MIN_CLEARANCE = 1
MAX_CLEARANCE = 4


def can_access(graph: nx.DiGraph, node: str, user_clearance: int) -> bool:
    # you can see a node if your clearance is at least the node's
    if node not in graph:
        return False
    return user_clearance >= graph.nodes[node]["clearance"]


def neighbors_both_ways(graph: nx.DiGraph, node: str) -> list[str]:
    # relationships have a direction (doc authored_by person) but you can follow them either way
    result = set(graph.successors(node))
    result.update(graph.predecessors(node))
    return sorted(result)


def accessible_neighbors(graph: nx.DiGraph, node: str, user_clearance: int) -> list[str]:
    # neighbors you're allowed to see, sorted so every run is the same
    result = []
    for neighbor in neighbors_both_ways(graph, node):
        if can_access(graph, neighbor, user_clearance):
            result.append(neighbor)
    return result
