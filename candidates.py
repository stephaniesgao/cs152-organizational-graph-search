# candidate discovery: which documents can the agent find for a task by following
# organizational relationships out from a starting entity?

from __future__ import annotations

from collections import deque

import networkx as nx

from access import accessible_neighbors, can_access

# how far from the start the agent looks, in relationship hops
DEFAULT_MAX_HOPS = 2


def discover_documents(graph: nx.DiGraph, start: str, user_clearance: int,
                       max_hops: int = DEFAULT_MAX_HOPS) -> dict[str, list[str]]:
    # breadth-first search from the start, only stepping on entities the user can see.
    # topic nodes are skipped: they are what we're looking for, and walking through them
    # would make every document on a topic "related" to everything else on it.
    # returns {document id: route of entity ids from the start to it}
    if not can_access(graph, start, user_clearance) or graph.nodes[start]["type"] == "topic":
        return {}
    came_from = {start: None}
    hops = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if hops[node] == max_hops:
            continue
        for neighbor in accessible_neighbors(graph, node, user_clearance):
            if neighbor in came_from or graph.nodes[neighbor]["type"] == "topic":
                continue
            came_from[neighbor] = node
            hops[neighbor] = hops[node] + 1
            queue.append(neighbor)

    found = {}
    for node in came_from:
        if graph.nodes[node]["type"] == "document":
            found[node] = route_to(came_from, node)
    return found


def route_to(came_from: dict, node: str) -> list[str]:
    route = []
    while node is not None:
        route.append(node)
        node = came_from[node]
    route.reverse()
    return route


# documents in these states are out of date, so the agent doesn't retrieve them (it can still walk through them)
STALE_STATUSES = ("superseded", "outdated")


def task_documents(graph: nx.DiGraph, discovered: dict, requirements,
                   include_stale: bool = False) -> dict[str, tuple[int, frozenset]]:
    # turns discovered documents into search actions: {id: (token cost, required topics it covers)}.
    # documents that cover none of the task's requirements can never help, so they're left out.
    wanted = frozenset(requirements)
    result = {}
    for doc_id in sorted(discovered):
        if not include_stale and graph.nodes[doc_id]["status"] in STALE_STATUSES:
            continue
        covers = graph.nodes[doc_id]["topics"] & wanted
        if covers:
            result[doc_id] = (graph.nodes[doc_id]["tokens"], covers)
    return result
