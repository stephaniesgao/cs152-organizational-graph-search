# Finding candidate documents: start at the entity the task is about and follow
# Relationships outwards (BFS), only stepping on things the user is allowed to see

from collections import deque  # https://docs.python.org/3/library/collections.html#collections.deque we also covered this in cs110

from core.access import can_access, visible_neighbors

# How far from the start discovery looks. 2 is a design choice: the company is small and well connected, so with more hops discovery starts reaching most of it from almost any start
# some experiments use 3 hops on the bigger companies
MAX_HOPS = 2
OLD_STATUSES = ["superseded", "outdated"]


def discover_documents(graph, start, user_clearance, max_hops=MAX_HOPS):
    # returns {doc_id: route from the start to that document}
    if not isinstance(max_hops, int) or max_hops < 0:
        raise ValueError("max_hops has to be a whole number >= 0")
    if not can_access(graph, start, user_clearance) or graph.nodes[start]["type"] == "topic":
        return {}
    came_from = {start: None}
    hops = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if hops[node] == max_hops:
            continue
        for neighbor in visible_neighbors(graph, node, user_clearance):
            # Don't walk through topics, otherwise every document on a topic is connected to every other one
            if neighbor in came_from or graph.nodes[neighbor]["type"] == "topic":
                continue
            came_from[neighbor] = node
            hops[neighbor] = hops[node] + 1
            queue.append(neighbor)

    found = {}
    for node in came_from:
        if graph.nodes[node]["type"] == "document":
            route = [node]
            while came_from[route[-1]] is not None:
                route.append(came_from[route[-1]])
            route.reverse()
            found[node] = route
    return found


def task_documents(graph, discovered, requirements, include_old=False):
    # This turns the discovered documents into {doc_id: (tokens, topics)} for the search.
    # old versions are skipped (they're still fine to walk through)
    wanted = set(requirements)
    documents = {}
    for doc_id in sorted(discovered):
        node = graph.nodes[doc_id]
        if node["status"] in OLD_STATUSES and not include_old:
            continue
        if node["topics"] & wanted:
            documents[doc_id] = (node["tokens"], node["topics"])
    return documents
