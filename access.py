# clearance levels and the access rule

CLEARANCE_NAMES = {1: "General", 2: "Internal", 3: "Confidential", 4: "Restricted"}


def can_access(graph, node, user_clearance):
    # you can see something if your clearance is at least as high as its clearance
    if node not in graph:
        return False
    return user_clearance >= graph.nodes[node]["clearance"]


def visible_neighbors(graph, node, user_clearance):
    # relationships have a direction (doc authored_by person) but we can follow them both ways
    neighbors = set(graph.successors(node)) | set(graph.predecessors(node))
    result = []
    for neighbor in sorted(neighbors):
        if can_access(graph, neighbor, user_clearance):
            result.append(neighbor)
    return result
