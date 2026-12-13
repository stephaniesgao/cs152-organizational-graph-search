"""Organizational knowledge graph and authorization rules.

Shared interface (other files depend on these names and signatures):
    CLEARANCE_NAMES
    RELATIONS
    can_access(graph, node, user_clearance)          -> bool
    authorized_neighbors(graph, node, user_clearance) -> sorted list of nodes
    is_valid_path(graph, path, user_clearance)        -> bool
    path_cost(graph, path)                            -> number
    subgraph_for_clearance(graph, user_clearance)     -> nx.Graph
    build_org_graph()                                 -> nx.Graph
    EXAMPLE_QUERIES                                   -> list of dicts
    build_synthetic_graph(num_nodes, structure, seed) -> nx.Graph

Every node has attributes "type" and "clearance" (0-3).
Every edge has attributes "relation" (a key of RELATIONS) and "weight" (cost, 1).
The graph is undirected: a relation like "authored_by" can be followed both ways.
"""

import random

import networkx as nx

CLEARANCE_NAMES = {0: "Public", 1: "Internal", 2: "Confidential", 3: "Executive"}

NODE_TYPES = ["project", "document", "decision", "team", "person"]

RELATIONS = {
    "documented_in": "a project or decision is described in a document",
    "supports_decision": "a document or decision provides evidence for a decision",
    "owned_by": "a project, document or decision is owned by a team or person",
    "authored_by": "a document was written by a person",
    "depends_on": "a project or decision cannot proceed without another one",
    "reviewed_by": "a person reviewed or signed off on a project or decision",
    "related_to": "two entities are on the same topic",
    "member_of": "a person belongs to a team",
}


# ---------------------------------------------------------------------------
# Authorization rules
# ---------------------------------------------------------------------------

def can_access(graph, node, user_clearance):
    """A user may see a node only if their clearance is at least the node's."""
    if node not in graph:
        return False
    return user_clearance >= graph.nodes[node]["clearance"]


def authorized_neighbors(graph, node, user_clearance):
    """Neighbors the user is allowed to move to.

    Sorted so that every algorithm sees neighbors in the same order,
    which keeps results reproducible.
    """
    result = []
    for neighbor in graph.neighbors(node):
        if can_access(graph, neighbor, user_clearance):
            result.append(neighbor)
    return sorted(result)


def is_valid_path(graph, path, user_clearance):
    """True if every node is authorized and every consecutive pair is a real edge."""
    if not path:
        return False
    for node in path:
        if not can_access(graph, node, user_clearance):
            return False
    for i in range(len(path) - 1):
        if not graph.has_edge(path[i], path[i + 1]):
            return False
    return True


def path_cost(graph, path):
    """Sum of edge weights along the path (number of hops when all weights are 1)."""
    total = 0
    for i in range(len(path) - 1):
        total += graph.edges[path[i], path[i + 1]].get("weight", 1)
    return total


def subgraph_for_clearance(graph, user_clearance):
    """The part of the graph this user can see (used as a test oracle and for plots)."""
    allowed = []
    for node in graph.nodes:
        if can_access(graph, node, user_clearance):
            allowed.append(node)
    # .copy() so that changing the result never changes the original graph
    return graph.subgraph(allowed).copy()


# ---------------------------------------------------------------------------
# Hand-built graph of a fictional software company
# ---------------------------------------------------------------------------

# (name, type, clearance)
ORG_NODES = [
    # projects
    ("Authentication Migration Project", "project", 0),
    ("Billing Platform Project", "project", 1),
    ("Customer Analytics Project", "project", 1),
    ("Infrastructure Modernization Project", "project", 1),
    ("Data Governance Project", "project", 2),
    ("Public Website Project", "project", 0),
    # documents
    ("API Specification Document", "document", 0),
    ("Release Notes Document", "document", 0),
    ("Public Developer Guide Document", "document", 0),
    ("Security Review Document", "document", 1),
    ("Authentication Architecture Document", "document", 1),
    ("Billing Requirements Document", "document", 1),
    ("Analytics Dashboard Spec Document", "document", 1),
    ("Incident Postmortem Document", "document", 1),
    ("Data Retention Policy Document", "document", 1),
    ("Confidential Meeting Notes Document", "document", 2),
    ("Infrastructure Audit Document", "document", 2),
    ("Vendor Contract Document", "document", 3),
    ("Board Strategy Memo Document", "document", 3),
    # decisions
    ("Adopt OAuth 2.0 Decision", "decision", 0),
    ("Choose Database Architecture Decision", "decision", 1),
    ("Approve Migration Decision", "decision", 2),
    ("Data Retention Decision", "decision", 2),
    ("Change Billing Provider Decision", "decision", 3),
    ("Executive Budget Decision", "decision", 3),
    # teams
    ("Engineering Team", "team", 0),
    ("Product Team", "team", 0),
    ("Security Team", "team", 1),
    ("Infrastructure Team", "team", 1),
    ("Data Team", "team", 1),
    ("Executive Team", "team", 3),
    # people
    ("Engineering Lead", "person", 0),
    ("Product Manager", "person", 0),
    ("Technical Writer", "person", 0),
    ("Security Architect", "person", 1),
    ("Infrastructure Engineer", "person", 1),
    ("Data Analyst", "person", 1),
    ("Billing Engineer", "person", 1),
    ("Compliance Officer", "person", 2),
    ("Chief Technology Officer", "person", 3),
    ("Chief Financial Officer", "person", 3),
]

# (node_a, node_b, relation)
ORG_EDGES = [
    # Authentication Migration: four routes to the OAuth decision, one per clearance level
    ("Authentication Migration Project", "Chief Technology Officer", "reviewed_by"),
    ("Adopt OAuth 2.0 Decision", "Chief Technology Officer", "reviewed_by"),
    ("Authentication Migration Project", "Confidential Meeting Notes Document", "documented_in"),
    ("Confidential Meeting Notes Document", "Approve Migration Decision", "supports_decision"),
    ("Adopt OAuth 2.0 Decision", "Approve Migration Decision", "depends_on"),
    ("Authentication Migration Project", "Authentication Architecture Document", "documented_in"),
    ("Authentication Architecture Document", "Security Architect", "authored_by"),
    ("Security Review Document", "Security Architect", "authored_by"),
    ("Security Review Document", "Adopt OAuth 2.0 Decision", "supports_decision"),
    ("Authentication Migration Project", "Engineering Team", "owned_by"),
    ("API Specification Document", "Engineering Lead", "authored_by"),
    ("API Specification Document", "Release Notes Document", "related_to"),
    ("Adopt OAuth 2.0 Decision", "Release Notes Document", "documented_in"),
    # team membership
    ("Engineering Lead", "Engineering Team", "member_of"),
    ("Billing Engineer", "Engineering Team", "member_of"),
    ("Product Manager", "Product Team", "member_of"),
    ("Technical Writer", "Product Team", "member_of"),
    ("Security Architect", "Security Team", "member_of"),
    ("Compliance Officer", "Security Team", "member_of"),
    ("Infrastructure Engineer", "Infrastructure Team", "member_of"),
    ("Data Analyst", "Data Team", "member_of"),
    ("Chief Technology Officer", "Executive Team", "member_of"),
    ("Chief Financial Officer", "Executive Team", "member_of"),
    # Billing Platform
    ("Billing Platform Project", "Engineering Team", "owned_by"),
    ("Billing Platform Project", "Billing Requirements Document", "documented_in"),
    ("Billing Requirements Document", "Billing Engineer", "authored_by"),
    ("Billing Requirements Document", "Product Manager", "reviewed_by"),
    ("Billing Platform Project", "Change Billing Provider Decision", "depends_on"),
    ("Vendor Contract Document", "Change Billing Provider Decision", "supports_decision"),
    ("Change Billing Provider Decision", "Chief Financial Officer", "reviewed_by"),
    ("Vendor Contract Document", "Chief Financial Officer", "owned_by"),
    # Customer Analytics
    ("Customer Analytics Project", "Data Team", "owned_by"),
    ("Customer Analytics Project", "Analytics Dashboard Spec Document", "documented_in"),
    ("Analytics Dashboard Spec Document", "Data Analyst", "authored_by"),
    ("Customer Analytics Project", "Product Manager", "reviewed_by"),
    ("Customer Analytics Project", "Choose Database Architecture Decision", "depends_on"),
    # Infrastructure Modernization
    ("Infrastructure Modernization Project", "Infrastructure Team", "owned_by"),
    ("Infrastructure Modernization Project", "Infrastructure Audit Document", "documented_in"),
    ("Infrastructure Audit Document", "Infrastructure Engineer", "authored_by"),
    ("Infrastructure Audit Document", "Choose Database Architecture Decision", "supports_decision"),
    ("Incident Postmortem Document", "Infrastructure Engineer", "authored_by"),
    ("Incident Postmortem Document", "Infrastructure Modernization Project", "related_to"),
    ("Choose Database Architecture Decision", "Infrastructure Engineer", "reviewed_by"),
    ("Infrastructure Modernization Project", "Executive Budget Decision", "depends_on"),
    ("Board Strategy Memo Document", "Executive Budget Decision", "supports_decision"),
    ("Board Strategy Memo Document", "Chief Technology Officer", "authored_by"),
    ("Infrastructure Modernization Project", "Authentication Migration Project", "related_to"),
    # Data Governance: the retention policy is only reachable through confidential nodes
    ("Data Governance Project", "Data Team", "owned_by"),
    ("Data Governance Project", "Data Retention Policy Document", "documented_in"),
    ("Data Retention Policy Document", "Compliance Officer", "authored_by"),
    ("Data Retention Policy Document", "Data Retention Decision", "supports_decision"),
    ("Data Retention Decision", "Chief Financial Officer", "reviewed_by"),
    # Public Website
    ("Public Website Project", "Product Team", "owned_by"),
    ("Public Website Project", "Public Developer Guide Document", "documented_in"),
    ("Public Developer Guide Document", "Technical Writer", "authored_by"),
    ("Public Developer Guide Document", "API Specification Document", "related_to"),
]


def build_org_graph():
    """Build the hand-made company graph from the plain data lists above."""
    graph = nx.Graph()
    for name, node_type, clearance in ORG_NODES:
        graph.add_node(name, type=node_type, clearance=clearance)
    for a, b, relation in ORG_EDGES:
        graph.add_edge(a, b, relation=relation, weight=1)
    return graph


# Clearance is not part of a query: experiments run every query at clearance 0-3.
EXAMPLE_QUERIES = [
    {"name": "auth_to_oauth",
     "start": "Authentication Migration Project", "goal": "Adopt OAuth 2.0 Decision",
     "scenario": "staircase: optimal length grows at every lower clearance"},
    {"name": "infra_to_database",
     "start": "Infrastructure Modernization Project",
     "goal": "Choose Database Architecture Decision",
     "scenario": "confidential shortcut; two equal internal detours"},
    {"name": "analytics_to_retention_policy",
     "start": "Customer Analytics Project", "goal": "Data Retention Policy Document",
     "scenario": "goal is Internal but every route to it is Confidential"},
    {"name": "pm_to_billing_provider",
     "start": "Product Manager", "goal": "Change Billing Provider Decision",
     "scenario": "goal itself is Executive-only"},
    {"name": "writer_to_api_spec",
     "start": "Technical Writer", "goal": "API Specification Document",
     "scenario": "fully public path: same length at every clearance"},
    {"name": "pm_to_engineering_lead",
     "start": "Product Manager", "goal": "Engineering Lead",
     "scenario": "two equally short paths; public-only route is longer"},
    {"name": "security_team_self",
     "start": "Security Team", "goal": "Security Team",
     "scenario": "start equals goal (length 0 when authorized)"},
    {"name": "lead_to_cfo",
     "start": "Engineering Lead", "goal": "Chief Financial Officer",
     "scenario": "restricted executive goal far from the start"},
]


# ---------------------------------------------------------------------------
# Synthetic graphs for experiments
# ---------------------------------------------------------------------------

# Which relation to use for an edge between two node types. Keys are sorted
# pairs so we can look up an edge in either direction.
RELATION_BY_TYPES = {
    ("person", "team"): "member_of",
    ("document", "person"): "authored_by",
    ("document", "project"): "documented_in",
    ("decision", "document"): "supports_decision",
    ("project", "team"): "owned_by",
    ("decision", "person"): "reviewed_by",
    ("decision", "project"): "depends_on",
}


def relation_for(type_a, type_b):
    pair = tuple(sorted([type_a, type_b]))
    return RELATION_BY_TYPES.get(pair, "related_to")


def random_clearance(rng):
    """About 45% Public, 30% Internal, 15% Confidential, 10% Executive."""
    r = rng.random()
    if r < 0.45:
        return 0
    if r < 0.75:
        return 1
    if r < 0.90:
        return 2
    return 3


def add_random_tree(graph, nodes, rng):
    """Connect the nodes into a random spanning tree, so they are all connected."""
    for i in range(1, len(nodes)):
        parent = nodes[rng.randrange(i)]
        graph.add_edge(nodes[i], parent)


def add_random_edges(graph, nodes, count, rng):
    """Add up to `count` new edges between random pairs of the given nodes."""
    # A small group may not have room for `count` more edges, so cap it.
    max_edges = len(nodes) * (len(nodes) - 1) // 2
    existing = graph.subgraph(nodes).number_of_edges()
    count = min(count, max_edges - existing)
    added = 0
    while added < count:
        a = rng.choice(nodes)
        b = rng.choice(nodes)
        # skip self-loops and edges we already have
        if a != b and not graph.has_edge(a, b):
            graph.add_edge(a, b)
            added += 1


def build_synthetic_graph(num_nodes, structure, seed):
    """Random org-like graph with the same attributes as build_org_graph().

    structure:
        "sparse"    - spanning tree plus a few extra edges (average degree ~2.5)
        "dense"     - spanning tree plus many extra edges (average degree ~8)
        "community" - 5 department groups, dense inside, few bridges between;
                      bridge endpoints are usually Confidential or Executive
    """
    if structure not in ("sparse", "dense", "community"):
        raise ValueError("unknown structure: " + str(structure))
    rng = random.Random(seed)
    graph = nx.Graph()

    nodes = []
    for i in range(num_nodes):
        node_type = rng.choice(NODE_TYPES)
        name = node_type.capitalize() + " " + str(i)
        graph.add_node(name, type=node_type, clearance=random_clearance(rng))
        nodes.append(name)

    if structure == "sparse":
        add_random_tree(graph, nodes, rng)
        add_random_edges(graph, nodes, num_nodes // 4, rng)
    elif structure == "dense":
        add_random_tree(graph, nodes, rng)
        # average degree 8 means 4 edges per node in total
        add_random_edges(graph, nodes, 3 * num_nodes, rng)
    else:
        num_groups = 5
        groups = []
        for g in range(num_groups):
            groups.append([])
        for i in range(num_nodes):
            group = i % num_groups
            graph.nodes[nodes[i]]["group"] = group
            groups[group].append(nodes[i])

        # dense inside each department: about 6 internal edges per 2 members
        for members in groups:
            add_random_tree(graph, members, rng)
            add_random_edges(graph, members, 2 * len(members), rng)

        # A chain of bridges keeps the whole graph connected, plus a few
        # random extra bridges. In real companies cross-department links tend
        # to go through managers or confidential documents, so bridge
        # endpoints are usually restricted.
        bridges = []
        for g in range(num_groups - 1):
            bridges.append((g, g + 1))
        for k in range(num_groups):
            g1 = rng.randrange(num_groups)
            g2 = rng.randrange(num_groups)
            if g1 != g2:
                bridges.append((g1, g2))
        for g1, g2 in bridges:
            if not groups[g1] or not groups[g2]:
                continue
            a = rng.choice(groups[g1])
            b = rng.choice(groups[g2])
            graph.add_edge(a, b)
            for endpoint in (a, b):
                if rng.random() < 0.7:
                    graph.nodes[endpoint]["clearance"] = rng.choice([2, 3])

    # Label every edge using the types of its two endpoints.
    for a, b in graph.edges:
        relation = relation_for(graph.nodes[a]["type"], graph.nodes[b]["type"])
        graph.edges[a, b]["relation"] = relation
        graph.edges[a, b]["weight"] = 1
    return graph
