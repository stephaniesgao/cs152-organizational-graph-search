"""Tests for graph.py: the org graph, the authorization rules and the synthetic graphs.

NetworkX shortest paths on the authorized subgraph are used as an oracle to
check that each example query really shows the scenario it claims to.
"""

import os
import sys

import networkx as nx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graph import (  # noqa: E402
    CLEARANCE_NAMES,
    EXAMPLE_QUERIES,
    NODE_TYPES,
    RELATIONS,
    authorized_neighbors,
    build_org_graph,
    build_synthetic_graph,
    can_access,
    is_valid_path,
    path_cost,
    subgraph_for_clearance,
)


def oracle_length(graph, start, goal, clearance):
    """Optimal path length for this clearance, or None if there is no authorized path."""
    sub = subgraph_for_clearance(graph, clearance)
    if start not in sub or goal not in sub:
        return None
    try:
        return nx.shortest_path_length(sub, start, goal, weight="weight")
    except nx.NetworkXNoPath:
        return None


def lengths_by_clearance(graph, query_name):
    query = None
    for q in EXAMPLE_QUERIES:
        if q["name"] == query_name:
            query = q
    assert query is not None, "missing query " + query_name
    result = []
    for clearance in range(4):
        result.append(oracle_length(graph, query["start"], query["goal"], clearance))
    return result


@pytest.fixture
def org():
    return build_org_graph()


# ---------------------------------------------------------------------------
# Org graph structure and metadata
# ---------------------------------------------------------------------------

def test_org_graph_size_and_connected(org):
    assert 35 <= org.number_of_nodes() <= 45
    assert nx.is_connected(org)


def test_node_metadata_valid(org):
    types_seen = set()
    for node, data in org.nodes(data=True):
        assert data["type"] in NODE_TYPES
        assert data["clearance"] in CLEARANCE_NAMES
        types_seen.add(data["type"])
    assert types_seen == set(NODE_TYPES)


def test_every_clearance_level_used(org):
    levels = set()
    for node in org.nodes:
        levels.add(org.nodes[node]["clearance"])
    assert levels == {0, 1, 2, 3}


def test_edge_metadata_valid(org):
    for a, b, data in org.edges(data=True):
        assert data["relation"] in RELATIONS
        assert data["weight"] == 1
        assert a != b


def test_build_is_deterministic():
    g1 = build_org_graph()
    g2 = build_org_graph()
    assert list(g1.nodes(data=True)) == list(g2.nodes(data=True))
    assert list(g1.edges(data=True)) == list(g2.edges(data=True))


# ---------------------------------------------------------------------------
# Authorization rules
# ---------------------------------------------------------------------------

def test_can_access_boundary(org):
    node = "Confidential Meeting Notes Document"
    assert org.nodes[node]["clearance"] == 2
    assert not can_access(org, node, 1)
    assert can_access(org, node, 2)  # equal clearance is enough
    assert can_access(org, node, 3)


def test_can_access_unknown_node(org):
    assert not can_access(org, "No Such Node", 3)


def test_authorized_neighbors_excludes_restricted(org):
    start = "Authentication Migration Project"
    at_zero = authorized_neighbors(org, start, 0)
    at_three = authorized_neighbors(org, start, 3)
    assert "Chief Technology Officer" in at_three
    assert "Chief Technology Officer" not in at_zero
    assert "Confidential Meeting Notes Document" not in at_zero
    for node in at_zero:
        assert org.nodes[node]["clearance"] == 0
    assert at_three == sorted(org.neighbors(start))
    assert at_zero == sorted(at_zero)


def test_is_valid_path(org):
    good = ["Authentication Migration Project", "Chief Technology Officer",
            "Adopt OAuth 2.0 Decision"]
    assert is_valid_path(org, good, 3)
    assert not is_valid_path(org, good, 2)  # CTO is Executive
    fake_edge = ["Authentication Migration Project", "Adopt OAuth 2.0 Decision"]
    assert not org.has_edge(*fake_edge)
    assert not is_valid_path(org, fake_edge, 3)
    assert not is_valid_path(org, [], 3)
    assert is_valid_path(org, ["Engineering Team"], 0)


def test_path_cost(org):
    path = ["Authentication Migration Project", "Chief Technology Officer",
            "Adopt OAuth 2.0 Decision"]
    assert path_cost(org, path) == 2
    assert path_cost(org, ["Engineering Team"]) == 0


def test_subgraph_for_clearance(org):
    sub = subgraph_for_clearance(org, 1)
    for node in sub.nodes:
        assert org.nodes[node]["clearance"] <= 1
    for node in org.nodes:
        if org.nodes[node]["clearance"] <= 1:
            assert node in sub
    # changing the copy must not change the original
    sub.remove_node("Engineering Team")
    assert "Engineering Team" in org
    assert nx.is_connected(subgraph_for_clearance(org, 3))


# ---------------------------------------------------------------------------
# Example query scenarios (checked with the networkx oracle)
# ---------------------------------------------------------------------------

def test_example_queries_well_formed(org):
    assert 8 <= len(EXAMPLE_QUERIES) <= 12
    names = set()
    for q in EXAMPLE_QUERIES:
        assert q["start"] in org
        assert q["goal"] in org
        assert q["scenario"]
        names.add(q["name"])
    assert len(names) == len(EXAMPLE_QUERIES)


def test_every_query_reachable_at_executive(org):
    for q in EXAMPLE_QUERIES:
        assert oracle_length(org, q["start"], q["goal"], 3) is not None


def test_canonical_query_is_a_staircase(org):
    # Each drop in clearance removes the current shortcut, so the path gets longer.
    assert lengths_by_clearance(org, "auth_to_oauth") == [5, 4, 3, 2]


def test_confidential_shortcut(org):
    lengths = lengths_by_clearance(org, "infra_to_database")
    assert lengths[1] > lengths[2]
    assert lengths[2] == lengths[3]


def test_multiple_distinct_shortest_paths(org):
    sub = subgraph_for_clearance(org, 3)
    paths = list(nx.all_shortest_paths(sub, "Product Manager", "Engineering Lead"))
    assert len(paths) >= 2
    sub1 = subgraph_for_clearance(org, 1)
    paths1 = list(nx.all_shortest_paths(
        sub1, "Infrastructure Modernization Project",
        "Choose Database Architecture Decision"))
    assert len(paths1) >= 2


def test_authorized_goal_unreachable_at_low_clearance(org):
    goal = "Data Retention Policy Document"
    assert can_access(org, goal, 1)
    sub = subgraph_for_clearance(org, 1)
    with pytest.raises(nx.NetworkXNoPath):
        nx.shortest_path_length(sub, "Customer Analytics Project", goal)
    assert oracle_length(org, "Customer Analytics Project", goal, 2) is not None


def test_restricted_goal(org):
    goal = "Change Billing Provider Decision"
    assert org.nodes[goal]["clearance"] == 3
    assert lengths_by_clearance(org, "pm_to_billing_provider")[:3] == [None, None, None]


def test_path_unaffected_by_clearance(org):
    lengths = lengths_by_clearance(org, "writer_to_api_spec")
    assert lengths[0] is not None
    assert lengths == [lengths[0]] * 4


def test_start_equals_goal(org):
    lengths = lengths_by_clearance(org, "security_team_self")
    assert lengths == [None, 0, 0, 0]


# ---------------------------------------------------------------------------
# Synthetic graphs
# ---------------------------------------------------------------------------

STRUCTURES = ["sparse", "dense", "community"]


@pytest.mark.parametrize("structure", STRUCTURES)
def test_synthetic_reproducible(structure):
    g1 = build_synthetic_graph(60, structure, seed=7)
    g2 = build_synthetic_graph(60, structure, seed=7)
    assert list(g1.nodes(data=True)) == list(g2.nodes(data=True))
    assert sorted(g1.edges) == sorted(g2.edges)


@pytest.mark.parametrize("structure", STRUCTURES)
def test_synthetic_seed_changes_graph(structure):
    g1 = build_synthetic_graph(60, structure, seed=1)
    g2 = build_synthetic_graph(60, structure, seed=2)
    assert sorted(g1.edges) != sorted(g2.edges)


@pytest.mark.parametrize("structure", STRUCTURES)
@pytest.mark.parametrize("num_nodes", [10, 50, 200])
def test_synthetic_basic_properties(structure, num_nodes):
    g = build_synthetic_graph(num_nodes, structure, seed=3)
    assert g.number_of_nodes() == num_nodes
    assert nx.is_connected(g)
    for node, data in g.nodes(data=True):
        assert data["type"] in NODE_TYPES
        assert data["clearance"] in CLEARANCE_NAMES
    for a, b, data in g.edges(data=True):
        assert data["relation"] in RELATIONS
        assert data["weight"] == 1


def test_synthetic_degrees():
    sparse = build_synthetic_graph(200, "sparse", seed=0)
    dense = build_synthetic_graph(200, "dense", seed=0)
    sparse_avg = 2 * sparse.number_of_edges() / 200
    dense_avg = 2 * dense.number_of_edges() / 200
    assert 2.0 <= sparse_avg <= 3.0
    assert 7.0 <= dense_avg <= 9.0


def test_synthetic_clearance_distribution():
    g = build_synthetic_graph(1000, "sparse", seed=0)
    public = 0
    for node in g.nodes:
        if g.nodes[node]["clearance"] == 0:
            public += 1
    assert 0.38 <= public / 1000 <= 0.52


def test_community_has_few_bridges():
    g = build_synthetic_graph(100, "community", seed=5)
    within = 0
    across = 0
    bridge_clearances = []
    for a, b in g.edges:
        if g.nodes[a]["group"] == g.nodes[b]["group"]:
            within += 1
        else:
            across += 1
            bridge_clearances.append(g.nodes[a]["clearance"])
            bridge_clearances.append(g.nodes[b]["clearance"])
    assert across >= 4  # at least the chain that keeps groups connected
    assert across * 5 < within
    restricted = 0
    for c in bridge_clearances:
        if c >= 2:
            restricted += 1
    # most bridge endpoints should be Confidential or Executive
    assert restricted / len(bridge_clearances) > 0.5


def test_unknown_structure_rejected():
    with pytest.raises(ValueError):
        build_synthetic_graph(20, "ring", seed=0)
