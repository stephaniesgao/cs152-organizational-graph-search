"""Tests for graph.py and search.py: the org graph and authorization rules,
A*, the landmark heuristic, and the graph-adapted RRT.

The independent oracle is NetworkX's shortest_path_length run on
graph.subgraph_for_clearance(...): the part of the graph a user may see.
Our own search code never calls it, so agreeing with it is real evidence.

All randomness is seeded, so every test is deterministic.
"""

import os
import random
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
from search import (  # noqa: E402
    astar,
    choose_landmarks,
    compute_landmark_distances,
    make_landmark_heuristic,
    nearest_and_steer,
    rrt,
)

CLEARANCES = [0, 1, 2, 3]
NUM_LANDMARKS = 4


# ---------------------------------------------------------------- helpers

def oracle_length(graph, start, goal, clearance):
    """Optimal cost for this clearance according to NetworkX, or None if no authorized path."""
    sub = subgraph_for_clearance(graph, clearance)
    if start not in sub or goal not in sub:
        return None
    try:
        return nx.shortest_path_length(sub, start, goal, weight="weight")
    except nx.NetworkXNoPath:
        return None


def landmark_heuristic(graph, goal, clearance):
    """Build the ALT heuristic exactly the way main.py / experiments do."""
    landmarks = choose_landmarks(graph, NUM_LANDMARKS, clearance, seed=0)
    distances = compute_landmark_distances(graph, landmarks, clearance)
    return make_landmark_heuristic(distances, goal)


def make_graph(nodes, edges):
    """Small hand-built graph. nodes: {name: clearance}; edges: (a, b) or (a, b, weight)."""
    graph = nx.Graph()
    for name, clearance in nodes.items():
        graph.add_node(name, type="document", clearance=clearance)
    for edge in edges:
        weight = edge[2] if len(edge) == 3 else 1
        graph.add_edge(edge[0], edge[1], relation="related_to", weight=weight)
    return graph


def path_graph(length):
    """Public line graph n0 - n1 - ... - n<length-1>. Names are zero-padded so they sort in order."""
    nodes = {}
    edges = []
    for i in range(length):
        nodes["n%02d" % i] = 0
        if i > 0:
            edges.append(("n%02d" % (i - 1), "n%02d" % i))
    return make_graph(nodes, edges)


def random_queries(graph, count, seed):
    """Deterministic random (start, goal) pairs from the whole graph."""
    rng = random.Random(seed)
    names = sorted(graph.nodes)
    pairs = []
    for _ in range(count):
        pairs.append((rng.choice(names), rng.choice(names)))
    return pairs


def check_tree(graph, parents, start, clearance):
    """Assert that an RRT parent map is a real, authorized tree rooted at start."""
    assert parents[start] is None
    for node, parent in parents.items():
        assert can_access(graph, node, clearance), node + " is not authorized but is in the tree"
        if node == start:
            continue
        assert parent is not None, "only the root may have parent None"
        assert parent in parents, "parent must itself be in the tree"
        assert graph.has_edge(node, parent), "tree edges must be real graph edges"
        # Following parents must reach the root without looping.
        seen = set()
        current = node
        while current is not None:
            assert current not in seen, "cycle in the RRT tree"
            seen.add(current)
            current = parents[current]
        assert start in seen


def synthetic_cases():
    """(structure, seed) pairs used by the batch tests."""
    cases = []
    for structure in ["sparse", "dense", "community"]:
        for seed in [0, 1, 2]:
            cases.append((structure, seed))
    return cases


# ------------------------------------------------- A* on the org graph

@pytest.mark.parametrize("clearance", CLEARANCES)
@pytest.mark.parametrize("query", EXAMPLE_QUERIES, ids=lambda q: q["name"])
def test_astar_org_queries_match_oracle(query, clearance):
    graph = build_org_graph()
    start, goal = query["start"], query["goal"]
    expected = oracle_length(graph, start, goal, clearance)
    for heuristic in [None, landmark_heuristic(graph, goal, clearance)]:
        result = astar(graph, start, goal, clearance, heuristic=heuristic)
        assert result["found"] == (expected is not None)
        if expected is None:
            assert result["path"] is None
            assert result["cost"] is None
        else:
            assert result["cost"] == expected
            assert is_valid_path(graph, result["path"], clearance)
            assert result["path"][0] == start and result["path"][-1] == goal
            assert path_cost(graph, result["path"]) == result["cost"]


def test_org_queries_show_clearance_effects():
    """Sanity check on the oracle itself: the staircase query really gets shorter with clearance."""
    graph = build_org_graph()
    lengths = []
    for clearance in CLEARANCES:
        result = astar(graph, "Authentication Migration Project", "Adopt OAuth 2.0 Decision", clearance)
        lengths.append(result["cost"])
    assert lengths == sorted(lengths, reverse=True)
    assert lengths[0] > lengths[3]


# ------------------------------------------------- edge cases (both algorithms)

def test_restricted_start_is_rejected_immediately():
    graph = build_org_graph()
    start, goal = "Chief Financial Officer", "Engineering Lead"  # CFO is Executive (3)
    for clearance in [0, 1, 2]:
        a = astar(graph, start, goal, clearance)
        assert not a["found"] and a["path"] is None and a["nodes_expanded"] == 0
        r = rrt(graph, start, goal, clearance, random_seed=0)
        assert not r["found"] and r["path"] is None and r["iterations"] == 0
        assert r["parents"] == {}  # nothing (in particular not the CFO) is put in the tree


def test_restricted_goal_is_rejected_immediately():
    graph = build_org_graph()
    start, goal = "Product Manager", "Change Billing Provider Decision"  # goal is Executive
    for clearance in [0, 1, 2]:
        a = astar(graph, start, goal, clearance, heuristic=landmark_heuristic(graph, goal, clearance))
        assert not a["found"] and a["nodes_expanded"] == 0
        r = rrt(graph, start, goal, clearance, random_seed=0)
        assert not r["found"] and r["iterations"] == 0 and r["tree_size"] == 0


def test_start_equals_goal():
    graph = build_org_graph()
    a = astar(graph, "Security Team", "Security Team", 1)
    assert a["found"] and a["path"] == ["Security Team"] and a["cost"] == 0
    r = rrt(graph, "Security Team", "Security Team", 1, random_seed=0)
    assert r["found"] and r["path"] == ["Security Team"] and r["cost"] == 0
    assert r["iterations"] == 0 and r["tree_size"] == 1
    # ...but not when the user may not see that node at all.
    assert not astar(graph, "Security Team", "Security Team", 0)["found"]
    assert not rrt(graph, "Security Team", "Security Team", 0, random_seed=0)["found"]


def test_unreachable_authorized_goal():
    """Goal is visible to the user but every route to it is blocked.

    A* proves it by emptying its frontier. RRT cannot prove it: it keeps sampling
    until its iteration budget runs out (iterations == max_iterations), and its
    tree ends up covering exactly the start's authorized component.
    """
    graph = build_org_graph()
    start, goal, clearance = "Customer Analytics Project", "Data Retention Policy Document", 1
    assert can_access(graph, goal, clearance)
    assert oracle_length(graph, start, goal, clearance) is None

    a = astar(graph, start, goal, clearance)
    assert not a["found"]
    component = nx.node_connected_component(subgraph_for_clearance(graph, clearance), start)
    assert a["nodes_expanded"] == len(component)  # A* explored everything it could reach

    r = rrt(graph, start, goal, clearance, max_iterations=300, random_seed=0)
    assert not r["found"] and r["path"] is None and r["cost"] is None
    assert r["iterations"] == 300
    assert set(r["parents"]) == component
    check_tree(graph, r["parents"], start, clearance)


def test_astar_weighted_edges_prefers_cheaper_longer_path():
    # s-g directly costs 10; s-a-b-g costs 3.
    graph = make_graph({"s": 0, "a": 0, "b": 0, "g": 0},
                       [("s", "g", 10), ("s", "a", 1), ("a", "b", 1), ("b", "g", 1)])
    result = astar(graph, "s", "g", 0)
    assert result["path"] == ["s", "a", "b", "g"]
    assert result["cost"] == 3 == oracle_length(graph, "s", "g", 0)


def test_astar_weighted_edges_respects_clearance():
    # Same graph, but the cheap route goes through a Confidential node.
    graph = make_graph({"s": 0, "a": 2, "b": 0, "g": 0},
                       [("s", "g", 10), ("s", "a", 1), ("a", "b", 1), ("b", "g", 1)])
    assert astar(graph, "s", "g", 0)["path"] == ["s", "g"]
    assert astar(graph, "s", "g", 2)["path"] == ["s", "a", "b", "g"]


# ------------------------------------------------- A* on synthetic graphs

@pytest.mark.parametrize("structure,seed", synthetic_cases())
def test_astar_optimal_and_landmarks_help(structure, seed):
    graph = build_synthetic_graph(60, structure, seed)
    total_plain = 0
    total_landmark = 0
    for clearance in CLEARANCES:
        landmarks = choose_landmarks(graph, NUM_LANDMARKS, clearance, seed=0)
        distances = compute_landmark_distances(graph, landmarks, clearance)
        for start, goal in random_queries(graph, 12, seed * 100 + clearance):
            expected = oracle_length(graph, start, goal, clearance)
            plain = astar(graph, start, goal, clearance)
            heuristic = make_landmark_heuristic(distances, goal)
            alt = astar(graph, start, goal, clearance, heuristic=heuristic)
            for result in [plain, alt]:
                assert result["found"] == (expected is not None)
                if expected is not None:
                    assert result["cost"] == expected
                    assert is_valid_path(graph, result["path"], clearance)
                    assert result["path"][0] == start and result["path"][-1] == goal
            total_plain += plain["nodes_expanded"]
            total_landmark += alt["nodes_expanded"]
    # Not guaranteed query-by-query (tie-breaking), but over a batch it must not be worse.
    assert total_landmark <= total_plain


@pytest.mark.parametrize("structure,seed", synthetic_cases())
def test_landmark_heuristic_admissible_and_consistent(structure, seed):
    graph = build_synthetic_graph(60, structure, seed)
    for clearance in CLEARANCES:
        sub = subgraph_for_clearance(graph, clearance)
        landmarks = choose_landmarks(graph, NUM_LANDMARKS, clearance, seed=0)
        for landmark in landmarks:
            assert can_access(graph, landmark, clearance)
        distances = compute_landmark_distances(graph, landmarks, clearance)
        for goal in sorted(sub.nodes)[::7]:  # every 7th authorized node as a goal
            h = make_landmark_heuristic(distances, goal)
            assert h(goal) == 0
            true_dist = nx.single_source_shortest_path_length(sub, goal)
            for node, d in true_dist.items():
                assert h(node) <= d, "h overestimates at " + node
            for u, v in sub.edges:
                weight = sub.edges[u, v]["weight"]
                assert h(u) <= weight + h(v)
                assert h(v) <= weight + h(u)


def test_landmarks_spread_over_components():
    """Farthest-point selection should give each connected component a landmark first."""
    graph = make_graph({"a": 0, "b": 0, "c": 0, "x": 0, "y": 0},
                       [("a", "b"), ("b", "c"), ("x", "y")])
    landmarks = choose_landmarks(graph, 2, 0, seed=0)
    assert len(landmarks) == 2
    first_component = nx.node_connected_component(graph, landmarks[0])
    assert landmarks[1] not in first_component


# ------------------------------------------------- nearest_and_steer by hand

def line_with_branch():
    """a - b - c - d - e  (a public line), plus an isolated pair g - h."""
    return make_graph({"a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "g": 0, "h": 0},
                      [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("g", "h")])


def test_nearest_and_steer_picks_hop_closest_and_steps_one_edge():
    graph = line_with_branch()
    tree = {"a": None, "b": "a"}
    nearest, new_node, visited = nearest_and_steer(graph, tree, "e", 0)
    # b is 3 hops from e, a is 4: b is nearest; the step toward e is c.
    assert nearest == "b"
    assert new_node == "c"
    assert graph.has_edge(nearest, new_node)
    sub = subgraph_for_clearance(graph, 0)
    assert nx.shortest_path_length(sub, new_node, "e") == nx.shortest_path_length(sub, nearest, "e") - 1
    assert visited == 3  # BFS popped e, d, c before discovering b


def test_nearest_and_steer_adjacent_sample_is_added_directly():
    graph = line_with_branch()
    nearest, new_node, visited = nearest_and_steer(graph, {"a": None, "b": "a"}, "c", 0)
    assert (nearest, new_node, visited) == ("b", "c", 1)


def test_nearest_and_steer_sample_already_in_tree():
    graph = line_with_branch()
    assert nearest_and_steer(graph, {"a": None, "b": "a"}, "b", 0) == ("b", None, 0)


def test_nearest_and_steer_sample_in_other_component():
    graph = line_with_branch()
    nearest, new_node, visited = nearest_and_steer(graph, {"a": None}, "g", 0)
    assert nearest is None and new_node is None
    assert visited == 2  # it had to search the whole {g, h} component to know


def test_nearest_and_steer_restricted_node_changes_nearest():
    # Tree is {t1, t2}. From sample s, t1 is 2 hops away via restricted r,
    # t2 is 3 hops away via public x, y.
    graph = make_graph({"s": 0, "r": 3, "t1": 0, "x": 0, "y": 0, "t2": 0},
                       [("s", "r"), ("r", "t1"), ("s", "x"), ("x", "y"), ("y", "t2"), ("t1", "t2")])
    tree = {"t1": None, "t2": "t1"}
    assert nearest_and_steer(graph, tree, "s", 3)[:2] == ("t1", "r")
    # At clearance 0, r is an obstacle, so t2 becomes nearest and the step is y (never r).
    assert nearest_and_steer(graph, tree, "s", 0)[:2] == ("t2", "y")


# ------------------------------------------------- RRT

def test_rrt_org_queries_valid_and_complete():
    """With a generous budget RRT should find every reachable org query, never an illegal one."""
    graph = build_org_graph()
    for query in EXAMPLE_QUERIES:
        for clearance in CLEARANCES:
            expected = oracle_length(graph, query["start"], query["goal"], clearance)
            for seed in range(3):
                r = rrt(graph, query["start"], query["goal"], clearance,
                        max_iterations=2000, random_seed=seed)
                assert r["found"] == (expected is not None), (query["name"], clearance, seed)
                assert r["iterations"] <= 2000
                assert r["tree_size"] == len(r["parents"])
                if r["parents"]:
                    check_tree(graph, r["parents"], query["start"], clearance)
                if r["found"]:
                    assert is_valid_path(graph, r["path"], clearance)
                    assert r["path"][0] == query["start"] and r["path"][-1] == query["goal"]
                    assert r["cost"] == path_cost(graph, r["path"]) >= expected


@pytest.mark.parametrize("structure", ["sparse", "dense", "community"])
def test_rrt_synthetic_valid_tree_and_never_better_than_optimal(structure):
    graph = build_synthetic_graph(60, structure, 3)
    for clearance in CLEARANCES:
        for i, (start, goal) in enumerate(random_queries(graph, 8, 50 + clearance)):
            expected = oracle_length(graph, start, goal, clearance)
            r = rrt(graph, start, goal, clearance, max_iterations=1500, random_seed=i)
            assert r["iterations"] <= 1500
            assert r["tree_size"] == len(r["parents"])
            if not can_access(graph, start, clearance) or not can_access(graph, goal, clearance):
                assert r["parents"] == {} and not r["found"]
                continue
            check_tree(graph, r["parents"], start, clearance)
            if expected is None:
                assert not r["found"]
            if r["found"]:
                assert is_valid_path(graph, r["path"], clearance)
                assert r["cost"] >= expected
                # The returned path is exactly the tree path from start to goal.
                if len(r["path"]) > 1:
                    assert r["parents"][goal] == r["path"][-2]


def test_rrt_same_seed_is_reproducible():
    graph = build_synthetic_graph(80, "dense", 7)
    names = sorted(graph.nodes)
    start, goal = names[0], names[-1]
    first = rrt(graph, start, goal, 3, random_seed=42)
    second = rrt(graph, start, goal, 3, random_seed=42)
    assert first["found"]
    assert first["path"] == second["path"]
    assert first["parents"] == second["parents"]
    assert first["iterations"] == second["iterations"]
    assert first["bfs_nodes_visited"] == second["bfs_nodes_visited"]


def test_rrt_different_seeds_can_give_different_trees():
    graph = build_synthetic_graph(80, "dense", 7)
    names = sorted(graph.nodes)
    start, goal = names[0], names[-1]
    trees = []
    for seed in range(10):
        trees.append(rrt(graph, start, goal, 3, random_seed=seed)["parents"])
    distinct = []
    for tree in trees:
        if tree not in distinct:
            distinct.append(tree)
    assert len(distinct) > 1


def test_rrt_tiny_budget_fails_on_long_path():
    graph = path_graph(30)
    r = rrt(graph, "n00", "n29", 0, max_iterations=5, random_seed=0)
    assert not r["found"] and r["path"] is None
    assert r["iterations"] == 5
    # Each iteration adds at most one node, so the tree is at most 6 nodes.
    assert r["tree_size"] <= 6
    check_tree(graph, r["parents"], "n00", 0)


def test_rrt_goal_bias_one_on_path_graph_is_greedy():
    """With goal_sample_rate=1.0 every sample is the goal, so each iteration
    steps one edge straight toward it: no wasted iterations, no side branches."""
    graph = path_graph(15)
    r = rrt(graph, "n00", "n14", 0, goal_sample_rate=1.0, random_seed=0)
    assert r["found"]
    assert r["path"] == ["n%02d" % i for i in range(15)]
    assert r["iterations"] == 14
    assert r["tree_size"] == 15


def test_rrt_goal_bias_one_on_branching_tree_ignores_side_branches():
    #        root
    #       /    \
    #      l1     r1
    #      |      |
    #      l2     r2 (goal)
    graph = make_graph({"root": 0, "l1": 0, "l2": 0, "r1": 0, "r2": 0},
                       [("root", "l1"), ("l1", "l2"), ("root", "r1"), ("r1", "r2")])
    r = rrt(graph, "root", "r2", 0, goal_sample_rate=1.0, random_seed=0)
    assert r["path"] == ["root", "r1", "r2"]
    assert set(r["parents"]) == {"root", "r1", "r2"}


@pytest.mark.parametrize("structure", ["sparse", "dense", "community"])
def test_rrt_goal_bias_one_finds_optimal_path(structure):
    """Observation: with goal_sample_rate=1.0 the graph RRT degenerates into
    "walk along a BFS shortest path from the goal", so it is always optimal and
    uses exactly (optimal length) iterations."""
    graph = build_synthetic_graph(60, structure, 4)
    for clearance in CLEARANCES:
        for start, goal in random_queries(graph, 6, clearance):
            expected = oracle_length(graph, start, goal, clearance)
            if expected is None:
                continue
            r = rrt(graph, start, goal, clearance, goal_sample_rate=1.0, random_seed=0)
            assert r["found"] and r["cost"] == expected
            assert r["iterations"] == expected


def test_rrt_never_puts_restricted_node_in_tree_on_org_graph():
    """Run until the budget runs out on an unreachable goal, so the tree grows as large
    as it can, and check no restricted node ever sneaks in."""
    graph = build_org_graph()
    for clearance in [0, 1, 2]:
        for seed in range(3):
            r = rrt(graph, "Engineering Lead", "Release Notes Document", clearance,
                    max_iterations=500, goal_sample_rate=0.0, random_seed=seed)
            for node in r["parents"]:
                assert graph.nodes[node]["clearance"] <= clearance


def test_nearest_and_steer_breaks_distance_ties_randomly():
    # Tree {a, z}; sample s is 2 hops from both (s-ma-a and s-mz-z).
    # Without random tie-breaking 'a' (alphabetically first) would always win.
    graph = make_graph({"a": 0, "z": 0, "s": 0, "ma": 0, "mz": 0},
                       [("s", "ma"), ("ma", "a"), ("s", "mz"), ("mz", "z")])
    tree = {"a": None, "z": "a"}  # parent of z is irrelevant for this check
    chosen = set()
    for seed in range(20):
        nearest, new_node, _ = nearest_and_steer(graph, tree, "s", 0, random.Random(seed))
        assert graph.has_edge(nearest, new_node)
        assert new_node in ("ma", "mz")
        chosen.add(nearest)
    assert chosen == {"a", "z"}

# ==========================================================================
# Graph and authorization tests (graph.py)
# ==========================================================================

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


def test_start_equals_goal_query(org):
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
