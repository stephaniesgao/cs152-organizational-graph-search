# tests for the knowledge-base datasets and their ground truth. run with: pytest -q

import itertools
import json
import random

import pytest

import build_dataset
from graph import build_graph

SIZES = {"base": None, "100": 100, "150": 150, "200": 200}


def build(name):
    if name == "base":
        return build_dataset.base_dataset()
    return build_dataset.scaled_dataset(SIZES[name], seed=SIZES[name])


@pytest.mark.parametrize("name", list(SIZES))
def test_datasets_pass_validation(name):
    assert build_dataset.validate(build(name)) == []


@pytest.mark.parametrize("name", list(SIZES))
def test_saved_files_match_a_fresh_build(name):
    # the JSON in data/ is reproducible from the code (json round trip turns tuples into lists)
    fresh = json.loads(json.dumps(build(name)))
    with open("data/company_%s.json" % name) as f:
        saved = json.load(f)
    assert fresh == saved


def test_base_counts_are_in_the_requested_ranges():
    data = build_dataset.base_dataset()
    assert 6 <= len(data["departments"]) <= 8
    assert 8 <= len(data["projects"]) <= 12
    assert 15 <= len(data["employees"]) <= 20
    assert 40 <= len(data["documents"]) <= 60
    assert 10 <= len(data["decisions"]) <= 15
    assert 10 <= len(data["topics"]) <= 15
    graph = build_graph(data)
    assert 100 <= graph.number_of_nodes() <= 130


def test_scaled_versions_keep_the_base_company():
    base = build_dataset.base_dataset()
    base_docs = {d["id"]: d for d in base["documents"]}
    for size in [100, 150, 200]:
        data = build_dataset.scaled_dataset(size, seed=size)
        assert len(data["documents"]) >= size
        scaled_docs = {d["id"]: d for d in data["documents"]}
        for doc_id, doc in base_docs.items():
            assert scaled_docs[doc_id] == doc
        assert data["tasks"] == base["tasks"]


def test_base_graph_is_not_a_tree():
    # an org that's just a hierarchy would have exactly n - 1 links between non-topic nodes
    graph = build_graph(build_dataset.base_dataset())
    org = graph.subgraph([n for n in graph if graph.nodes[n]["type"] != "topic"]).to_undirected()
    assert org.number_of_edges() > 2 * org.number_of_nodes()


def test_benchmark_has_easy_and_impossible_cases():
    truth = build_dataset.all_ground_truth(build_dataset.base_dataset())
    assert any(t["achievable"] and t["clearance"] == 1 for t in truth)
    assert any(not t["achievable"] for t in truth)
    assert any(not t["start_accessible"] for t in truth) or any(t["missing_requirements"] for t in truth)
    # the cheapest package changes with clearance for at least one task
    changes = 0
    for task in build_dataset.base_dataset()["tasks"]:
        costs = {t["optimal_cost"] for t in truth if t["task"] == task["id"] and t["achievable"]}
        if len(costs) > 1:
            changes += 1
    assert changes >= 2


def brute_force_covers(actions, requirements):
    # every subset that covers everything and where no document can be dropped
    names = sorted(actions)
    result = set()
    for size in range(1, len(requirements) + 1):
        for combo in itertools.combinations(names, size):
            covered = frozenset()
            for name in combo:
                covered = covered | actions[name][1]
            if not requirements <= covered:
                continue
            needed = True
            for name in combo:
                rest = frozenset()
                for other in combo:
                    if other != name:
                        rest = rest | actions[other][1]
                if requirements <= rest:
                    needed = False
            if needed:
                result.add(frozenset(combo))
    return result


@pytest.mark.parametrize("seed", range(40))
def test_minimal_cover_enumeration_matches_brute_force(seed):
    rng = random.Random(seed)
    requirements = frozenset("r%d" % i for i in range(4))
    actions = {}
    for i in range(9):
        actions["d%d" % i] = (rng.randint(1, 30) * 100, frozenset(rng.sample(sorted(requirements), rng.randint(1, 3))))
    assert set(build_dataset.minimal_covers(actions, requirements)) == brute_force_covers(actions, requirements)


def test_ground_truth_is_consistent_with_itself():
    for truth in build_dataset.all_ground_truth(build_dataset.base_dataset()):
        relevant = set(truth["relevant_documents"])
        assert set(truth["essential_documents"]) <= relevant
        assert set(truth["redundant_documents"]) <= relevant
        assert set(truth["optimal_documents"]) <= relevant
        assert relevant <= set(truth["discovered_documents"])
        if truth["achievable"]:
            assert truth["cheapest_covers"][0]["cost"] == truth["optimal_cost"]
            for doc in truth["essential_documents"]:
                assert doc in truth["optimal_documents"]
        else:
            assert truth["missing_requirements"]
