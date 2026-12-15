# Tests for the datasets and the answer key

import itertools  # https://docs.python.org/3/library/itertools.html#itertools.combinations
import json
import random

import pytest  # https://docs.pytest.org/en/stable/how-to/parametrize.html

import build_dataset
from core.graph import build_graph

BASE = build_dataset.base_dataset()


def build(name):
    if name == "base":
        return BASE
    return build_dataset.scaled_dataset(int(name), seed=int(name))


@pytest.mark.parametrize("name", ["base", "100", "150", "200"])
def test_data_is_valid_and_matches_saved_files(name):
    data = build(name)
    assert build_dataset.validate(data) == []
    with open("data/company_" + name + ".json") as f:
        assert json.load(f) == json.loads(json.dumps(data))  # rebuilding gives the same file


def test_base_company_size():
    assert 6 <= len(BASE["departments"]) <= 8
    assert 8 <= len(BASE["projects"]) <= 12
    assert 15 <= len(BASE["employees"]) <= 20
    assert 40 <= len(BASE["documents"]) <= 60
    assert 10 <= len(BASE["decisions"]) <= 15
    assert 10 <= len(BASE["topics"]) <= 15
    assert 100 <= build_graph(BASE).number_of_nodes() <= 130


def test_bigger_versions_keep_the_base_company():
    for size in [100, 150, 200]:
        data = build_dataset.scaled_dataset(size, seed=size)
        assert len(data["documents"]) >= size
        docs = {doc["id"]: doc for doc in data["documents"]}
        for doc in BASE["documents"]:
            assert docs[doc["id"]] == doc


def test_graph_is_not_a_tree():
    # a plain hierarchy would have one link fewer than it has nodes
    graph = build_graph(BASE)
    org = graph.subgraph([n for n in graph if graph.nodes[n]["type"] != "topic"]).to_undirected()
    assert org.number_of_edges() > 2 * org.number_of_nodes()


def test_tasks_include_easy_and_impossible_cases():
    key = build_dataset.answer_key(BASE)
    assert any(t["achievable"] and t["clearance"] == 1 for t in key)
    assert any(not t["achievable"] for t in key)
    # for some tasks the cheapest package changes with clearance
    changes = 0
    for task in BASE["tasks"]:
        costs = {t["optimal_cost"] for t in key if t["task"] == task["id"] and t["achievable"]}
        if len(costs) > 1:
            changes += 1
    assert changes >= 2


def brute_force_covers(documents, requirements):
    # every combination that covers everything and where no document could be dropped
    result = set()
    for size in range(1, len(requirements) + 1):
        for combo in itertools.combinations(sorted(documents), size):
            covered = set()
            for doc_id in combo:
                covered |= documents[doc_id]
            if requirements <= covered and build_dataset.still_needed(documents, list(combo)):
                result.add(frozenset(combo))
    return result


@pytest.mark.parametrize("seed", range(40))
def test_minimal_covers_matches_brute_force(seed):
    rng = random.Random(seed)
    requirements = frozenset(["r0", "r1", "r2", "r3"])
    documents = {}
    for i in range(9):
        documents["d" + str(i)] = frozenset(rng.sample(sorted(requirements), rng.randint(1, 3)))
    assert set(build_dataset.minimal_covers(documents, requirements)) == brute_force_covers(documents, requirements)


def test_answer_key_makes_sense():
    # The optimal package has to be made of eligible documents, cover every requirement and add up to the cost
    documents = {doc["id"]: doc for doc in BASE["documents"]}
    tasks = {task["id"]: task for task in BASE["tasks"]}
    for t in build_dataset.answer_key(BASE):
        if not t["achievable"]:
            assert t["missing_requirements"]
            continue
        assert set(t["optimal_documents"]) <= set(t["eligible_documents"])
        covered = set()
        cost = 0
        for doc_id in t["optimal_documents"]:
            covered |= set(documents[doc_id]["topics"])
            cost += documents[doc_id]["tokens"]
        assert set(tasks[t["task"]]["requirements"]) <= covered
        assert cost == t["optimal_cost"]


def test_validation_catches_overwritten_edges_and_topic_mismatches():
    # a DiGraph keeps one edge per (source, target), so two relationship types there would clash
    data = json.loads(json.dumps(BASE))
    first = data["relationships"][0]
    data["relationships"].append({"source": first["source"], "target": first["target"], "type": "related_to"})
    assert any("two relationship types" in p for p in build_dataset.validate(data))
    data = json.loads(json.dumps(BASE))
    data["documents"][0]["topics"].append("security")
    assert any("covers relationships" in p for p in build_dataset.validate(data))
