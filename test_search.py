# tests for the search algorithms, candidate discovery and access rules. run with: pytest -q
# pytest: https://docs.pytest.org/
# small cases are checked against brute force: try every subset of documents and keep the cheapest that works.

import itertools
import json
import math
import random

import pytest

import search
from access import MAX_CLEARANCE, MIN_CLEARANCE, can_access
from candidates import STALE_STATUSES, discover_documents, task_documents
from graph import load_dataset, load_graph
from search import astar, beam_search, get_successors, heuristic, make_problem

BASE = "data/company_base.json"
WIDTHS = [1, 3, 5, 10]


# helpers

def random_problem(seed, num_docs=8, num_reqs=5, budget=None):
    # random documents covering 1-3 of the requirements, with costs from 100 to 5000 tokens
    rng = random.Random(seed)
    requirements = ["r%d" % i for i in range(num_reqs)]
    documents = {}
    for i in range(num_docs):
        topics = rng.sample(requirements, rng.randint(1, 3))
        documents["d%02d" % i] = (rng.randint(1, 50) * 100, topics)
    return make_problem(documents, requirements, budget)


def brute_force(problem, already_covered=frozenset()):
    # cheapest set of documents that covers whatever is still missing (inf if none), within the budget
    needed = problem["requirements"] - already_covered
    best = math.inf
    names = sorted(problem["documents"])
    for size in range(len(names) + 1):
        for combo in itertools.combinations(names, size):
            covered = frozenset()
            cost = 0
            for doc_id in combo:
                cost += problem["documents"][doc_id][0]
                covered = covered | problem["documents"][doc_id][1]
            if needed <= covered and cost < best:
                best = cost
    return best


def check_package(problem, result):
    # a returned package must be real, complete, non-redundant and within budget
    covered = frozenset()
    cost = 0
    assert len(result["documents"]) == len(set(result["documents"])), "a document was picked twice"
    for doc_id in result["documents"]:
        assert doc_id in problem["documents"], "picked a document that isn't an allowed action"
        tokens, covers = problem["documents"][doc_id]
        assert not covers <= covered, doc_id + " was added without covering anything new"
        covered = covered | covers
        cost += tokens
    assert covered == problem["requirements"]
    assert cost == result["cost"]
    assert cost <= problem["budget"]


def all_states(problem):
    reqs = sorted(problem["requirements"])
    for size in range(len(reqs) + 1):
        for combo in itertools.combinations(reqs, size):
            yield frozenset(combo)


# A*

@pytest.mark.parametrize("seed", range(150))
def test_astar_is_optimal_against_brute_force(seed):
    problem = random_problem(seed)
    best = brute_force(problem)
    for kind in ["max", "zero"]:
        result = astar(problem, kind)
        if best == math.inf:
            assert not result["found"]
        else:
            assert result["found"] and result["cost"] == best
            check_package(problem, result)


@pytest.mark.parametrize("seed", range(60))
def test_astar_is_optimal_with_a_budget(seed):
    rng = random.Random(1000 + seed)
    unlimited = brute_force(random_problem(seed))
    if unlimited == math.inf:
        return
    # budgets around the optimum: below it nothing fits, at or above it A* must find the optimum
    for budget in [unlimited - 100, unlimited, unlimited + rng.randint(0, 3000)]:
        problem = random_problem(seed, budget=budget)
        result = astar(problem)
        if budget < unlimited:
            assert not result["found"] and result["reason"] == "over_budget"
        else:
            assert result["found"] and result["cost"] == unlimited
            check_package(problem, result)


@pytest.mark.parametrize("seed", range(60))
def test_heuristic_is_admissible_and_consistent(seed):
    problem = random_problem(seed, num_docs=7, num_reqs=5)
    for state in all_states(problem):
        h = heuristic(problem, state)
        true_remaining = brute_force(problem, state)
        # admissible: never more than the real cheapest way to finish
        assert h <= true_remaining
        # consistent: h(n) <= cost(n, n') + h(n') for every move
        for _, next_state, tokens in get_successors(problem, state):
            assert h <= tokens + heuristic(problem, next_state)


def test_heuristic_is_zero_at_goal_and_infinite_when_uncoverable():
    problem = make_problem({"a": (100, ["x"])}, ["x", "y"])
    assert heuristic(problem, frozenset({"x", "y"})) == 0
    assert heuristic(problem, frozenset()) == math.inf


def test_heuristic_uses_max_not_sum():
    # one cheap document covers both requirements, so adding the two minimums would overestimate
    problem = make_problem({"both": (300, ["x", "y"]), "x_only": (200, ["x"]), "y_only": (250, ["y"])}, ["x", "y"])
    assert heuristic(problem, frozenset()) == 250
    assert astar(problem)["cost"] == 300


def test_uniform_cost_search_expands_at_least_as_much():
    for seed in range(40):
        problem = random_problem(seed, num_docs=10, num_reqs=6)
        informed = astar(problem, "max")
        uninformed = astar(problem, "zero")
        assert informed["cost"] == uninformed["cost"]
        assert informed["expanded"] <= uninformed["expanded"]


def test_redundant_documents_are_never_actions():
    problem = make_problem({"a": (100, ["x"]), "b": (100, ["x", "y"])}, ["x", "y"])
    names = [doc_id for doc_id, _, _ in get_successors(problem, frozenset({"x", "y"}))]
    assert names == []
    names = [doc_id for doc_id, _, _ in get_successors(problem, frozenset({"x"}))]
    assert names == ["b"]


# beam search

@pytest.mark.parametrize("seed", range(100))
def test_beam_returns_valid_packages_and_respects_width(seed):
    problem = random_problem(seed, num_docs=10, num_reqs=6)
    optimum = astar(problem)
    for width in WIDTHS:
        result = beam_search(problem, width)
        assert max(result["level_sizes"] or [0]) <= width
        assert len(result["level_sizes"]) <= len(problem["requirements"]) + 1
        if optimum["found"]:
            # no budget: if a package exists, beam search always finds one, but maybe a pricier one
            assert result["found"]
            check_package(problem, result)
            assert result["cost"] >= optimum["cost"]
        else:
            assert not result["found"] and result["reason"] == "uncoverable"
            assert result["missing"] == optimum["missing"]


@pytest.mark.parametrize("seed", range(60))
def test_wide_enough_beam_is_optimal(seed):
    # if nothing is ever cut, beam search is exhaustive and must match A*
    problem = random_problem(seed, num_docs=9, num_reqs=5)
    assert beam_search(problem, 10 ** 6)["cost"] == astar(problem)["cost"]


@pytest.mark.parametrize("seed", range(60))
def test_beam_with_budget_never_exceeds_it(seed):
    optimum = brute_force(random_problem(seed))
    if optimum == math.inf:
        return
    problem = random_problem(seed, budget=int(optimum * 1.1))
    for width in WIDTHS:
        result = beam_search(problem, width)
        if result["found"]:
            check_package(problem, result)
        else:
            assert result["reason"] == "beam_exhausted"
            assert result["cost"] <= problem["budget"]


def test_beam_can_fail_under_a_budget_where_astar_succeeds():
    # width 1 greedily keeps the cheap start (P, f = 7) but P + Q + R costs 12 > 10.
    # A* finds W + R = 9.
    documents = {"P": (2, ["a"]), "Q": (5, ["b"]), "R": (5, ["c"]), "W": (4, ["a", "b"])}
    problem = make_problem(documents, ["a", "b", "c"], budget=10)
    assert astar(problem)["cost"] == 9
    narrow = beam_search(problem, 1)
    assert not narrow["found"] and narrow["reason"] == "beam_exhausted"
    assert narrow["missing"]
    assert beam_search(problem, 3)["cost"] == 9


def test_beam_keeps_the_cheapest_goal_not_the_first():
    # the 1-document package is found at depth 1, but the 2-document package at depth 2 is cheaper
    documents = {"big": (1000, ["a", "b"]), "a1": (100, ["a"]), "b1": (100, ["b"])}
    problem = make_problem(documents, ["a", "b"])
    result = beam_search(problem, 5)
    assert result["cost"] == 200 and sorted(result["documents"]) == ["a1", "b1"]


def test_greedy_beam_can_be_suboptimal():
    # width 1 is fooled by the cheap single document; wider beams find the optimum
    documents = {"cheap_a": (100, ["a"]), "b": (900, ["b"]), "c": (900, ["c"]), "bc": (1000, ["b", "c"]),
                 "ab": (300, ["a", "b"]), "c2": (700, ["c"])}
    problem = make_problem(documents, ["a", "b", "c"])
    best = astar(problem)["cost"]
    costs = [beam_search(problem, w)["cost"] for w in WIDTHS]
    assert best == brute_force(problem)
    assert min(costs) == best
    for cost in costs:
        assert cost >= best


def test_beam_width_must_be_positive():
    with pytest.raises(ValueError):
        beam_search(random_problem(0), 0)


def test_both_algorithms_use_the_same_successors_and_heuristic(monkeypatch):
    calls = {"successors": 0, "heuristic": 0}
    real_successors = search.get_successors
    real_heuristic = search.heuristic

    def counting_successors(problem, state):
        calls["successors"] += 1
        return real_successors(problem, state)

    def counting_heuristic(problem, state, kind="max"):
        calls["heuristic"] += 1
        return real_heuristic(problem, state, kind)

    monkeypatch.setattr(search, "get_successors", counting_successors)
    monkeypatch.setattr(search, "heuristic", counting_heuristic)
    problem = random_problem(3)
    for run in [lambda: astar(problem), lambda: beam_search(problem, 3)]:
        calls["successors"] = calls["heuristic"] = 0
        run()
        assert calls["successors"] > 0 and calls["heuristic"] > 0


# edge cases

def test_no_requirements_is_solved_with_nothing():
    problem = make_problem({"a": (100, ["x"])}, [])
    for result in [astar(problem), beam_search(problem, 1)]:
        assert result["found"] and result["cost"] == 0 and result["documents"] == []


def test_uncoverable_requirement_is_reported_with_the_best_partial_package():
    documents = {"a": (100, ["x"]), "b": (300, ["x", "z"]), "c": (150, ["z"])}
    problem = make_problem(documents, ["x", "y", "z"])
    for result in [astar(problem), beam_search(problem, 3)]:
        assert not result["found"]
        assert result["reason"] == "uncoverable"
        assert result["missing"] == frozenset({"y"})
        # still the cheapest way to cover x and z
        assert sorted(result["documents"]) == ["a", "c"] and result["cost"] == 250


def test_no_documents_at_all():
    problem = make_problem({}, ["x"])
    for result in [astar(problem), beam_search(problem, 1)]:
        assert result["reason"] == "uncoverable" and result["documents"] == []
        assert result["missing"] == frozenset({"x"})


def test_non_positive_costs_are_rejected():
    with pytest.raises(ValueError):
        make_problem({"a": (0, ["x"])}, ["x"])


def test_ties_give_the_same_answer_every_run():
    documents = {"a": (100, ["x"]), "b": (100, ["x"]), "c": (100, ["y"]), "d": (100, ["y"])}
    problem = make_problem(documents, ["x", "y"])
    first = astar(problem)["documents"]
    for _ in range(5):
        assert astar(problem)["documents"] == first
        assert beam_search(problem, 2)["documents"] == beam_search(problem, 2)["documents"]
    assert astar(problem)["cost"] == 200


def test_budget_smaller_than_every_document():
    problem = make_problem({"a": (500, ["x"])}, ["x"], budget=100)
    assert astar(problem)["reason"] == "over_budget"
    assert beam_search(problem, 3)["reason"] == "over_budget"


# discovery and access on the real knowledge base

@pytest.fixture(scope="module")
def org():
    return load_graph(BASE), load_dataset(BASE)


def test_access_rule(org):
    graph, _ = org
    assert can_access(graph, "DOC-026", 1)       # general policy
    assert not can_access(graph, "DOC-030", 3)   # restricted incident report
    assert can_access(graph, "DOC-030", 4)
    assert not can_access(graph, "NOT-A-NODE", 4)


def test_discovery_routes_are_real_and_authorized(org):
    graph, data = org
    for task in data["tasks"]:
        for clearance in range(MIN_CLEARANCE, MAX_CLEARANCE + 1):
            for hops in [1, 2, 3]:
                found = discover_documents(graph, task["start"], clearance, hops)
                for doc_id, route in found.items():
                    assert route[0] == task["start"] and route[-1] == doc_id
                    assert len(route) - 1 <= hops
                    for node in route:
                        assert can_access(graph, node, clearance)
                        assert graph.nodes[node]["type"] != "topic"
                    for a, b in zip(route, route[1:]):
                        assert graph.has_edge(a, b) or graph.has_edge(b, a)


def test_more_clearance_or_hops_never_finds_less(org):
    graph, data = org
    for task in data["tasks"]:
        previous = set()
        for clearance in range(MIN_CLEARANCE, MAX_CLEARANCE + 1):
            found = set(discover_documents(graph, task["start"], clearance, 2))
            assert previous <= found
            previous = found
        assert set(discover_documents(graph, task["start"], 2, 1)) <= set(discover_documents(graph, task["start"], 2, 2))


def test_restricted_start_finds_nothing(org):
    graph, _ = org
    assert discover_documents(graph, "PRJ-12", 3) == {}
    assert discover_documents(graph, "PRJ-12", 4) != {}


def test_different_starts_find_different_documents(org):
    graph, data = org
    results = set()
    for task in data["tasks"]:
        results.add(frozenset(discover_documents(graph, task["start"], 4)))
    assert len(results) == len({t["start"] for t in data["tasks"]})


def test_stale_documents_are_not_actions(org):
    graph, data = org
    task = data["tasks"][1]
    found = discover_documents(graph, task["start"], 4)
    actions = task_documents(graph, found, task["requirements"])
    with_stale = task_documents(graph, found, task["requirements"], include_stale=True)
    for doc_id in actions:
        assert graph.nodes[doc_id]["status"] not in STALE_STATUSES
    assert set(actions) < set(with_stale)


def test_restricted_documents_never_reach_the_package(org):
    graph, data = org
    for task in data["tasks"]:
        for clearance in range(MIN_CLEARANCE, MAX_CLEARANCE + 1):
            found = discover_documents(graph, task["start"], clearance)
            problem = make_problem(task_documents(graph, found, task["requirements"]), task["requirements"])
            for doc_id in problem["documents"]:
                assert can_access(graph, doc_id, clearance)
            for result in [astar(problem)] + [beam_search(problem, w) for w in WIDTHS]:
                for doc_id in result["documents"]:
                    assert graph.nodes[doc_id]["clearance"] <= clearance


@pytest.mark.parametrize("name", ["base", "100", "150", "200"])
def test_astar_matches_the_ground_truth_files(name):
    path = "data/company_%s.json" % name
    graph, data = load_graph(path), load_dataset(path)
    tasks = {t["id"]: t for t in data["tasks"]}
    with open("data/ground_truth_%s.json" % name) as f:
        truths = json.load(f)
    for truth in truths:
        task = tasks[truth["task"]]
        found = discover_documents(graph, task["start"], truth["clearance"], truth["max_hops"])
        problem = make_problem(task_documents(graph, found, task["requirements"]), task["requirements"])
        result = astar(problem)
        assert result["found"] == truth["achievable"]
        if truth["achievable"]:
            assert result["cost"] == truth["optimal_cost"]
            check_package(problem, result)
        else:
            assert sorted(result["missing"]) == truth["missing_requirements"]
