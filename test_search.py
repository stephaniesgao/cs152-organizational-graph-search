# tests for the search, discovery and access rules. run with: pytest -q   (https://docs.pytest.org/)
# A* is checked against brute force: try every subset of documents and keep the cheapest one that works

import itertools
import json
import math
import random

import pytest

from access import can_access
from candidates import OLD_STATUSES, discover_documents, task_documents
from graph import load_dataset, load_graph
from search import astar, beam_search, get_successors, heuristic, make_problem

WIDTHS = [1, 3, 5, 10]


def random_problem(seed, num_docs=8, num_reqs=5, budget=None):
    # random documents that each cover 1-3 requirements and cost 100-5000 tokens
    rng = random.Random(seed)
    requirements = ["r" + str(i) for i in range(num_reqs)]
    documents = {}
    for i in range(num_docs):
        documents["d" + str(i)] = (rng.randint(1, 50) * 100, rng.sample(requirements, rng.randint(1, 3)))
    return make_problem(documents, requirements, budget)


def brute_force(problem, covered=frozenset()):
    # cheapest way to cover everything not in `covered` (inf if there isn't one)
    best = math.inf
    names = sorted(problem["documents"])
    for size in range(len(names) + 1):
        for combo in itertools.combinations(names, size):
            cost = 0
            now_covered = covered
            for doc_id in combo:
                cost += problem["documents"][doc_id][0]
                now_covered = now_covered | problem["documents"][doc_id][1]
            if now_covered == problem["requirements"] and cost < best:
                best = cost
    return best


def check_package(problem, result):
    # a package has to be complete, within budget, and every document has to add something new
    covered = frozenset()
    for doc_id in result["documents"]:
        tokens, covers = problem["documents"][doc_id]
        assert not covers <= covered, doc_id + " didn't add anything new"
        covered = covered | covers
    assert covered == problem["requirements"]
    assert len(set(result["documents"])) == len(result["documents"])
    assert result["cost"] <= problem["budget"]


# A*

@pytest.mark.parametrize("seed", range(150))
def test_astar_matches_brute_force(seed):
    problem = random_problem(seed)
    best = brute_force(problem)
    for kind in ["max", "zero"]:
        result = astar(problem, kind)
        if best == math.inf:
            assert not result["found"]
        else:
            assert result["found"]
            assert result["cost"] == best
            check_package(problem, result)


@pytest.mark.parametrize("seed", range(60))
def test_astar_with_budget(seed):
    best = brute_force(random_problem(seed))
    if best == math.inf:
        return
    # just under the optimum nothing fits, at or over it A* still finds the optimum
    assert not astar(random_problem(seed, budget=best - 100))["found"]
    for budget in [best, best + 2000]:
        problem = random_problem(seed, budget=budget)
        result = astar(problem)
        assert result["cost"] == best
        check_package(problem, result)


@pytest.mark.parametrize("seed", range(60))
def test_heuristic_admissible_and_consistent(seed):
    problem = random_problem(seed, num_docs=7)
    if problem["impossible"]:
        return
    reqs = sorted(problem["requirements"])
    for size in range(len(reqs) + 1):
        for state in itertools.combinations(reqs, size):
            state = frozenset(state)
            h = heuristic(problem, state)
            assert h <= brute_force(problem, state)  # never more than the real remaining cost
            for _, next_state, tokens in get_successors(problem, state):
                assert h <= tokens + heuristic(problem, next_state)  # h(n) <= cost + h(n')


def test_heuristic_takes_max_not_sum():
    # one cheap document covers both, so adding up the cheapest for each would overestimate
    problem = make_problem({"both": (300, ["x", "y"]), "x": (200, ["x"]), "y": (250, ["y"])}, ["x", "y"])
    assert heuristic(problem, frozenset()) == 250
    assert astar(problem)["cost"] == 300


def test_heuristic_expands_no_more_than_uniform_cost():
    for seed in range(40):
        problem = random_problem(seed, num_docs=10, num_reqs=6)
        assert astar(problem)["cost"] == astar(problem, "zero")["cost"]
        assert astar(problem)["expanded"] <= astar(problem, "zero")["expanded"]


def test_successors_only_add_new_things():
    problem = make_problem({"a": (100, ["x"]), "b": (100, ["x", "y"])}, ["x", "y"])
    assert get_successors(problem, frozenset({"x", "y"})) == []
    assert [s[0] for s in get_successors(problem, frozenset({"x"}))] == ["b"]


# beam search

@pytest.mark.parametrize("seed", range(100))
def test_beam_search_gives_valid_packages(seed):
    problem = random_problem(seed, num_docs=10, num_reqs=6)
    best = astar(problem)
    for width in WIDTHS:
        result = beam_search(problem, width)
        assert max(result["beam_sizes"]) <= width
        assert len(result["beam_sizes"]) <= len(problem["requirements"]) + 1
        if best["found"]:
            # with no budget it always finds something, but maybe not the cheapest
            assert result["found"]
            check_package(problem, result)
            assert result["cost"] >= best["cost"]
        else:
            assert not result["found"]
            assert result["missing"] == best["missing"]


@pytest.mark.parametrize("seed", range(60))
def test_huge_beam_is_optimal(seed):
    # if nothing ever gets thrown away beam search tries everything, so it should match A*
    problem = random_problem(seed, num_docs=9)
    assert beam_search(problem, 1000000)["cost"] == astar(problem)["cost"]


@pytest.mark.parametrize("seed", range(60))
def test_beam_search_respects_budget(seed):
    best = brute_force(random_problem(seed))
    if best == math.inf:
        return
    problem = random_problem(seed, budget=int(best * 1.1))
    for width in WIDTHS:
        result = beam_search(problem, width)
        assert result["cost"] <= problem["budget"]
        if result["found"]:
            check_package(problem, result)


def test_beam_can_fail_where_astar_works():
    # width 1 keeps P (cheapest start) but P + Q + R = 12 doesn't fit in 10. A* finds W + R = 9
    documents = {"P": (2, ["a"]), "Q": (5, ["b"]), "R": (5, ["c"]), "W": (4, ["a", "b"])}
    problem = make_problem(documents, ["a", "b", "c"], budget=10)
    assert astar(problem)["cost"] == 9
    assert not beam_search(problem, 1)["found"]
    assert beam_search(problem, 3)["cost"] == 9


def test_beam_keeps_cheapest_goal_not_first():
    # "big" finishes at depth 1 but a1 + b1 at depth 2 is cheaper
    problem = make_problem({"big": (1000, ["a", "b"]), "a1": (100, ["a"]), "b1": (100, ["b"])}, ["a", "b"])
    result = beam_search(problem, 5)
    assert result["cost"] == 200
    assert sorted(result["documents"]) == ["a1", "b1"]


def test_narrow_beam_can_be_worse():
    documents = {"a": (100, ["a"]), "b": (900, ["b"]), "c": (900, ["c"]), "bc": (1000, ["b", "c"]),
                 "ab": (300, ["a", "b"]), "c2": (700, ["c"])}
    problem = make_problem(documents, ["a", "b", "c"])
    assert astar(problem)["cost"] == 1000
    assert beam_search(problem, 1)["cost"] > 1000
    assert beam_search(problem, 10)["cost"] == 1000


def test_beam_width_has_to_be_positive():
    with pytest.raises(ValueError):
        beam_search(random_problem(0), 0)


# edge cases

def test_no_requirements():
    problem = make_problem({"a": (100, ["x"])}, [])
    for result in [astar(problem), beam_search(problem, 1)]:
        assert result["found"] and result["documents"] == [] and result["cost"] == 0


def test_impossible_task_still_covers_what_it_can():
    problem = make_problem({"a": (100, ["x"]), "b": (300, ["x", "z"]), "c": (150, ["z"])}, ["x", "y", "z"])
    assert problem["impossible"] == frozenset({"y"})
    for result in [astar(problem), beam_search(problem, 3)]:
        assert not result["found"]
        assert result["missing"] == frozenset({"y"})
        assert sorted(result["documents"]) == ["a", "c"]


def test_no_documents():
    problem = make_problem({}, ["x"])
    for result in [astar(problem), beam_search(problem, 1)]:
        assert not result["found"] and result["documents"] == []


def test_zero_cost_documents_not_allowed():
    with pytest.raises(ValueError):
        make_problem({"a": (0, ["x"])}, ["x"])


def test_budget_smaller_than_any_document():
    problem = make_problem({"a": (500, ["x"])}, ["x"], budget=100)
    assert not astar(problem)["found"]
    assert not beam_search(problem, 3)["found"]


def test_ties_give_same_answer_every_time():
    problem = make_problem({"a": (100, ["x"]), "b": (100, ["x"]), "c": (100, ["y"]), "d": (100, ["y"])}, ["x", "y"])
    assert astar(problem)["documents"] == astar(problem)["documents"]
    assert beam_search(problem, 2)["documents"] == beam_search(problem, 2)["documents"]


# the real company

graph = load_graph("data/company_base.json")
data = load_dataset("data/company_base.json")


def test_access_rule():
    assert can_access(graph, "DOC-026", 1)  # general policy
    assert not can_access(graph, "DOC-030", 3)  # restricted incident report
    assert can_access(graph, "DOC-030", 4)
    assert not can_access(graph, "NOT-A-NODE", 4)


def test_discovery_routes_are_real_and_allowed():
    for task in data["tasks"]:
        for clearance in [1, 2, 3, 4]:
            for hops in [1, 2, 3]:
                for doc_id, route in discover_documents(graph, task["start"], clearance, hops).items():
                    assert route[0] == task["start"] and route[-1] == doc_id
                    assert len(route) - 1 <= hops
                    for node in route:
                        assert can_access(graph, node, clearance)
                        assert graph.nodes[node]["type"] != "topic"
                    for i in range(1, len(route)):
                        assert graph.has_edge(route[i - 1], route[i]) or graph.has_edge(route[i], route[i - 1])


def test_more_clearance_finds_at_least_as_much():
    for task in data["tasks"]:
        before = set()
        for clearance in [1, 2, 3, 4]:
            now = set(discover_documents(graph, task["start"], clearance))
            assert before <= now
            before = now


def test_restricted_start_finds_nothing():
    assert discover_documents(graph, "PRJ-12", 3) == {}
    assert discover_documents(graph, "PRJ-12", 4) != {}


def test_different_starts_find_different_documents():
    found = set()
    for task in data["tasks"]:
        found.add(frozenset(discover_documents(graph, task["start"], 4)))
    assert len(found) == len({task["start"] for task in data["tasks"]})


def test_old_documents_are_skipped():
    task = data["tasks"][1]
    discovered = discover_documents(graph, task["start"], 4)
    documents = task_documents(graph, discovered, task["requirements"])
    with_old = task_documents(graph, discovered, task["requirements"], include_old=True)
    for doc_id in documents:
        assert graph.nodes[doc_id]["status"] not in OLD_STATUSES
    assert set(documents) < set(with_old)


def test_restricted_documents_never_picked():
    for task in data["tasks"]:
        for clearance in [1, 2, 3, 4]:
            discovered = discover_documents(graph, task["start"], clearance)
            problem = make_problem(task_documents(graph, discovered, task["requirements"]), task["requirements"])
            for result in [astar(problem)] + [beam_search(problem, w) for w in WIDTHS]:
                for doc_id in result["documents"]:
                    assert graph.nodes[doc_id]["clearance"] <= clearance


@pytest.mark.parametrize("name", ["base", "100", "150", "200"])
def test_astar_matches_answer_key(name):
    company = load_graph("data/company_" + name + ".json")
    tasks = {task["id"]: task for task in load_dataset("data/company_" + name + ".json")["tasks"]}
    with open("data/ground_truth_" + name + ".json") as f:
        answers = json.load(f)
    for answer in answers:
        task = tasks[answer["task"]]
        discovered = discover_documents(company, task["start"], answer["clearance"])
        problem = make_problem(task_documents(company, discovered, task["requirements"]), task["requirements"])
        result = astar(problem)
        assert result["found"] == answer["achievable"]
        if answer["achievable"]:
            assert result["cost"] == answer["optimal_cost"]
        else:
            assert sorted(result["missing"]) == answer["missing_requirements"]
