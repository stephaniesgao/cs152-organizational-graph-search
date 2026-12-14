# A* and beam search for picking the cheapest set of documents that covers everything a task needs.
#
# state: the set of requirements covered so far (a frozenset of topic ids).
#   two packages that cover the same requirements have the same options left and the same
#   remaining cost, so we only keep the cheaper one. the documents are recovered from parent pointers.
# action: add a document that covers at least one requirement we don't have yet.
# cost: the document's token count. path cost = total tokens in the package.
#
# this is weighted set cover, which is NP-hard (Karp 1972: https://doi.org/10.1007/978-1-4684-2001-2_9),
# so in the worst case A* looks at up to 2^R states for R requirements.

from __future__ import annotations

import heapq  # https://docs.python.org/3/library/heapq.html
import math
import time


def make_problem(documents: dict, requirements, budget=None) -> dict:
    # documents: {doc id: (tokens, topics)}, only documents the user can access
    wanted = frozenset(requirements)
    usable = {}
    for doc_id in sorted(documents):
        tokens, topics = documents[doc_id]
        if tokens <= 0:
            raise ValueError("token costs have to be positive: " + doc_id)
        covers = frozenset(topics) & wanted
        # documents that don't cover anything we need can never be a useful action
        if covers:
            usable[doc_id] = (tokens, covers)

    # cheapest document for each requirement (used by the heuristic)
    cheapest = {}
    for req in wanted:
        for tokens, covers in usable.values():
            if req in covers and (req not in cheapest or tokens < cheapest[req]):
                cheapest[req] = tokens

    if budget is None:
        budget = math.inf
    return {"requirements": wanted, "documents": usable, "budget": budget, "cheapest": cheapest}


# both algorithms use these same three functions, so they search the exact same problem

def get_successors(problem: dict, state: frozenset) -> list:
    # every document that adds something new. a document we already picked covers
    # nothing new, so the same document can't be added twice.
    result = []
    for doc_id, (tokens, covers) in problem["documents"].items():
        if not covers.issubset(state):
            result.append((doc_id, state | covers, tokens))
    return result


def heuristic(problem: dict, state: frozenset, kind: str = "max") -> float:
    # "max" = the most expensive "cheapest document" among the requirements still missing.
    #   admissible: whatever we add later has to include some document covering that requirement.
    #   (we take the max, not the sum, because one document can cover several requirements.)
    #   consistent: adding a document d either covers requirement r, so r's cheapest document
    #   costs at most cost(d), or leaves r missing, so h(next) still counts it. so h(n) <= cost(d) + h(next).
    # "zero" = h is always 0, which turns A* into uniform-cost search.
    # if a requirement has no document at all, the task can't be finished, so h is infinite.
    biggest = 0
    for req in problem["requirements"] - state:
        if req not in problem["cheapest"]:
            return math.inf
        if kind == "max" and problem["cheapest"][req] > biggest:
            biggest = problem["cheapest"][req]
    return biggest


def make_result(problem, found, documents, cost, covered, reason, stats, start_time):
    return {
        "found": found,
        "documents": list(documents),
        "cost": cost,
        "covered": covered,
        "missing": problem["requirements"] - covered,
        "reason": reason,          # solved, uncoverable, over_budget or beam_exhausted
        "expanded": stats["expanded"],
        "generated": stats["generated"],
        "peak_frontier": stats["peak_frontier"],
        "level_sizes": stats.get("level_sizes", []),
        "runtime": time.perf_counter() - start_time,
    }


def is_better_partial(new, old):
    # for failed searches we report the package that covered the most (then the cheapest)
    if old is None:
        return True
    if len(new["covered"]) != len(old["covered"]):
        return len(new["covered"]) > len(old["covered"])
    return new["cost"] < old["cost"]


def coverable_part(problem: dict) -> dict:
    # same problem, but only asking for the requirements that some document actually covers.
    # used when the full task is impossible, so we can still return the best partial package.
    reachable = frozenset()
    for _, covers in problem["documents"].values():
        reachable = reachable | covers
    return make_problem(problem["documents"], reachable, problem["budget"])


def partial_result(problem, sub_result):
    # wraps the answer to the coverable part as a failed answer to the full task
    sub_result["found"] = False
    sub_result["reason"] = "uncoverable"
    sub_result["missing"] = problem["requirements"] - sub_result["covered"]
    return sub_result


# A* (Hart, Nilsson and Raphael 1968: https://doi.org/10.1109/TSSC.1968.300136, AIMA ch. 3: https://aima.cs.berkeley.edu/)

def reconstruct_documents(parents: dict, state: frozenset) -> list:
    documents = []
    while parents[state] is not None:
        previous_state, doc_id = parents[state]
        documents.append(doc_id)
        state = previous_state
    documents.reverse()
    return documents


def astar(problem: dict, heuristic_kind: str = "max") -> dict:
    start_time = time.perf_counter()
    stats = {"expanded": 0, "generated": 0, "peak_frontier": 0}
    start = frozenset()

    h_start = heuristic(problem, start, heuristic_kind)
    if h_start == math.inf:
        # some requirement has no accessible document: solve what we can and report the rest as missing
        return partial_result(problem, astar(coverable_part(problem), heuristic_kind))
    if h_start > problem["budget"]:
        return make_result(problem, False, [], 0, start, "over_budget", stats, start_time)

    # step 1: frontier is a heap of (f, counter, g, state). the counter breaks ties so the order is fixed
    counter = 0
    frontier = [(h_start, counter, 0, start)]
    best_g = {start: 0}
    parents = {start: None}
    closed = set()
    best_partial = None

    while frontier:
        if len(frontier) > stats["peak_frontier"]:
            stats["peak_frontier"] = len(frontier)

        # step 2: pick the state with the lowest f = g + h
        f, _, g, state = heapq.heappop(frontier)

        # skip old copies of a state we already reached more cheaply
        if state in closed or g > best_g[state]:
            continue

        # step 3: goal test when popped (not when pushed) so a cheaper package can't be missed
        if state == problem["requirements"]:
            documents = reconstruct_documents(parents, state)
            return make_result(problem, True, documents, g, state, "solved", stats, start_time)

        closed.add(state)
        stats["expanded"] += 1
        partial = {"covered": state, "cost": g}
        if is_better_partial(partial, best_partial):
            best_partial = partial
            best_partial["documents"] = reconstruct_documents(parents, state)

        # step 4: expand
        for doc_id, next_state, tokens in get_successors(problem, state):
            stats["generated"] += 1
            new_g = g + tokens
            # closed states never need reopening because the heuristic is consistent
            if next_state in closed:
                continue
            if next_state in best_g and new_g >= best_g[next_state]:
                continue
            h = heuristic(problem, next_state, heuristic_kind)
            # step 5: drop anything that can't fit the budget (safe since h never overestimates)
            if new_g + h > problem["budget"]:
                continue
            # step 6: remember the cheaper route and add it to the frontier
            best_g[next_state] = new_g
            parents[next_state] = (state, doc_id)
            counter += 1
            heapq.heappush(frontier, (new_g + h, counter, new_g, next_state))

    # frontier is empty: every package that covers everything goes over the budget
    return make_result(problem, False, best_partial["documents"], best_partial["cost"],
                       best_partial["covered"], "over_budget", stats, start_time)


# beam search (Lowerre 1976, the Harpy speech system; AIMA ch. 4 "local beam search").
# same states, successors, costs and f = g + h as A*. the only difference: at each depth it keeps
# just the best `width` states and throws the rest away, so it can miss the cheapest package.

def beam_search(problem: dict, width: int, heuristic_kind: str = "max") -> dict:
    if width < 1:
        raise ValueError("beam width has to be at least 1")
    start_time = time.perf_counter()
    stats = {"expanded": 0, "generated": 0, "peak_frontier": 0, "level_sizes": []}
    start = frozenset()

    h_start = heuristic(problem, start, heuristic_kind)
    if h_start == math.inf:
        return partial_result(problem, beam_search(coverable_part(problem), width, heuristic_kind))
    if h_start > problem["budget"]:
        return make_result(problem, False, [], 0, start, "over_budget", stats, start_time)

    # nothing to find (a task with no requirements)
    if start == problem["requirements"]:
        return make_result(problem, True, [], 0, start, "solved", stats, start_time)

    # each beam entry is (g, state, documents picked so far)
    beam = [(0, start, [])]
    best_goal = None        # cheapest complete package seen at any depth
    best_partial = None

    # every step covers at least one new requirement, so this runs at most R times
    while beam:
        stats["level_sizes"].append(len(beam))
        next_level = {}     # state -> (g, documents), keeping the cheaper one if two packages tie

        for g, state, documents in beam:
            stats["expanded"] += 1
            partial = {"covered": state, "cost": g, "documents": documents}
            if is_better_partial(partial, best_partial):
                best_partial = partial

            for doc_id, next_state, tokens in get_successors(problem, state):
                stats["generated"] += 1
                new_g = g + tokens
                f = new_g + heuristic(problem, next_state, heuristic_kind)
                if f > problem["budget"]:
                    continue
                # can't beat a complete package we already found
                if best_goal is not None and f >= best_goal[0]:
                    continue
                new_documents = documents + [doc_id]
                if next_state == problem["requirements"]:
                    # the first goal isn't always the cheapest, so save it and keep searching
                    best_goal = (new_g, next_state, new_documents)
                    continue
                if next_state not in next_level or new_g < next_level[next_state][0]:
                    next_level[next_state] = (new_g, new_documents)

        if len(next_level) > stats["peak_frontier"]:
            stats["peak_frontier"] = len(next_level)

        # score the candidates and keep the best `width` of them
        scored = []
        for state, (g, documents) in next_level.items():
            f = g + heuristic(problem, state, heuristic_kind)
            if best_goal is None or f < best_goal[0]:
                # ties are broken by g, then by the documents' names, so every run gives the same answer
                scored.append((f, g, sorted(documents), state, documents))
        scored.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
        beam = []
        for _, g, _, state, documents in scored[:width]:
            beam.append((g, state, documents))

    if best_goal is not None:
        g, state, documents = best_goal
        return make_result(problem, True, documents, g, state, "solved", stats, start_time)
    # with no budget this can't happen if every requirement has a document (any partial package
    # can be finished). with a budget, the beam can throw away every route that would fit.
    return make_result(problem, False, best_partial["documents"], best_partial["cost"],
                       best_partial["covered"], "beam_exhausted", stats, start_time)
