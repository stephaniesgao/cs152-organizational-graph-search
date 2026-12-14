# A* and beam search for picking the cheapest set of documents that covers what a task needs.
#
# state = the set of requirements covered so far (a frozenset)
# action = add a document that covers at least one new requirement
# cost = the document's token count, so path cost = total tokens

import heapq  # https://docs.python.org/3/library/heapq.html
import math
import time


def make_problem(documents, requirements, budget=None):
    # documents is {doc_id: (tokens, topics)} with only the documents the user can access
    requirements = frozenset(requirements)
    usable = {}
    for doc_id in sorted(documents):
        tokens, topics = documents[doc_id]
        if tokens <= 0:
            raise ValueError("token cost has to be positive: " + doc_id)
        covers = frozenset(topics) & requirements
        if covers:  # skip documents that don't help at all
            usable[doc_id] = (tokens, covers)

    # cheapest document for each requirement (for the heuristic)
    cheapest = {}
    for tokens, covers in usable.values():
        for req in covers:
            if req not in cheapest or tokens < cheapest[req]:
                cheapest[req] = tokens

    if budget is None:
        budget = math.inf
    # if no document covers a requirement we can't finish the task,
    # so we search for the part we can cover and report the rest as missing
    goal = frozenset(cheapest)
    return {"requirements": requirements, "documents": usable, "budget": budget,
            "cheapest": cheapest, "goal": goal, "impossible": requirements - goal}


def get_successors(problem, covered):
    # every document that adds something new. a document we already have adds nothing,
    # so it can't be picked twice
    result = []
    for doc_id, (tokens, covers) in problem["documents"].items():
        if not covers <= covered:
            result.append((doc_id, covered | covers, tokens))
    return result


def heuristic(problem, covered, kind="max"):
    # for each missing requirement take its cheapest document, then take the biggest of those.
    # we have to pay at least that much to cover that requirement, so h never overestimates.
    # (max not sum, since one document can cover more than one requirement)
    if kind == "zero":
        return 0  # h = 0 turns A* into uniform cost search
    h = 0
    for req in problem["goal"] - covered:
        h = max(h, problem["cheapest"][req])
    return h


def make_result(problem, documents, expanded, generated, biggest_frontier, start_time):
    cost = 0
    covered = frozenset()
    for doc_id in documents:
        cost += problem["documents"][doc_id][0]
        covered = covered | problem["documents"][doc_id][1]
    missing = problem["requirements"] - covered
    return {"found": len(missing) == 0, "documents": documents, "cost": cost,
            "covered": covered, "missing": missing, "expanded": expanded, "generated": generated,
            "biggest_frontier": biggest_frontier, "runtime": time.perf_counter() - start_time}


# A* (Hart, Nilsson and Raphael 1968: https://doi.org/10.1109/TSSC.1968.300136)
def astar(problem, kind="max"):
    start_time = time.perf_counter()
    start = frozenset()
    count = 0  # breaks ties in the heap so the order is always the same

    # step 1: the frontier is a heap of (f, g, count, covered)
    frontier = [(heuristic(problem, start, kind), 0, count, start)]
    best_g = {start: 0}
    parent = {start: None}
    done = set()
    expanded = 0
    generated = 0
    biggest_frontier = 1

    while frontier:
        # step 2: take the state with the lowest f = g + h
        f, g, _, covered = heapq.heappop(frontier)
        if covered in done:
            continue  # old copy of a state we already expanded

        # step 3: goal test when popping, so we can't miss a cheaper package
        if covered == problem["goal"]:
            documents = []
            while parent[covered] is not None:
                covered, doc_id = parent[covered]
                documents.append(doc_id)
            documents.reverse()
            return make_result(problem, documents, expanded, generated, biggest_frontier, start_time)

        done.add(covered)
        expanded += 1

        # step 4: try adding each useful document
        for doc_id, new_covered, tokens in get_successors(problem, covered):
            generated += 1
            new_g = g + tokens
            # h is consistent, so a state in done never needs to be opened again
            if new_covered in done:
                continue
            if new_covered in best_g and new_g >= best_g[new_covered]:
                continue
            new_f = new_g + heuristic(problem, new_covered, kind)
            if new_f > problem["budget"]:
                continue  # can't fit the budget (h never overestimates, so this is safe)
            # step 5: found a cheaper way to this state
            best_g[new_covered] = new_g
            parent[new_covered] = (covered, doc_id)
            count += 1
            heapq.heappush(frontier, (new_f, new_g, count, new_covered))
        biggest_frontier = max(biggest_frontier, len(frontier))

    # nothing fits the budget
    return make_result(problem, [], expanded, generated, biggest_frontier, start_time)


# beam search (Lowerre 1976; AIMA ch. 4: https://aima.cs.berkeley.edu/)
# same successors, costs and f = g + h as A*, but each level only keeps the best `width` states
def beam_search(problem, width, kind="max"):
    if width < 1:
        raise ValueError("beam width has to be at least 1")
    start_time = time.perf_counter()
    beam = [(0, frozenset(), [])]  # (g, covered, documents)
    best = None  # cheapest finished package so far, as (g, documents)
    if not problem["goal"]:
        best = (0, [])
    expanded = 0
    generated = 0
    biggest_frontier = 1
    beam_sizes = []

    while beam:
        beam_sizes.append(len(beam))
        next_level = {}  # covered -> (g, documents), keeping the cheaper one for each state
        for g, covered, documents in beam:
            expanded += 1
            for doc_id, new_covered, tokens in get_successors(problem, covered):
                generated += 1
                new_g = g + tokens
                if new_g + heuristic(problem, new_covered, kind) > problem["budget"]:
                    continue
                if new_covered not in next_level or new_g < next_level[new_covered][0]:
                    next_level[new_covered] = (new_g, documents + [doc_id])
        biggest_frontier = max(biggest_frontier, len(next_level))

        # the first finished package isn't always the cheapest, so keep the best one and keep going
        for covered, (g, documents) in next_level.items():
            if covered == problem["goal"] and (best is None or g < best[0]):
                best = (g, documents)

        # rank the rest by f (ties by g, then document names) and keep the best `width`
        ranked = []
        for covered, (g, documents) in next_level.items():
            f = g + heuristic(problem, covered, kind)
            if covered != problem["goal"] and (best is None or f < best[0]):
                ranked.append((f, g, sorted(documents), covered, documents))
        ranked.sort(key=lambda item: item[:3])
        beam = []
        for _, g, _, covered, documents in ranked[:width]:
            beam.append((g, covered, documents))

    documents = []
    if best is not None:
        documents = best[1]
    result = make_result(problem, documents, expanded, generated, biggest_frontier, start_time)
    result["beam_sizes"] = beam_sizes
    return result
