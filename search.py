# A* and beam search for picking the cheapest set of documents that covers what a task needs.
#
# state = the set of requirements covered so far (a frozenset), starting from the empty set
# action = add a document that covers at least one requirement not covered yet
# cost = the document's token count, so path cost = total tokens of the package
#
# two packages that cover the same requirements have exactly the same documents left to add and
# the same costs from there on (costs and coverage are fixed and don't depend on which documents
# came before), so we only need to keep the cheaper of the two. that's why the state is the covered
# set and not the list of documents. with R requirements there are at most 2^R states.

import heapq  # https://docs.python.org/3/library/heapq.html
import math
import time


def make_problem(documents, requirements, budget=None):
    # documents is {doc_id: (tokens, topics)} with only the eligible documents the user can access
    requirements = frozenset(requirements)
    if budget is not None and (not isinstance(budget, int) or budget < 0):
        raise ValueError("budget has to be a whole number of tokens >= 0, or None for no budget")
    usable = {}
    for doc_id in sorted(documents):
        tokens, topics = documents[doc_id]
        if not isinstance(tokens, int) or tokens <= 0:
            raise ValueError("token cost has to be a positive whole number: " + doc_id)
        covers = frozenset(topics) & requirements  # only the topics this task asks for count
        if covers:  # skip documents that don't help at all
            usable[doc_id] = (tokens, covers)

    # cheapest document for each requirement (for the heuristic)
    cheapest = {}
    for tokens, covers in usable.values():
        for requirement in covers:
            if requirement not in cheapest or tokens < cheapest[requirement]:
                cheapest[requirement] = tokens

    if budget is None:
        budget = math.inf
    # requirements no document covers can never be covered. the search goal is the rest
    # (reachable_goal), and the result reports the original task as not complete
    reachable_goal = frozenset(cheapest)
    return {"requirements": requirements, "documents": usable, "budget": budget, "cheapest": cheapest,
            "reachable_goal": reachable_goal, "unreachable": requirements - reachable_goal}


def get_successors(problem, covered):
    # only documents that add something new are actions. a document we already have adds nothing,
    # so it can't be picked twice. skipping documents that add nothing never loses the cheapest
    # package: they don't change the state and costs are positive, so they'd only add tokens
    result = []
    for doc_id, (tokens, covers) in problem["documents"].items():  # sorted order, so always the same
        new_requirements = covers - covered
        if new_requirements:
            new_covered = covered | covers
            result.append((doc_id, new_covered, tokens))
    return result


def heuristic(problem, covered, heuristic_kind="max"):
    # "max": for each requirement still missing from the reachable goal, take its cheapest document,
    # then take the biggest of those. any way to finish has to include some document covering that
    # requirement, which costs at least that much, so h never overestimates (admissible).
    # max not sum, since one document can cover more than one requirement.
    # consistent: adding document d either covers the requirement r that set h (so cost(d) >= h),
    # or r is still missing afterwards (so h(next) >= h). either way h <= cost(d) + h(next)
    if heuristic_kind == "zero":
        return 0  # h = 0 turns A* into uniform cost search
    if heuristic_kind != "max":
        raise ValueError("heuristic_kind has to be 'max' or 'zero'")
    h = 0
    for requirement in problem["reachable_goal"] - covered:
        h = max(h, problem["cheapest"][requirement])
    return h


def make_result(problem, algorithm, documents, expanded, generated, peak_frontier_size, start_time):
    cost = 0
    covered = frozenset()
    for doc_id in documents:
        cost += problem["documents"][doc_id][0]
        covered = covered | problem["documents"][doc_id][1]
    reached_goal = covered == problem["reachable_goal"]
    # status says what happened. "unreachable" is separate because both can be true at once
    if reached_goal and not problem["unreachable"]:
        status = "complete"
    elif reached_goal:
        status = "reachable_part_only"  # covered everything that can be covered, task still incomplete
    elif algorithm == "astar":
        status = "nothing_fits_budget"  # A* checked every option, so no package fits
    else:
        status = "beam_found_nothing"  # beam search threw states away, so a package might still exist
    return {"found": status == "complete", "status": status, "documents": documents, "cost": cost,
            "covered": covered, "missing": problem["requirements"] - covered,
            "unreachable": problem["unreachable"], "expanded": expanded, "generated": generated,
            "peak_frontier_size": peak_frontier_size, "runtime": time.perf_counter() - start_time}


# stats, the same for both algorithms:
#   generated = successors returned by get_successors (including ones then skipped)
#   expanded = states whose successors were generated (goal states are never expanded)
#   peak_frontier_size = for A*, the most entries in the heap (including old copies);
#   for beam search, the most states in one level before cutting it down to the beam width.
#   neither one is the program's total memory


# A* (Hart, Nilsson and Raphael 1968: https://doi.org/10.1109/TSSC.1968.300136)
def astar(problem, heuristic_kind="max"):
    start_time = time.perf_counter()
    start = frozenset()
    tie_breaker = 0  # if f and g are equal, the heap compares this instead of the sets

    # step 1: the frontier is a heap of (f, g, tie_breaker, covered)
    frontier = [(heuristic(problem, start, heuristic_kind), 0, tie_breaker, start)]
    best_g = {start: 0}
    parent = {start: None}
    closed = set()
    expanded = 0
    generated = 0
    peak_frontier_size = 1

    while frontier:
        # step 2: take the state with the lowest f = g + h
        f, g, _, covered = heapq.heappop(frontier)
        if covered in closed:
            continue  # old copy of a state we already expanded

        # step 3: goal test when popping, so we can't miss a cheaper package
        if covered == problem["reachable_goal"]:
            documents = []
            while parent[covered] is not None:
                covered, doc_id = parent[covered]
                documents.append(doc_id)
            documents.reverse()
            return make_result(problem, "astar", documents, expanded, generated, peak_frontier_size, start_time)

        closed.add(covered)
        expanded += 1

        # step 4: try adding each useful document
        for doc_id, new_covered, tokens in get_successors(problem, covered):
            generated += 1
            new_g = g + tokens
            # h is consistent, so the first time a state is popped it already has its cheapest g,
            # and a closed state never needs to be opened again
            if new_covered in closed:
                continue
            if new_covered in best_g and new_g >= best_g[new_covered]:
                continue
            new_f = new_g + heuristic(problem, new_covered, heuristic_kind)
            if new_f > problem["budget"]:
                continue  # can't fit the budget (h never overestimates, so this is safe)
            # step 5: found a cheaper way to this state
            best_g[new_covered] = new_g
            parent[new_covered] = (covered, doc_id)
            tie_breaker += 1
            heapq.heappush(frontier, (new_f, new_g, tie_breaker, new_covered))
        peak_frontier_size = max(peak_frontier_size, len(frontier))

    # frontier ran out: no package covering the reachable goal fits the budget
    return make_result(problem, "astar", [], expanded, generated, peak_frontier_size, start_time)


# beam search (Lowerre 1976; AIMA ch. 4: https://aima.cs.berkeley.edu/)
# same successors, costs and f = g + h as A*, but each level only keeps the best `width` states
def beam_search(problem, width, heuristic_kind="max"):
    if not isinstance(width, int) or width < 1:
        raise ValueError("beam width has to be a whole number >= 1")
    heuristic(problem, frozenset(), heuristic_kind)  # rejects an unknown heuristic_kind straight away, like A* does
    start_time = time.perf_counter()
    # nothing to cover: the start state is already the goal, so return without expanding it (like A*)
    if not problem["reachable_goal"]:
        result = make_result(problem, "beam", [], 0, 0, 1, start_time)
        result["beam_sizes"] = []
        return result
    beam = [(0, frozenset(), [])]  # (g, covered, documents)
    best_solution = None  # cheapest complete package so far, as (g, documents)
    expanded = 0
    generated = 0
    peak_frontier_size = 1
    beam_sizes = []

    while beam:
        beam_sizes.append(len(beam))
        next_level = {}  # covered -> (g, documents), keeping the cheaper one for each state
        for g, covered, documents in beam:
            expanded += 1
            for doc_id, new_covered, tokens in get_successors(problem, covered):
                generated += 1
                new_g = g + tokens
                if new_g + heuristic(problem, new_covered, heuristic_kind) > problem["budget"]:
                    continue
                if new_covered not in next_level or new_g < next_level[new_covered][0]:
                    next_level[new_covered] = (new_g, documents + [doc_id])
        peak_frontier_size = max(peak_frontier_size, len(next_level))

        # the first complete package isn't always the cheapest, so keep the best one and keep going
        for covered, (g, documents) in next_level.items():
            if covered == problem["reachable_goal"] and (best_solution is None or g < best_solution[0]):
                best_solution = (g, documents)

        # rank the rest by f and keep the best `width`. ties go to lower g, then to the document
        # names, so the result doesn't depend on the order states were generated in.
        # states with f >= the best complete package are dropped: h never overestimates,
        # so nothing below them can be cheaper
        ranked = []
        for covered, (g, documents) in next_level.items():
            f = g + heuristic(problem, covered, heuristic_kind)
            if covered != problem["reachable_goal"] and (best_solution is None or f < best_solution[0]):
                ranked.append((f, g, sorted(documents), covered, documents))
        ranked.sort(key=lambda item: item[:3])
        beam = []
        for _, g, _, covered, documents in ranked[:width]:
            beam.append((g, covered, documents))

    documents = []
    if best_solution is not None:
        documents = best_solution[1]
    result = make_result(problem, "beam", documents, expanded, generated, peak_frontier_size, start_time)
    result["beam_sizes"] = beam_sizes
    return result
