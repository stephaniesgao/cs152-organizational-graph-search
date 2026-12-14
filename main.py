# Latent: a small command-line prototype. pick a task, where to start, your clearance and an algorithm,
# and it puts together the cheapest context package it can find from the company's knowledge base.
# run with: python main.py   (add a dataset name for a bigger company, e.g. python main.py 150)

from __future__ import annotations

import sys

from access import CLEARANCE_NAMES, MAX_CLEARANCE, MIN_CLEARANCE, can_access
from candidates import DEFAULT_MAX_HOPS, discover_documents, task_documents
from graph import load_dataset, load_graph, relation_between
from search import astar, beam_search, make_problem

REASONS = {
    "uncoverable": "nothing you can reach covers: {missing}. A higher clearance or another start might help.",
    "over_budget": "every complete package goes over the token budget.",
    "beam_exhausted": "the beam threw away every route that fits the budget. That does NOT mean no "
                      "package exists: try a wider beam or A*.",
}


def ask_number(prompt: str, low: int, high: int, default: int | None = None) -> int:
    while True:
        text = input(prompt).strip()
        if not text and default is not None:
            return default
        if text.isdigit() and low <= int(text) <= high:
            return int(text)
        print("Please enter a number from %d to %d." % (low, high))


def choose_task(data: dict) -> tuple[str, list[str]]:
    print("\nTasks:")
    for i, task in enumerate(data["tasks"], 1):
        print("  %d. %s" % (i, task["description"]))
    print("  %d. Make my own (pick topics)" % (len(data["tasks"]) + 1))
    choice = ask_number("Task: ", 1, len(data["tasks"]) + 1)
    if choice <= len(data["tasks"]):
        task = data["tasks"][choice - 1]
        return task["start"], task["requirements"]
    topics = [t["id"] for t in data["topics"]]
    for i, topic in enumerate(topics, 1):
        print("  %d. %s" % (i, topic))
    picked = input("Topic numbers, separated by spaces: ").split()
    requirements = sorted({topics[int(p) - 1] for p in picked if p.isdigit() and 1 <= int(p) <= len(topics)})
    return "", requirements


def choose_start(graph, suggested: str) -> str:
    if suggested:
        text = input("Start from %s (%s)? Enter to accept, or type another id: " % (suggested, graph.nodes[suggested]["label"]))
    else:
        text = input("Starting entity id (e.g. PRJ-01, EMP-18, DEP-INFRA): ")
    text = text.strip().upper() or suggested
    while text not in graph or graph.nodes[text]["type"] == "topic":
        text = input("That isn't a project, person, team, decision or document id. Try again: ").strip().upper()
    return text


def show_result(graph, result: dict, discovered: dict, problem: dict, label: str):
    print("\n== %s ==" % label)
    if result["found"]:
        print("Complete package: %d documents, %d tokens" % (len(result["documents"]), result["cost"]))
    else:
        print("No complete package: " + REASONS[result["reason"]].format(missing=", ".join(sorted(result["missing"]))))
        if result["documents"]:
            print("Best partial package (%d tokens):" % result["cost"])
    for doc_id in result["documents"]:
        tokens, covers = problem["documents"][doc_id]
        print("  %s %s  [%d tokens, %s]" % (doc_id, graph.nodes[doc_id]["label"], tokens,
                                           CLEARANCE_NAMES[graph.nodes[doc_id]["clearance"]]))
        print("      covers: " + ", ".join(sorted(covers)))
        # how discovery reached it, following real relationships
        route = discovered[doc_id]
        steps = [route[0]]
        for a, b in zip(route, route[1:]):
            steps.append("--%s--> %s" % (relation_between(graph, a, b), b))
        print("      found via: " + " ".join(steps))
    print("Requirements covered: " + (", ".join(sorted(result["covered"])) or "none"))
    if result["missing"]:
        print("Still missing: " + ", ".join(sorted(result["missing"])))
    print("States expanded: %d, generated: %d, largest frontier: %d, runtime: %.2f ms"
          % (result["expanded"], result["generated"], result["peak_frontier"], 1000 * result["runtime"]))


def compare(graph, start, requirements, budget, width):
    # the same task at every clearance level, A* next to beam search
    print("\nclearance | candidates | A* tokens (expanded) | beam k=%d tokens (expanded)" % width)
    for clearance in range(MIN_CLEARANCE, MAX_CLEARANCE + 1):
        if not can_access(graph, start, clearance):
            print("%9d | start not accessible" % clearance)
            continue
        actions = task_documents(graph, discover_documents(graph, start, clearance), requirements)
        problem = make_problem(actions, requirements, budget)
        cells = []
        for result in [astar(problem), beam_search(problem, width)]:
            if result["found"]:
                cells.append("%d (%d)" % (result["cost"], result["expanded"]))
            else:
                cells.append("none: " + result["reason"])
        print("%9d | %10d | %20s | %s" % (clearance, len(actions), cells[0], cells[1]))


def run_once(graph, data):
    start, requirements = choose_task(data)
    if not requirements:
        print("No topics chosen.")
        return
    start = choose_start(graph, start)
    print("Algorithm: 1. A*   2. Beam search   3. Compare both at every clearance")
    algorithm = ask_number("Choice: ", 1, 3)
    clearance = MAX_CLEARANCE
    if algorithm != 3:
        clearance = ask_number("Your clearance (1 General, 2 Internal, 3 Confidential, 4 Restricted): ",
                               MIN_CLEARANCE, MAX_CLEARANCE)
    width = 3
    if algorithm != 1:
        width = ask_number("Beam width k [3]: ", 1, 1000, default=3)
    budget_text = input("Token budget (enter for none): ").strip()
    budget = int(budget_text) if budget_text.isdigit() else None

    if algorithm == 3:
        compare(graph, start, requirements, budget, width)
        return
    if not can_access(graph, start, clearance):
        # not a failed search: the search never starts
        print("\nAccess denied: %s needs %s clearance, so no search was run."
              % (start, CLEARANCE_NAMES[graph.nodes[start]["clearance"]]))
        return
    discovered = discover_documents(graph, start, clearance, DEFAULT_MAX_HOPS)
    actions = task_documents(graph, discovered, requirements)
    print("\nFound %d documents within %d hops of %s; %d of them cover something the task needs."
          % (len(discovered), DEFAULT_MAX_HOPS, start, len(actions)))
    problem = make_problem(actions, requirements, budget)
    if algorithm == 1:
        show_result(graph, astar(problem), discovered, problem, "A*")
    else:
        show_result(graph, beam_search(problem, width), discovered, problem, "Beam search, k=%d" % width)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "base"
    path = "data/company_%s.json" % name
    data = load_dataset(path)
    graph = load_graph(path)
    print("Latent: context packages from the %s knowledge base (%d documents)"
          % (data["company"]["name"], len(data["documents"])))
    while True:
        run_once(graph, data)
        if input("\nRun another search? (y/n): ").strip().lower() != "y":
            print("Goodbye.")
            break


if __name__ == "__main__":
    main()
