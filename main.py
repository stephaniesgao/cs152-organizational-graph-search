# command line demo: pick your clearance, a task, a starting point and an algorithm,
# and it finds a set of documents covering what the task needs (A* finds the cheapest one).
# run with: python main.py   (or python main.py 100 / 150 / 200 for the bigger companies)

import sys

from access import CLEARANCE_NAMES, can_access
from candidates import MAX_HOPS, discover_documents, task_documents
from graph import link_arrow, load_dataset, load_graph
from search import astar, beam_search, make_problem

DATASETS = ["base", "100", "150", "200"]


def ask_number(prompt, low, high, default=None):
    while True:
        text = input(prompt).strip()
        if text == "" and default is not None:
            return default
        if text.isdigit() and low <= int(text) <= high:
            return int(text)
        print("Enter a number from", low, "to", high)


def ask_budget():
    while True:
        text = input("Token budget (enter for no budget): ").strip()
        if text == "":
            return None
        if text.isdigit():
            return int(text)
        print("The budget has to be a whole number of tokens, like 6000")


def choose_task(data):
    print("\nTasks:")
    tasks = data["tasks"]
    for i in range(len(tasks)):
        print(" ", i + 1, tasks[i]["description"])
    print(" ", len(tasks) + 1, "Make my own (pick topics)")
    choice = ask_number("Task: ", 1, len(tasks) + 1)
    if choice <= len(tasks):
        return tasks[choice - 1]["start"], tasks[choice - 1]["requirements"]

    topics = [topic["id"] for topic in data["topics"]]
    for i in range(len(topics)):
        print(" ", i + 1, topics[i])
    requirements = []
    for number in input("Topic numbers, separated by spaces: ").split():
        if number.isdigit() and 1 <= int(number) <= len(topics) and topics[int(number) - 1] not in requirements:
            requirements.append(topics[int(number) - 1])
    return None, requirements


def usable_start(graph, node, clearance):
    return node in graph and graph.nodes[node]["type"] != "topic" and can_access(graph, node, clearance)


def choose_start(graph, start, clearance):
    # only show the suggested start if the user is allowed to see it
    if start is not None and usable_start(graph, start, clearance):
        text = input("Start from " + start + " (" + graph.nodes[start]["label"] + ")? (y, or type another id): ")
        text = text.strip().upper()
        if text in ["", "Y", "YES"]:
            return start
    else:
        if start is not None:
            print("The suggested starting point isn't available at your clearance.")
        text = input("Starting point id (e.g. PRJ-01, EMP-18, DEP-INFRA): ").strip().upper()
    # same message whether the id doesn't exist or is restricted, so nothing about it leaks
    while not usable_start(graph, text, clearance):
        text = input("No entity with that id is available to you. Try another: ").strip().upper()
    return text


def print_result(graph, name, problem, result, discovered):
    print("\n==", name, "==")
    status = result["status"]
    if status == "complete":
        print("Task complete:", len(result["documents"]), "document(s),", result["cost"], "tokens")
    elif status == "reachable_part_only":
        print("Task NOT complete: no eligible document you can reach covers", ", ".join(sorted(result["unreachable"])))
        print("Package covering the reachable requirements:", len(result["documents"]), "document(s),",
              result["cost"], "tokens")
    elif status == "nothing_fits_budget":
        print("No package covering the reachable requirements fits the token budget",
              "(A* only cuts states that can't fit, so none exists).")
    else:
        print("Beam search found no package within the budget. That doesn't mean none exists:",
              "it may have thrown it away. Try a wider beam or A*.")
    if status in ["nothing_fits_budget", "beam_found_nothing"] and result["unreachable"]:
        print("Also, nothing you can reach covers", ", ".join(sorted(result["unreachable"])))

    for doc_id in result["documents"]:
        tokens, covers = problem["documents"][doc_id]
        print(" ", doc_id, graph.nodes[doc_id]["label"], "-", tokens, "tokens,",
              CLEARANCE_NAMES[graph.nodes[doc_id]["clearance"]])
        print("      covers:", ", ".join(sorted(covers)))
        route = discovered[doc_id]
        path = route[0]
        for i in range(1, len(route)):
            path += " " + link_arrow(graph, route[i - 1], route[i]) + " " + route[i]
        print("      found through:", path)

    print("Covered:", ", ".join(sorted(result["covered"])) or "nothing")
    if result["missing"]:
        print("Missing:", ", ".join(sorted(result["missing"])))
    print("States expanded:", result["expanded"], " generated:", result["generated"],
          " peak frontier size:", result["peak_frontier_size"], " search time: %.2f ms" % (result["runtime"] * 1000))


def search_once(graph, data):
    clearance = ask_number("Your clearance (1 General, 2 Internal, 3 Confidential, 4 Restricted): ", 1, 4)
    start, requirements = choose_task(data)
    if not requirements:
        print("No topics picked.")
        return
    start = choose_start(graph, start, clearance)
    algorithm = ask_number("1. A*  2. Beam search: ", 1, 2)
    width = None
    if algorithm == 2:
        width = ask_number("Beam width [3]: ", 1, 1000, default=3)
    budget = ask_budget()

    discovered = discover_documents(graph, start, clearance)
    problem = make_problem(task_documents(graph, discovered, requirements), requirements, budget)
    print("\nFound", len(discovered), "documents within", MAX_HOPS, "hops of", start, "-",
          len(problem["documents"]), "of them aren't outdated or superseded and cover something the task needs")
    if algorithm == 1:
        print_result(graph, "A*", problem, astar(problem), discovered)
    else:
        print_result(graph, "Beam search k=" + str(width), problem, beam_search(problem, width), discovered)


def compare_clearances(graph, data):
    # a demonstration for the project, not something a real user could do:
    # it runs the same task as if the user had each clearance level
    start, requirements = choose_task(data)
    if start is None:
        start = input("Starting point id: ").strip().upper()
        if start not in graph:
            print("No entity with that id.")
            return
    width = ask_number("Beam width [3]: ", 1, 1000, default=3)
    budget = ask_budget()
    print("\nclearance | eligible docs | A* tokens (expanded) | beam k=%d tokens (expanded)" % width)
    for clearance in [1, 2, 3, 4]:
        if not can_access(graph, start, clearance):
            print("%9d | starting point not accessible" % clearance)
            continue
        documents = task_documents(graph, discover_documents(graph, start, clearance), requirements)
        problem = make_problem(documents, requirements, budget)
        row = []
        for result in [astar(problem), beam_search(problem, width)]:
            if result["found"]:
                row.append("%d (%d)" % (result["cost"], result["expanded"]))
            else:
                row.append(result["status"])
        print("%9d | %13d | %20s | %s" % (clearance, len(problem["documents"]), row[0], row[1]))


def main():
    name = "base"
    if len(sys.argv) > 1:
        name = sys.argv[1]
    if name not in DATASETS:
        print("Usage: python main.py [base|100|150|200]")
        return
    data = load_dataset("data/company_" + name + ".json")
    graph = load_graph("data/company_" + name + ".json")
    print("A* vs. Beam Search for Cost-Constrained Organizational Knowledge Acquisition")
    print("Knowledge base:", data["company"]["name"], "(fictional),", len(data["documents"]), "documents")
    while True:
        mode = ask_number("\n1. Search  2. Compare every clearance level (demonstration): ", 1, 2)
        if mode == 1:
            search_once(graph, data)
        else:
            compare_clearances(graph, data)
        if input("\nAnother search? (y/n): ").strip().lower() not in ["y", "yes"]:
            break


if __name__ == "__main__":
    main()
