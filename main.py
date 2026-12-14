# Organizational knowledge acquisition: command line demo. pick a task, a starting point, your clearance and an algorithm,
# and it finds the cheapest set of documents covering what the task needs.
# run with: python main.py   (or python main.py 150 for the bigger company)

import sys

from access import CLEARANCE_NAMES, can_access
from candidates import MAX_HOPS, discover_documents, task_documents
from graph import load_dataset, load_graph, relation_name
from search import astar, beam_search, make_problem


def ask_number(prompt, low, high, default=None):
    while True:
        text = input(prompt).strip()
        if text == "" and default is not None:
            return default
        if text.isdigit() and low <= int(text) <= high:
            return int(text)
        print("Enter a number from", low, "to", high)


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


def choose_start(graph, start):
    if start is not None:
        text = input("Start from " + start + " (" + graph.nodes[start]["label"] + ")? (y, or type another id): ")
    else:
        text = input("Starting point id (e.g. PRJ-01, EMP-18, DEP-INFRA): ")
    text = text.strip().upper()
    if text in ["", "Y", "YES"] and start is not None:
        return start
    while text not in graph or graph.nodes[text]["type"] == "topic":
        text = input("That id doesn't exist, try again: ").strip().upper()
    return text


def print_result(graph, name, problem, result, discovered):
    print("\n==", name, "==")
    if result["found"]:
        print("Found a package:", len(result["documents"]), "document(s),", result["cost"], "tokens")
    elif problem["impossible"]:
        print("Can't cover everything: nothing you can reach covers", ", ".join(sorted(problem["impossible"])))
        print("(a higher clearance or a different starting point might help)")
    elif name == "A*":
        print("No package fits in the token budget.")
    else:
        # beam search threw away states, so a package might still exist
        print("Beam search didn't find a package in the budget. One might still exist: try a wider beam or A*.")

    for doc_id in result["documents"]:
        tokens, covers = problem["documents"][doc_id]
        print(" ", doc_id, graph.nodes[doc_id]["label"], "-", tokens, "tokens,",
              CLEARANCE_NAMES[graph.nodes[doc_id]["clearance"]])
        print("      covers:", ", ".join(sorted(covers)))
        route = discovered[doc_id]
        path = route[0]
        for i in range(1, len(route)):
            path += " --" + relation_name(graph, route[i - 1], route[i]) + "--> " + route[i]
        print("      found through:", path)

    print("Covered:", ", ".join(sorted(result["covered"])) or "nothing")
    if result["missing"]:
        print("Missing:", ", ".join(sorted(result["missing"])))
    print("States expanded:", result["expanded"], " generated:", result["generated"],
          " biggest frontier:", result["biggest_frontier"], " time: %.2f ms" % (result["runtime"] * 1000))


def compare(graph, start, requirements, budget, width):
    # same task at every clearance level
    print("\nclearance | documents | A* tokens (expanded) | beam k=%d tokens (expanded)" % width)
    for clearance in [1, 2, 3, 4]:
        if not can_access(graph, start, clearance):
            print("%9d | can't see the starting point" % clearance)
            continue
        documents = task_documents(graph, discover_documents(graph, start, clearance), requirements)
        problem = make_problem(documents, requirements, budget)
        row = []
        for result in [astar(problem), beam_search(problem, width)]:
            if result["found"]:
                row.append("%d (%d)" % (result["cost"], result["expanded"]))
            else:
                row.append("none")
        print("%9d | %9d | %20s | %s" % (clearance, len(problem["documents"]), row[0], row[1]))


def run_once(graph, data):
    start, requirements = choose_task(data)
    if not requirements:
        print("No topics picked.")
        return
    start = choose_start(graph, start)
    algorithm = ask_number("1. A*  2. Beam search  3. Compare both at every clearance: ", 1, 3)
    clearance = 4
    if algorithm != 3:
        clearance = ask_number("Your clearance (1 General, 2 Internal, 3 Confidential, 4 Restricted): ", 1, 4)
    width = 3
    if algorithm != 1:
        width = ask_number("Beam width [3]: ", 1, 1000, default=3)
    budget = input("Token budget (enter for no budget): ").strip()
    if budget.isdigit():
        budget = int(budget)
    else:
        budget = None

    if algorithm == 3:
        compare(graph, start, requirements, budget, width)
        return
    if not can_access(graph, start, clearance):
        # this is different from a failed search, the search never starts
        print("\nAccess denied:", start, "needs", CLEARANCE_NAMES[graph.nodes[start]["clearance"]], "clearance.")
        return
    discovered = discover_documents(graph, start, clearance)
    problem = make_problem(task_documents(graph, discovered, requirements), requirements, budget)
    print("\nFound", len(discovered), "documents within", MAX_HOPS, "hops of", start, "-",
          len(problem["documents"]), "of them cover something the task needs")
    if algorithm == 1:
        print_result(graph, "A*", problem, astar(problem), discovered)
    else:
        print_result(graph, "Beam search k=%d" % width, problem, beam_search(problem, width), discovered)


def main():
    name = "base"
    if len(sys.argv) > 1:
        name = sys.argv[1]
    data = load_dataset("data/company_" + name + ".json")
    graph = load_graph("data/company_" + name + ".json")
    print("Finding context in the", data["company"]["name"], "knowledge base")
    while True:
        run_once(graph, data)
        if input("\nAnother search? (y/n): ").strip().lower() != "y":
            break


if __name__ == "__main__":
    main()
