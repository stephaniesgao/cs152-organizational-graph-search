# command line demo: pick your clearance, a task, a starting point and an algorithm,
# and it finds a set of documents covering what the task needs (A* finds the cheapest one).
# run with: python main.py   (or python main.py 100 / 150 / 200 for the bigger companies)

import sys

from access import CLEARANCE_NAMES, can_access
from candidates import MAX_HOPS, discover_documents, task_documents
from graph import link_arrow, load_dataset, load_graph
from search import astar, beam_search, make_problem

DATASETS = ["base", "100", "150", "200"]
# short titles for the benchmark tasks, only for the menu (the tasks themselves are in the data)
TASK_TITLES = {"TASK-1": "Prepare a product launch", "TASK-2": "Investigate a security incident",
               "TASK-3": "Plan an infrastructure migration", "TASK-4": "Investigate customer churn",
               "TASK-5": "Review pricing strategy", "TASK-6": "Investigate a failed project",
               "TASK-7": "Evaluate an architecture change", "TASK-8": "Onboard a platform engineer"}
START_TYPES = ["department", "project", "employee", "decision", "document"]


def heading(text):
    print("\n" + text)
    print("-" * len(text))


def ask_number(prompt, low, high, default=None):
    while True:
        text = input(prompt).strip()
        if text == "" and default is not None:
            return default
        if text.isdigit() and low <= int(text) <= high:
            return int(text)
        print("  Please enter a number from", low, "to", high)


def topic_names(data, topic_ids):
    names = {}
    for topic in data["topics"]:
        names[topic["id"]] = topic["name"]
    return ", ".join(names[t] for t in sorted(topic_ids))


def choose_clearance():
    heading("Your clearance")
    print("You can only see things at or below your clearance level:")
    for level in [1, 2, 3, 4]:
        print("  %d  %s" % (level, CLEARANCE_NAMES[level]))
    return ask_number("Clearance [1-4]: ", 1, 4)


def choose_task(data):
    # returns (suggested start or None, requirements)
    heading("Task")
    tasks = data["tasks"]
    for i in range(len(tasks)):
        print("  %d  %s" % (i + 1, TASK_TITLES.get(tasks[i]["id"], tasks[i]["description"])))
    print("  %d  Make my own (pick topics)" % (len(tasks) + 1))
    choice = ask_number("Task: ", 1, len(tasks) + 1)
    if choice <= len(tasks):
        task = tasks[choice - 1]
        print("\n" + task["description"])
        print("Needs:", topic_names(data, task["requirements"]))
        return task["start"], task["requirements"]

    topics = data["topics"]
    for i in range(len(topics)):
        print("  %2d  %s" % (i + 1, topics[i]["name"]))
    requirements = []
    while not requirements:
        for number in input("Topic numbers, separated by spaces (e.g. 1 7 11): ").split():
            if number.isdigit() and 1 <= int(number) <= len(topics):
                topic = topics[int(number) - 1]["id"]
                if topic not in requirements:
                    requirements.append(topic)
    print("Needs:", topic_names(data, requirements))
    return None, requirements


def usable_start(graph, node, clearance):
    return node in graph and graph.nodes[node]["type"] != "topic" and can_access(graph, node, clearance)


def choose_start(graph, start, clearance):
    heading("Starting point")
    print("Discovery follows relationships out from here, up to", MAX_HOPS, "steps.")
    # the suggested start is only shown if the user is allowed to see it
    if start is not None and usable_start(graph, start, clearance):
        print("Suggested:", graph.nodes[start]["label"], "(" + start + ")")
        if ask_number("  1  Use it\n  2  Pick another\nChoice [1]: ", 1, 2, default=1) == 1:
            return start
    elif start is not None:
        print("The suggested starting point isn't available at your clearance, so pick another.")

    # only list what the user can see, grouped by type
    for i in range(len(START_TYPES)):
        print("  %d  %ss" % (i + 1, START_TYPES[i].capitalize()))
    node_type = START_TYPES[ask_number("Type: ", 1, len(START_TYPES)) - 1]
    options = []
    for node in sorted(graph.nodes):
        if graph.nodes[node]["type"] == node_type and usable_start(graph, node, clearance):
            options.append(node)
    for i in range(len(options)):
        print("  %2d  %-10s %s" % (i + 1, options[i], graph.nodes[options[i]]["label"]))
    return options[ask_number("Starting point: ", 1, len(options)) - 1]


def choose_settings():
    # returns (width, budget). width is None for A*
    heading("Search settings")
    print("  1  A*           always finds the cheapest package")
    print("  2  Beam search  keeps only the best few partial packages at each step: faster, maybe not cheapest")
    width = None
    if ask_number("Algorithm [1]: ", 1, 2, default=1) == 2:
        print("Beam width = how many partial packages to keep at each step (bigger is slower but usually cheaper).")
        width = ask_number("Beam width [3]: ", 1, 1000, default=3)
    print("Token budget = the most tokens the package may use in total. Press Enter for no limit.")
    while True:
        text = input("Token budget: ").strip()
        if text == "":
            return width, None
        if text.isdigit():
            return width, int(text)
        print("  The budget has to be a whole number of tokens, like 6000")


def print_route(graph, route):
    # e.g. Dispatch 3.0 Launch <--[produced_by]-- Launch Readiness Checklist, one step per line
    print("        found through:", graph.nodes[route[0]]["label"])
    for i in range(1, len(route)):
        print("          " + link_arrow(graph, route[i - 1], route[i]), graph.nodes[route[i]]["label"])


def print_result(graph, data, name, problem, result, discovered):
    heading("Result: " + name)
    status = result["status"]
    if status == "complete":
        print("Task complete.")
    elif status == "reachable_part_only":
        print("Task NOT complete: nothing you can reach covers", topic_names(data, result["unreachable"]) + ".")
        print("Below is a package for the rest.")
    elif status == "nothing_fits_budget":
        print("No package covering the reachable requirements fits the token budget",
              "(A* only cuts states that can't fit, so none exists).")
    else:
        print("Beam search found no package within the budget. That doesn't mean none exists:",
              "it may have thrown it away. Try a wider beam or A*.")
    if status in ["nothing_fits_budget", "beam_found_nothing"] and result["unreachable"]:
        print("Also, nothing you can reach covers", topic_names(data, result["unreachable"]) + ".")

    print("\nSelected documents (%d):" % len(result["documents"]))
    if not result["documents"]:
        print("  none")
    for doc_id in result["documents"]:
        tokens, covers = problem["documents"][doc_id]
        print("  %-8s %s" % (doc_id, graph.nodes[doc_id]["label"]))
        print("        %d tokens, %s" % (tokens, CLEARANCE_NAMES[graph.nodes[doc_id]["clearance"]]))
        print("        covers:", topic_names(data, covers))
        print_route(graph, discovered[doc_id])

    print("\nRequirements")
    print("  Covered:", topic_names(data, result["covered"]) or "nothing")
    print("  Missing:", topic_names(data, result["missing"]) or "nothing")
    if result["documents"] or result["found"]:
        print("\nTotal cost: %d tokens" % result["cost"])
    else:
        print("\nTotal cost: no package")
    print("\nSearch statistics")
    print("  states expanded %d, generated %d, peak frontier size %d, search time %.2f ms"
          % (result["expanded"], result["generated"], result["peak_frontier_size"], result["runtime"] * 1000))


def find_documents(graph, data):
    clearance = choose_clearance()
    start, requirements = choose_task(data)
    start = choose_start(graph, start, clearance)
    discovered = discover_documents(graph, start, clearance)
    while True:
        width, budget = choose_settings()
        problem = make_problem(task_documents(graph, discovered, requirements), requirements, budget)
        print("\nDiscovery found %d documents within %d steps of %s."
              % (len(discovered), MAX_HOPS, graph.nodes[start]["label"]))
        print("%d of them are eligible (not outdated or superseded, and cover something the task needs)."
              % len(problem["documents"]))
        if width is None:
            print_result(graph, data, "A*", problem, astar(problem), discovered)
        else:
            print_result(graph, data, "beam search, width %d" % width, problem, beam_search(problem, width),
                         discovered)
        heading("Next")
        if ask_number("  1  Same task, different search settings\n  2  Back to the main menu\nChoice [2]: ",
                      1, 2, default=2) == 2:
            return


def compare_clearances(graph, data):
    # a demonstration for the project, not something a real user could do:
    # it runs the same task as if the user had each clearance level
    start, requirements = choose_task(data)
    if start is None:
        start = choose_start(graph, None, 4)
    print("Starting point:", graph.nodes[start]["label"])
    width = ask_number("Beam width to compare with A* [3]: ", 1, 1000, default=3)

    heading("Same task at every clearance level (tokens, states expanded)")
    print("%-14s %9s   %-28s %s" % ("Clearance", "Eligible", "A*", "Beam search, width %d" % width))
    for clearance in [1, 2, 3, 4]:
        label = "%d %s" % (clearance, CLEARANCE_NAMES[clearance])
        if not can_access(graph, start, clearance):
            print("%-14s %9s   starting point not accessible" % (label, "-"))
            continue
        documents = task_documents(graph, discover_documents(graph, start, clearance), requirements)
        problem = make_problem(documents, requirements)
        row = []
        for result in [astar(problem), beam_search(problem, width)]:
            text = "%d tokens (%d)" % (result["cost"], result["expanded"])
            if not result["found"]:
                text = "incomplete, " + text
            row.append(text)
        print("%-14s %9d   %-28s %s" % (label, len(problem["documents"]), row[0], row[1]))
    print("\n'incomplete' = nothing reachable at that level covers every requirement;",
          "the cost is for the part that can be covered.")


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
        heading("Main menu")
        print("  1  Find documents for a task")
        print("  2  Compare clearance levels (demonstration)")
        print("  3  Quit")
        choice = ask_number("Choice: ", 1, 3)
        if choice == 1:
            find_documents(graph, data)
        elif choice == 2:
            compare_clearances(graph, data)
        else:
            return


if __name__ == "__main__":
    main()
