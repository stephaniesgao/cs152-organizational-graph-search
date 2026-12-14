# command line demo: pick your clearance, a task, a starting point and an algorithm,
# and it finds a set of documents covering what the task needs (A* finds the cheapest one).
# run with: python main.py   (or python main.py 100 / 150 / 200 for the bigger companies)

import sys
import textwrap

from access import CLEARANCE_NAMES, can_access
from candidates import MAX_HOPS, discover_documents, task_documents
from graph import load_dataset, load_graph
from search import astar, beam_search, make_problem

DATASETS = ["base", "100", "150", "200"]
# short titles for the benchmark tasks, only for the menu (the tasks themselves are in the data)
TASK_TITLES = {"TASK-1": "Prepare a product launch", "TASK-2": "Investigate a security incident",
               "TASK-3": "Plan an infrastructure migration", "TASK-4": "Investigate customer churn",
               "TASK-5": "Review pricing strategy", "TASK-6": "Investigate a failed project",
               "TASK-7": "Evaluate an architecture change", "TASK-8": "Onboard a platform engineer"}
START_TYPES = ["department", "project", "employee", "decision", "document"]
# how to say each relationship in words: (source ... target, target ... source)
RELATION_WORDS = {"member_of": ("is a member of", "has member"),
                  "contributes_to": ("contributes to", "has contributor"),
                  "owned_by": ("is owned by", "owns"), "depends_on": ("depends on", "is needed by"),
                  "related_to": ("is related to", "is related to"),
                  "produced_by": ("was produced by", "produced"), "authored_by": ("was written by", "wrote"),
                  "supports": ("supports", "is supported by"), "decided_by": ("was decided by", "decided"),
                  "supersedes": ("replaces", "was replaced by"), "references": ("references", "is referenced by"),
                  "collaborates_with": ("works with", "works with")}
LINE = "=" * 70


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


def name_of(graph, node):
    return graph.nodes[node]["label"]


def choose_task(data):
    # returns (title, suggested start or None, requirements)
    tasks = data["tasks"]
    print("\nTasks:")
    for i in range(len(tasks)):
        print("  %d  %s" % (i + 1, TASK_TITLES.get(tasks[i]["id"], tasks[i]["description"])))
    print("  %d  Make my own" % (len(tasks) + 1))
    choice = ask_number("Task: ", 1, len(tasks) + 1)
    if choice <= len(tasks):
        task = tasks[choice - 1]
        print(textwrap.fill(task["description"], 100, initial_indent="  ", subsequent_indent="  "))
        print(textwrap.fill("Needs: " + topic_names(data, task["requirements"]), 100,
                            initial_indent="  ", subsequent_indent="         "))
        return TASK_TITLES.get(task["id"], task["id"]), task["start"], task["requirements"]

    topics = data["topics"]
    for i in range(len(topics)):
        print("  %2d  %s" % (i + 1, topics[i]["name"]))
    requirements = []
    while not requirements:
        for number in input("Topic numbers, separated by spaces: ").split():
            if number.isdigit() and 1 <= int(number) <= len(topics):
                topic = topics[int(number) - 1]["id"]
                if topic not in requirements:
                    requirements.append(topic)
    print("  Needs:", topic_names(data, requirements))
    return "Custom task", None, requirements


def usable_start(graph, node, clearance):
    return node in graph and graph.nodes[node]["type"] != "topic" and can_access(graph, node, clearance)


def choose_start(graph, start, clearance):
    # the suggested start is only shown if the user is allowed to see it
    if start is not None and usable_start(graph, start, clearance):
        prompt = "Start from %s? (Enter = yes, 2 = pick another): " % name_of(graph, start)
        if ask_number(prompt, 1, 2, default=1) == 1:
            return start
    elif start is not None:
        print("The suggested starting point isn't available at your clearance, so pick another.")

    # only list what the user can see, grouped by type
    types = []
    for i in range(len(START_TYPES)):
        types.append("%d %ss" % (i + 1, START_TYPES[i]))
    print("  " + "   ".join(types))
    node_type = START_TYPES[ask_number("Type: ", 1, len(START_TYPES)) - 1]
    options = []
    for node in sorted(graph.nodes):
        if graph.nodes[node]["type"] == node_type and usable_start(graph, node, clearance):
            options.append(node)
    for i in range(len(options)):
        print("  %2d  %s" % (i + 1, name_of(graph, options[i])))
    return options[ask_number("Starting point: ", 1, len(options)) - 1]


def choose_settings():
    # returns (width, budget). width is None for A*
    width = None
    if ask_number("Algorithm (1 = A*, always cheapest; 2 = beam search, faster but may cost more) [1]: ",
                  1, 2, default=1) == 2:
        width = ask_number("Beam width, partial packages kept per step [3]: ", 1, 1000, default=3)
    while True:
        text = input("Token budget (Enter = no limit): ").strip()
        if text == "":
            return width, None
        if text.isdigit():
            return width, int(text)
        print("  The budget has to be a whole number of tokens, like 6000")


def describe_route(graph, route):
    # turns the route discovery took into a sentence, using the real relationship and its direction,
    # e.g. "Dispatch 3.0 Launch has contributor Hannah Schultz, who wrote Pricing Pilot Retrospective."
    if len(route) == 1:
        return "it is the starting point."
    sentence = name_of(graph, route[0])
    for i in range(1, len(route)):
        a = route[i - 1]
        b = route[i]
        if graph.has_edge(a, b):
            words = RELATION_WORDS[graph.edges[a, b]["type"]][0]
        else:
            words = RELATION_WORDS[graph.edges[b, a]["type"]][1]
        if i > 1:
            if graph.nodes[a]["type"] == "employee":
                sentence += ", who"
            else:
                sentence += ", which"
        sentence += " " + words + " " + name_of(graph, b)
    return sentence + "."


def print_result(graph, data, title, settings, problem, result, discovered, start):
    status = result["status"]
    print("\n" + LINE)
    print(title)
    print(settings)
    print(LINE)

    # the summary comes first
    total = len(problem["requirements"])
    if status == "complete":
        print("Task complete: all %d requirements covered." % total)
    elif status == "reachable_part_only":
        print("Task not complete: %d of %d requirements covered." % (len(result["covered"]), total))
    else:
        print("No document package found within the budget.")
    if result["missing"] == result["unreachable"] and result["missing"]:
        print("Missing:", topic_names(data, result["missing"]), "(nothing you can reach covers it)")
    elif result["missing"]:
        print("Missing:", topic_names(data, result["missing"]))
        if result["unreachable"]:
            print("Nothing you can reach covers:", topic_names(data, result["unreachable"]))
    if result["documents"]:
        count = len(result["documents"])
        line = "%d document%s, %d tokens" % (count, "" if count == 1 else "s", result["cost"])
        if problem["budget"] != float("inf"):
            line += " (%d left of the %d-token budget)" % (problem["budget"] - result["cost"], problem["budget"])
        print(line)

    for doc_id in result["documents"]:
        tokens, covers = problem["documents"][doc_id]
        print("\n  " + name_of(graph, doc_id))
        print("    %s, %d tokens, %s" % (doc_id, tokens, CLEARANCE_NAMES[graph.nodes[doc_id]["clearance"]]))
        print("    Covers:", topic_names(data, covers))
        print(textwrap.fill("Found because " + describe_route(graph, discovered[doc_id]), 100,
                            initial_indent="    ", subsequent_indent="      "))

    # the search in plain words
    algorithm = "Beam search"
    if "beam_sizes" not in result:
        algorithm = "A*"
    print("\nHow the search went:")
    text = ("The system discovered %d documents within %d steps of %s, and %d of them were eligible"
            " (not outdated or superseded, and covering something the task needs)."
            % (len(discovered), MAX_HOPS, name_of(graph, start), len(problem["documents"])))
    print(textwrap.fill(text, 100, initial_indent="  ", subsequent_indent="  "))
    sentence = "%s expanded %d states" % (algorithm, result["expanded"])
    if not problem["documents"]:
        sentence = "With no eligible documents there was nothing to search."
    elif status in ["complete", "reachable_part_only"]:
        if algorithm == "A*":
            sentence += " and found the cheapest possible package from the eligible documents."
        else:
            sentence += " and found a valid package, but beam search doesn't guarantee it's the cheapest."
    elif algorithm == "A*":
        sentence += " and ruled out every package: none fits the budget."
    else:
        sentence += ". It throws options away, so a package might still exist: try a wider beam or A*."
    print(textwrap.fill(sentence, 100, initial_indent="  ", subsequent_indent="  "))


def print_details(result):
    print("\nDetails:")
    print("  states expanded       %d" % result["expanded"])
    print("  successors generated  %d" % result["generated"])
    print("  peak frontier size    %d" % result["peak_frontier_size"])
    print("  search time           %.2f ms" % (result["runtime"] * 1000))


def find_documents(graph, data):
    clearance = ask_number("\nYour clearance (1 General, 2 Internal, 3 Confidential, 4 Restricted): ", 1, 4)
    title, start, requirements = choose_task(data)
    start = choose_start(graph, start, clearance)
    discovered = discover_documents(graph, start, clearance)
    while True:
        print()
        width, budget = choose_settings()
        problem = make_problem(task_documents(graph, discovered, requirements), requirements, budget)
        if width is None:
            settings = "A*"
            result = astar(problem)
        else:
            settings = "Beam search (width %d)" % width
            result = beam_search(problem, width)
        settings += ", " + CLEARANCE_NAMES[clearance] + " clearance, "
        if budget is None:
            settings += "no budget"
        else:
            settings += "budget %d tokens" % budget
        print_result(graph, data, title, settings, problem, result, discovered, start)

        choice = 1
        while choice == 1:
            choice = ask_number("\n1 Details  2 Same task, other settings  3 Main menu [3]: ", 1, 3, default=3)
            if choice == 1:
                print_details(result)
        if choice == 3:
            return


def compare_clearances(graph, data):
    # a demonstration for the project, not something a real user could do:
    # it runs the same task as if the user had each clearance level
    title, start, requirements = choose_task(data)
    if start is None:
        start = choose_start(graph, None, 4)
    width = ask_number("Beam width to compare with A* [3]: ", 1, 1000, default=3)

    print("\n" + LINE)
    print(title + ", from " + name_of(graph, start) + ", at every clearance level")
    print(LINE)
    print("%-14s %8s   %-20s %s" % ("Clearance", "Eligible", "A* tokens", "Beam (width %d) tokens" % width))
    any_incomplete = False
    for clearance in [1, 2, 3, 4]:
        label = "%d %s" % (clearance, CLEARANCE_NAMES[clearance])
        if not can_access(graph, start, clearance):
            print("%-14s %8s   starting point not accessible" % (label, "-"))
            continue
        documents = task_documents(graph, discover_documents(graph, start, clearance), requirements)
        problem = make_problem(documents, requirements)
        row = []
        for result in [astar(problem), beam_search(problem, width)]:
            text = str(result["cost"])
            if not result["found"]:
                text += " (incomplete)"
                any_incomplete = True
            row.append(text)
        print("%-14s %8d   %-20s %s" % (label, len(problem["documents"]), row[0], row[1]))
    if any_incomplete:
        print("\n'incomplete' = nothing reachable at that level covers every requirement;")
        print("the cost is for the requirements that can be covered.")


def main():
    name = "base"
    if len(sys.argv) > 1:
        name = sys.argv[1]
    if name not in DATASETS:
        print("Usage: python main.py [base|100|150|200]")
        return
    data = load_dataset("data/company_" + name + ".json")
    graph = load_graph("data/company_" + name + ".json")
    print("Organizational Knowledge Search")
    print("%s (fictional), %d documents" % (data["company"]["name"], len(data["documents"])))
    while True:
        choice = ask_number("\n1 Find documents  2 Compare clearance levels (demo)  3 Quit: ", 1, 3)
        if choice == 1:
            find_documents(graph, data)
        elif choice == 2:
            compare_clearances(graph, data)
        else:
            return


if __name__ == "__main__":
    main()
