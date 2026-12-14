# command line demo: pick your clearance, a task, a starting point and an algorithm,
# and it finds a set of documents covering what the task needs (A* finds the cheapest one).
# run from the project folder with: python -m practical_extension.main
# (or add 100 / 150 / 200 at the end for the bigger companies)

import sys
import textwrap

from core.access import CLEARANCE_NAMES, can_access
from core.candidates import MAX_HOPS, discover_documents, task_documents
from core.graph import load_dataset, load_graph
from core.search import astar, beam_search, make_problem

DATASETS = ["base", "100", "150", "200"]
# short titles for the benchmark tasks, only for the menu (the tasks themselves are in the data)
TASK_TITLES = {"TASK-1": "Prepare a product launch", "TASK-2": "Investigate a security incident",
               "TASK-3": "Plan an infrastructure migration", "TASK-4": "Investigate customer churn",
               "TASK-5": "Review pricing strategy", "TASK-6": "Investigate a failed project",
               "TASK-7": "Evaluate an architecture change", "TASK-8": "Onboard a platform engineer"}
START_TYPES = ["department", "project", "employee", "decision", "document"]
# label for the next entity on a discovery path: (if we follow the stored edge, if we walk it backwards)
# e.g. a document "authored_by" an employee: walking employee -> document gives "Document authored"
RELATION_LABELS = {"member_of": ("Member of", "Member"), "contributes_to": ("Contributes to", "Contributor"),
                   "owned_by": ("Owned by", "Owns"), "depends_on": ("Depends on", "Needed by"),
                   "related_to": ("Related to", "Related to"),
                   "produced_by": ("Produced by", "Document produced"),
                   "authored_by": ("Author", "Document authored"),
                   "supports": ("Supports", "Supporting document"),
                   "decided_by": ("Decided by", "Decision made"),
                   "supersedes": ("Replaces", "Replaced by"), "references": ("References", "Referenced by"),
                   "collaborates_with": ("Works with", "Works with")}
WIDE = "=" * 60
THIN = "-" * 60


def ask_number(prompt, low, high, default=None):
    # 0 is always allowed and means "back to the main menu"
    while True:
        text = input(prompt).strip()
        if text == "" and default is not None:
            return default
        if text.isdigit() and (int(text) == 0 or low <= int(text) <= high):
            return int(text)
        print("  Please enter one of the numbers shown.")


def say(text, indent="  "):
    print(textwrap.fill(text, 60, initial_indent=indent, subsequent_indent=indent))


def topic_names(data, topic_ids):
    names = {}
    for topic in data["topics"]:
        names[topic["id"]] = topic["name"]
    return sorted(names[t] for t in topic_ids)


def name_of(graph, node):
    return graph.nodes[node]["label"]


def plural(count, word):
    if count == 1:
        return "%d %s" % (count, word)
    return "%d %ss" % (count, word)


def step(number, title):
    print("\nStep %d: %s" % (number, title))
    print(THIN)


def choose_clearance():
    step(1, "Select your clearance")
    say("You can only see people, projects and documents at or below your level.")
    print()
    for level in [1, 2, 3, 4]:
        print("  %d  %s" % (level, CLEARANCE_NAMES[level]))
    print("  0  Back to main menu")
    return ask_number("Choice: ", 1, 4)


def choose_task(data):
    # returns (title, suggested start or None, requirements), or None to go back
    step(2, "Choose your task")
    tasks = data["tasks"]
    for i in range(len(tasks)):
        print("  %d  %s" % (i + 1, TASK_TITLES.get(tasks[i]["id"], tasks[i]["id"])))
    print("  %d  Custom task (pick the topics yourself)" % (len(tasks) + 1))
    print("  0  Back to main menu")
    choice = ask_number("Choice: ", 1, len(tasks) + 1)
    if choice == 0:
        return None
    if choice <= len(tasks):
        task = tasks[choice - 1]
        print()
        say(task["description"])
        print("\n  Information needed:")
        for name in topic_names(data, task["requirements"]):
            print("    - " + name)
        return TASK_TITLES.get(task["id"], task["id"]), task["start"], task["requirements"]

    topics = data["topics"]
    print()
    for i in range(len(topics)):
        print("  %2d  %s" % (i + 1, topics[i]["name"]))
    requirements = []
    while not requirements:
        ignored = []
        for number in input("Topic numbers, separated by spaces: ").replace(",", " ").split():
            if number.isdigit() and 1 <= int(number) <= len(topics):
                topic = topics[int(number) - 1]["id"]
                if topic not in requirements:
                    requirements.append(topic)
            else:
                ignored.append(number)
        if ignored:
            print("  Ignored %s: not a topic number from 1 to %d." % (", ".join(ignored), len(topics)))
        if not requirements:
            print("  Pick at least one topic.")
    print("\n  Information needed:")
    for name in topic_names(data, requirements):
        print("    - " + name)
    return "Custom task", None, requirements


def usable_start(graph, node, clearance):
    return node in graph and graph.nodes[node]["type"] != "topic" and can_access(graph, node, clearance)


def choose_start(graph, start, clearance):
    # returns the starting entity, or None to go back. only shows what the user is allowed to see
    step(3, "Select a starting point")
    say("Documents are discovered by following relationships out from here, up to %d steps." % MAX_HOPS)
    print()
    if start is not None and usable_start(graph, start, clearance):
        print("  1  %s (suggested)" % name_of(graph, start))
        print("  2  Choose another starting point")
        print("  0  Back to main menu")
        choice = ask_number("Choice [1]: ", 1, 2, default=1)
        if choice != 2:
            return start if choice == 1 else None
        print()
    elif start is not None:
        say("The suggested starting point isn't available at your clearance, so choose another.")
        print()

    by_type = {}
    for node_type in START_TYPES:
        by_type[node_type] = []
    for node in sorted(graph.nodes):
        node_type = graph.nodes[node]["type"]
        if node_type in by_type and usable_start(graph, node, clearance):
            by_type[node_type].append(node)
    for i in range(len(START_TYPES)):
        print("  %d  %-12s (%d available)" % (i + 1, START_TYPES[i].capitalize() + "s",
                                             len(by_type[START_TYPES[i]])))
    print("  0  Back to main menu")
    while True:
        choice = ask_number("Choice: ", 1, len(START_TYPES))
        if choice == 0:
            return None
        options = by_type[START_TYPES[choice - 1]]
        if options:
            break
        print("  None of these are available at your clearance. Pick another type.")
    print()
    for i in range(len(options)):
        print("  %2d  %s" % (i + 1, name_of(graph, options[i])))
    print("   0  Back to main menu")
    choice = ask_number("Choice: ", 1, len(options))
    if choice == 0:
        return None
    return options[choice - 1]


def choose_settings():
    # returns (width, budget) with width None for A*, or None to go back
    step(4, "Configure the search")
    print("  1  A*           lowest-cost package among eligible documents")
    print("  2  Beam search  keeps the best few partial packages per step;")
    print("                  may return a more expensive package")
    print("  0  Back to main menu")
    choice = ask_number("Choice [1]: ", 1, 2, default=1)
    if choice == 0:
        return None
    width = None
    if choice == 2:
        say("Beam width: how many partial packages to keep at each step.")
        width = ask_number("Beam width [3]: ", 1, 1000, default=3)
        if width == 0:
            return None
    say("Token budget: the most tokens the package may use. Leave empty for no limit.")
    while True:
        text = input("Token budget [none]: ").strip().replace(",", "")
        if text == "":
            return width, None
        if text.isdigit():
            return width, int(text)
        print("  Please enter a whole number of tokens, like 6000.")


def path_lines(graph, route):
    # one line per relationship on the path discovery took, using the stored relationship and its direction
    lines = ["   " + name_of(graph, route[0])]
    if len(route) == 1:
        lines[0] += " (the starting point)"
    for i in range(1, len(route)):
        a = route[i - 1]
        b = route[i]
        if graph.has_edge(a, b):
            label = RELATION_LABELS[graph.edges[a, b]["type"]][0]
        else:
            label = RELATION_LABELS[graph.edges[b, a]["type"]][1]
        lines.append("       -> %s: %s" % (label, name_of(graph, b)))
    return lines


def print_result(graph, data, settings, problem, result, discovered):
    title, algorithm, clearance, budget = settings
    status = result["status"]
    total = len(problem["requirements"])
    covered = len(result["covered"])

    print("\n" + WIDE)
    print("SEARCH RESULTS".center(60).rstrip())
    print(WIDE + "\n")
    print("Task:       " + title)
    print("Algorithm:  " + algorithm)
    print("Clearance:  " + CLEARANCE_NAMES[clearance])
    if budget is not None:
        print("Budget:     {:,} tokens".format(budget))

    print()
    if status == "complete":
        print("TASK COMPLETE")
        print("All %s satisfied." % plural(total, "information requirement"))
    elif status == "reachable_part_only":
        print("TASK INCOMPLETE")
        print("%d of %s satisfied." % (covered, plural(total, "information requirement")))
    else:
        print("NO PACKAGE FOUND")
        if status == "nothing_fits_budget":
            say("No combination of eligible documents fits the budget.", "")
        else:
            say("Beam search found no package within the budget. Its pruning may have discarded one that "
                "fits, so this does not show that none exists. Try a wider beam or A*.", "")
    if result["unreachable"]:
        print("\nNot available to you:")
        for name in topic_names(data, result["unreachable"]):
            print("  [ ] " + name)
        say("No eligible document covers this: it may be above your clearance, outdated, or more than "
            "%d steps from the starting point." % MAX_HOPS, "")
    if status in ["nothing_fits_budget", "beam_found_nothing"]:
        print("\nNot satisfied within the budget:")
        for name in topic_names(data, set(result["missing"]) - set(result["unreachable"])):
            print("  [ ] " + name)

    if result["documents"]:
        print()
        print("Documents selected  %8d" % len(result["documents"]))
        if budget is None:
            print("Tokens used         %8s" % "{:,}".format(result["cost"]))
        else:
            print("Tokens used         %8s / {:,}".format(budget) % "{:,}".format(result["cost"]))
            print("Remaining budget    %8s" % "{:,}".format(budget - result["cost"]))

        print("\n" + THIN)
        print("RECOMMENDED DOCUMENTS")
        print(THIN)
        for i in range(len(result["documents"])):
            doc_id = result["documents"][i]
            tokens, covers = problem["documents"][doc_id]
            print("\n%d. %s" % (i + 1, name_of(graph, doc_id)))
            print("   %s | %s | %s tokens" % (doc_id, CLEARANCE_NAMES[graph.nodes[doc_id]["clearance"]],
                                            "{:,}".format(tokens)))
            print("\n   Information provided:")
            for name in topic_names(data, covers):
                print("   [x] " + name)
            print("\n   Discovery path:")
            for line in path_lines(graph, discovered[doc_id]):
                print(line)

    print("\n" + THIN)
    print("SEARCH SUMMARY")
    print(THIN + "\n")
    print("Documents discovered:  %4d" % len(discovered))
    print("Eligible documents:    %4d" % len(problem["documents"]))
    print("States expanded:       %4d" % result["expanded"])
    print()
    say("Eligible means within your clearance, at most %d steps from the starting point, not outdated "
        "or superseded, and covering at least one needed topic." % MAX_HOPS, "")
    print()
    if not problem["documents"]:
        say("With no eligible documents, there was nothing to search.", "")
    elif status in ["complete", "reachable_part_only"]:
        where = "" if budget is None else " within the budget"
        if status == "reachable_part_only":
            where += " for the requirements that could be satisfied"
        if algorithm == "A*":
            say("Among the eligible documents, A* found the lowest-cost package%s." % where, "")
        else:
            say("A valid document package was found%s. Beam search does not guarantee the lowest-cost "
                "package." % where, "")
    elif status == "nothing_fits_budget":
        say("A* only rules out partial packages that cannot fit the budget, so no package of eligible "
            "documents fits it.", "")
    else:
        say("Beam search can miss packages that fit, so A* is needed to tell whether one exists.", "")
    print("\n" + THIN)


def print_details(result):
    print("\nDETAILED SEARCH STATISTICS")
    print(THIN)
    print("States expanded         %8d" % result["expanded"])
    print("Successors generated    %8d" % result["generated"])
    print("Peak frontier size      %8d" % result["peak_frontier_size"])
    print("Search time             %8.2f ms" % (result["runtime"] * 1000))
    print()
    say("Search time excludes discovery. Peak frontier size counts queue entries (A*) or the "
        "temporary next level (beam search), not total memory.", "")


def find_documents(graph, data):
    clearance = choose_clearance()
    if clearance == 0:
        return
    task = choose_task(data)
    if task is None:
        return
    title, start, requirements = task
    start = choose_start(graph, start, clearance)
    if start is None:
        return
    discovered = discover_documents(graph, start, clearance)
    while True:
        settings = choose_settings()
        if settings is None:
            return
        width, budget = settings
        problem = make_problem(task_documents(graph, discovered, requirements), requirements, budget)
        if width is None:
            algorithm = "A*"
            result = astar(problem)
        else:
            algorithm = "Beam search (width %d)" % width
            result = beam_search(problem, width)
        print_result(graph, data, (title, algorithm, clearance, budget), problem, result, discovered)

        choice = 1
        while choice == 1:
            print("\n  1  View detailed search statistics")
            print("  2  Change search settings")
            print("  3  Return to main menu")
            choice = ask_number("Choice [3]: ", 1, 3, default=3)
            if choice == 1:
                print_details(result)
        if choice != 2:
            return


def compare_clearances(graph, data):
    # a demonstration for the project, not something a real user could do:
    # it runs the same task as if the user had each clearance level
    task = choose_task(data)
    if task is None:
        return
    title, start, requirements = task
    if start is None:
        start = choose_start(graph, None, 4)
        if start is None:
            return
    width = ask_number("\nBeam width to compare with A* [3]: ", 1, 1000, default=3)
    if width == 0:
        return

    print("\n" + WIDE)
    print("CLEARANCE COMPARISON".center(60).rstrip())
    print(WIDE + "\n")
    print("Task:       " + title)
    print("Start:      " + name_of(graph, start))
    print("Algorithms: A* and beam search (width %d)" % width)
    print("\n%-15s %8s %12s %14s" % ("Clearance", "Eligible", "A* tokens", "Beam tokens"))
    print(THIN)
    any_incomplete = False
    for clearance in [1, 2, 3, 4]:
        label = "%d %s" % (clearance, CLEARANCE_NAMES[clearance])
        if not can_access(graph, start, clearance):
            print("%-15s %8s   starting point not accessible" % (label, "-"))
            continue
        documents = task_documents(graph, discover_documents(graph, start, clearance), requirements)
        problem = make_problem(documents, requirements)
        row = []
        for result in [astar(problem), beam_search(problem, width)]:
            text = "{:,}".format(result["cost"])
            if not result["found"]:
                text += "*"
                any_incomplete = True
            row.append(text)
        print("%-15s %8d %12s %14s" % (label, len(problem["documents"]), row[0], row[1]))
    print(THIN)
    if any_incomplete:
        say("* Task incomplete: no eligible document at that level covers every requirement. The cost "
            "is for the requirements that can be covered.", "")
        print()
    say("A* tokens are the lowest cost among that level's eligible documents.", "")


def main():
    name = "base"
    if len(sys.argv) > 1:
        name = sys.argv[1]
    if name not in DATASETS:
        print("Usage: python -m practical_extension.main [base|100|150|200]")
        return
    data = load_dataset("data/company_" + name + ".json")
    graph = load_graph("data/company_" + name + ".json")
    while True:
        print("\n" + WIDE)
        print("ORGANIZATIONAL KNOWLEDGE SEARCH".center(60).rstrip())
        print(("%s (fictional), %s" % (data["company"]["name"], plural(len(data["documents"]), "document")))
              .center(60).rstrip())
        print(WIDE)
        print("  1  Find documents for a task")
        print("  2  Compare clearance levels (demonstration)")
        print("  3  Quit")
        choice = ask_number("Choice: ", 1, 3)
        if choice == 1:
            find_documents(graph, data)
        elif choice == 2:
            compare_clearances(graph, data)
        elif choice == 3:
            return


if __name__ == "__main__":
    main()
