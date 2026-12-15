# Experiments comparing A* and beam search on the same tasks.
# Saves CSV files to results/data (visualizations.py makes the figures from them)

import copy
import csv 
import os
import random
import statistics  # https://docs.python.org/3/library/statistics.html

from build_dataset import build_relationships
from core.candidates import discover_documents, task_documents
from core.graph import build_graph, load_dataset
from core.search import astar, beam_search, make_problem

TASKS = 40  # Random tasks per setting
# searches only take microseconds to milliseconds, so each one is timed 5 times and we keep the median. The time is only the search itself, not discovery or building the problem
REPEATS = 5
ALGORITHMS = ["A* (h=0)", "A*", "beam k=1", "beam k=3", "beam k=5", "beam k=10"]
# Topics a random task can ask for (people_operations is left out, no real task needs it)
TOPICS = ["launch_strategy", "product_strategy", "technical_architecture", "infrastructure", "security",
          "compliance", "incident_history", "customer_feedback", "customer_research", "data_analytics",
          "pricing", "financial_planning", "project_timeline"]


def run_algorithm(name, problem):
    times = []
    for _ in range(REPEATS):
        if name == "A* (h=0)":
            result = astar(problem, "zero")
        elif name == "A*":
            result = astar(problem)
        else:
            result = beam_search(problem, int(name.split("=")[1]))
        times.append(result["runtime"])
    result["runtime"] = statistics.median(times)
    return result


def run_task(graph, start, requirements, clearance, hops, info, budget_percent=None):
    # every algorithm gets exactly the same documents, costs and budget
    discovered = discover_documents(graph, start, clearance, hops)
    documents = task_documents(graph, discovered, requirements)
    # the reference optimum is always worked out with no budget.
    # feasible = the whole original task can be done at this clearance
    reference = astar(make_problem(documents, requirements))
    optimal = None
    if reference["found"]:
        optimal = reference["cost"]
    budget = None
    if budget_percent is not None:
        if optimal is None:
            return []  # budgets are a percentage of the optimum, so tasks with no optimum are left out
        budget = optimal * budget_percent // 100  # whole tokens, rounded down (integer math, no float errors)
    problem = make_problem(documents, requirements, budget)

    rows = []
    for name in ALGORITHMS:
        result = run_algorithm(name, problem)
        row = dict(info)
        row["start"] = start
        row["start_accessible"] = graph.nodes[start]["clearance"] <= clearance
        row["clearance"] = clearance
        row["hops"] = hops
        row["num_requirements"] = len(requirements)
        row["requirements"] = " ".join(requirements)
        row["eligible_documents"] = len(problem["documents"])
        row["unreachable_requirements"] = len(problem["unreachable"])
        row["feasible"] = optimal is not None
        row["optimal_cost"] = optimal
        row["budget"] = budget
        row["algorithm"] = name
        row["status"] = result["status"]
        row["found"] = result["found"]
        row["cost"] = result["cost"]  # 0 when nothing was found, which isn't a real package
        row["cost_ratio"] = None
        if result["found"]:
            row["cost_ratio"] = result["cost"] / optimal
        row["covered"] = len(result["covered"])
        row["expanded"] = result["expanded"]
        row["generated"] = result["generated"]
        row["peak_frontier_size"] = result["peak_frontier_size"]
        row["runtime_s"] = result["runtime"]
        rows.append(row)
    return rows


def random_tasks(graph, count, num_requirements, seed):
    # random (start, requirements) pairs. the starts are projects, people and departments that everyone can see, so the same task works at every clearance level.
    # the requirements come out in a random order, so the first n of them are a smaller version of the task
    rng = random.Random(seed)
    starts = []
    for node in sorted(graph.nodes):
        if graph.nodes[node]["type"] in ["project", "employee", "department"] and graph.nodes[node]["clearance"] == 1:
            starts.append(node)
    tasks = []
    for _ in range(count):
        tasks.append((rng.choice(starts), rng.sample(TOPICS, num_requirements)))
    return tasks


def redundancy_variant(data, variant):
    '''
    Made-up changes to which topics documents cover, only for this experiment (not real contents):
        - "single": every document only keeps its first topic, so no document covers two requirements
        - "overlapping": every document also gets one topic from another document in the same project
    '''
    data = copy.deepcopy(data)
    rng = random.Random(5)
    if variant == "single":
        for doc in data["documents"]:
            doc["topics"] = doc["topics"][:1]
    if variant == "overlapping":
        by_project = {}
        for doc in data["documents"]:
            if doc["projects"]:
                by_project.setdefault(doc["projects"][0], []).append(doc)
        for doc in data["documents"]:
            extra = []
            if doc["projects"]:
                for other in by_project[doc["projects"][0]]:
                    for topic in other["topics"]:
                        if topic not in doc["topics"] and topic not in extra:
                            extra.append(topic)
            if extra:
                doc["topics"] = doc["topics"] + [rng.choice(sorted(extra))]
    # rebuild the covers links so they match the new topics (discovery skips topics, so it's unchanged)
    data["relationships"] = build_relationships(data)
    return data


def median_of(rows, column):
    if not rows:
        return None
    return statistics.median([r[column] for r in rows])


def summarize(rows, group_by):
    '''One line per setting and algorithm. what each column is out of:
        - success / optimal rate: out of the feasible tasks (A* could do the whole task with no budget)
        - cost ratios: out of the runs that found a complete package
        - medians ending in _all: every task. ending in _feasible: only feasible tasks
    '''
    groups = {}
    for row in rows:
        key = tuple([row[k] for k in group_by] + [row["algorithm"]])
        groups.setdefault(key, []).append(row)
    summary = []
    for key, group in groups.items():
        feasible = [r for r in group if r["feasible"]]
        found = [r for r in feasible if r["found"]]
        optimal = [r for r in found if r["cost"] == r["optimal_cost"]]
        ratios = [r["cost_ratio"] for r in found]
        line = {}
        for i in range(len(group_by)):
            line[group_by[i]] = key[i]
        line["algorithm"] = key[-1]
        line["tasks"] = len(group)
        line["feasible_tasks"] = len(feasible)
        line["success_rate"] = len(found) / len(feasible) if feasible else None
        line["optimal_rate"] = len(optimal) / len(feasible) if feasible else None
        line["mean_cost_ratio"] = statistics.mean(ratios) if ratios else None
        line["max_cost_ratio"] = max(ratios) if ratios else None
        line["median_eligible_documents"] = median_of(group, "eligible_documents")
        for column in ["expanded", "generated", "peak_frontier_size", "runtime_s"]:
            line["median_" + column + "_all"] = median_of(group, column)
            line["median_" + column + "_feasible"] = median_of(feasible, column)
        summary.append(line)
    return summary


def save_csv(name, rows):
    with open("results/data/" + name + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    os.makedirs("results/data", exist_ok=True)
    data = {}
    graphs = {}
    for name in ["base", "100", "150", "200"]:
        data[name] = load_dataset("data/company_" + name + ".json")
        graphs[name] = build_graph(data[name])
    size = {}  # real number of documents in each company
    for name in data:
        size[name] = len(data[name]["documents"])

    print("A. knowledge base size")
    # The tasks are picked once from the base company, which is part of every bigger version,
    # So every size gets exactly the same tasks
    rows = []
    tasks = random_tasks(graphs["base"], TASKS, 5, seed=1)
    for name in ["base", "100", "150", "200"]:
        for start, reqs in tasks:
            rows += run_task(graphs[name], start, reqs, 3, 2, {"documents": size[name]})
    save_csv("exp_a_size", rows)
    summary = summarize(rows, ["documents"])
    save_csv("exp_a_size_summary", summary)

    print("B. number of requirements")
    # Each task gets 8 requirements in a random order. the 2, 4 and 6 versions use the first 2, 4, 6 of them
    rows = []
    for start, reqs in random_tasks(graphs["150"], TASKS, 8, seed=2):
        for num in [2, 4, 6, 8]:
            rows += run_task(graphs["150"], start, reqs[:num], 4, 3, {})
    save_csv("exp_b_requirements", rows)
    summary = summarize(rows, ["num_requirements"])
    save_csv("exp_b_requirements_summary", summary)

    print("C. clearance")
    rows = []
    for task in data["base"]["tasks"]:
        for clearance in [1, 2, 3, 4]:
            rows += run_task(graphs["base"], task["start"], task["requirements"], clearance, 2, {"task": task["id"]})
    save_csv("exp_c_clearance_benchmark", rows)
    summary = summarize(rows, ["clearance"])
    save_csv("exp_c_clearance_benchmark_summary", summary)
    rows = []
    for start, reqs in random_tasks(graphs["150"], TASKS, 4, seed=3):
        for clearance in [1, 2, 3, 4]:
            rows += run_task(graphs["150"], start, reqs, clearance, 3, {})
    save_csv("exp_c_clearance_random", rows)
    summary = summarize(rows, ["clearance"])
    save_csv("exp_c_clearance_random_summary", summary)

    print("D. beam width")
    rows = []
    for start, reqs in random_tasks(graphs["200"], TASKS, 6, seed=4):
        rows += run_task(graphs["200"], start, reqs, 4, 3, {})
    save_csv("exp_d_width", rows)
    summary = summarize(rows, [])
    save_csv("exp_d_width_summary", summary)

    print("E. redundancy")
    rows = []
    tasks = random_tasks(graphs["150"], TASKS, 5, seed=6)
    for variant in ["single", "original", "overlapping"]:
        graph = build_graph(redundancy_variant(data["150"], variant))
        for start, reqs in tasks:
            rows += run_task(graph, start, reqs, 4, 2, {"variant": variant})
    save_csv("exp_e_redundancy", rows)
    summary = summarize(rows, ["variant"])
    save_csv("exp_e_redundancy_summary", summary)

    print("F. token budget")
    # budget = optimal cost (worked out with no budget) x percent / 100, rounded down to whole tokens.
    # only feasible tasks are used, since there's no optimum to take a percentage of otherwise
    rows = []
    tasks = random_tasks(graphs["150"], TASKS, 6, seed=7)
    for percent in [100, 105, 110, 125, 150]:
        for start, reqs in tasks:
            rows += run_task(graphs["150"], start, reqs, 4, 3, {"budget_percent": percent}, budget_percent=percent)
    save_csv("exp_f_budget", rows)
    summary = summarize(rows, ["budget_percent"])
    save_csv("exp_f_budget_summary", summary)


if __name__ == "__main__":
    main()
