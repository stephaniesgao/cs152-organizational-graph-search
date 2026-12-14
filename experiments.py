# experiments comparing A* and beam search on the same tasks.
# saves CSV files to results/data and figures to results/figures
# run with: python experiments.py

import copy
import csv  # https://docs.python.org/3/library/csv.html
import os
import random
import statistics  # https://docs.python.org/3/library/statistics.html

import matplotlib

matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt  # https://matplotlib.org/stable/api/pyplot_summary.html

from candidates import discover_documents, task_documents
from graph import build_graph, load_dataset
from search import astar, beam_search, make_problem

TASKS = 40  # random tasks per setting
REPEATS = 5  # searches only take microseconds, so each one is timed 5 times and we keep the median
ALGORITHMS = ["A* (h=0)", "A*", "beam k=1", "beam k=3", "beam k=5", "beam k=10"]
# Okabe-Ito colorblind-friendly colors: https://jfly.uni-koeln.de/color/
COLORS = ["#999999", "#0072B2", "#D55E00", "#E69F00", "#009E73", "#CC79A7"]
# topics a random task can ask for (people_operations is left out, no real task needs it)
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


def run_task(graph, start, requirements, clearance, hops, info, budget_factor=None):
    # every algorithm gets exactly the same documents, costs and budget
    documents = task_documents(graph, discover_documents(graph, start, clearance, hops), requirements)
    best = astar(make_problem(documents, requirements))
    optimal = None
    if best["found"]:
        optimal = best["cost"]
    budget = None
    if budget_factor is not None:
        if optimal is None:
            return []  # budgets are relative to the optimal cost, so skip impossible tasks
        budget = optimal * budget_factor
    problem = make_problem(documents, requirements, budget)

    rows = []
    for name in ALGORITHMS:
        result = run_algorithm(name, problem)
        row = dict(info)
        row["start"] = start
        row["clearance"] = clearance
        row["hops"] = hops
        row["num_requirements"] = len(requirements)
        row["requirements"] = " ".join(sorted(requirements))
        row["candidates"] = len(problem["documents"])
        row["solvable"] = optimal is not None
        row["optimal_cost"] = optimal
        row["algorithm"] = name
        row["found"] = result["found"]
        row["cost"] = result["cost"]
        row["cost_ratio"] = None
        if result["found"] and optimal:
            row["cost_ratio"] = result["cost"] / optimal
        row["covered"] = len(result["covered"])
        row["expanded"] = result["expanded"]
        row["generated"] = result["generated"]
        row["biggest_frontier"] = result["biggest_frontier"]
        row["runtime_s"] = result["runtime"]
        rows.append(row)
    return rows


def random_tasks(graph, count, num_requirements, seed):
    # random (start, requirements) pairs. the starts are projects, people and departments
    # that everyone can see, so the same task works at every clearance level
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
    # "single": every document only keeps its first topic, so no document covers two requirements
    # "overlapping": every document also gets one topic from another document in the same project
    # (made up just for this experiment)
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
    return data


def summarize(rows, group_by):
    # one line per setting and algorithm. success and optimal rates are out of the tasks A* could solve
    groups = {}
    for row in rows:
        key = tuple([row[k] for k in group_by] + [row["algorithm"]])
        groups.setdefault(key, []).append(row)
    summary = []
    for key, group in groups.items():
        solvable = [r for r in group if r["solvable"]]
        found = [r for r in solvable if r["found"]]
        optimal = [r for r in found if r["cost"] == r["optimal_cost"]]
        ratios = [r["cost_ratio"] for r in found]
        line = {}
        for i in range(len(group_by)):
            line[group_by[i]] = key[i]
        line["algorithm"] = key[-1]
        line["tasks"] = len(group)
        line["solvable_tasks"] = len(solvable)
        line["success_rate"] = len(found) / len(solvable) if solvable else None
        line["optimal_rate"] = len(optimal) / len(solvable) if solvable else None
        line["mean_cost_ratio"] = statistics.mean(ratios) if ratios else None
        line["max_cost_ratio"] = max(ratios) if ratios else None
        for column in ["candidates", "expanded", "generated", "biggest_frontier", "runtime_s"]:
            line["median_" + column] = statistics.median([r[column] for r in group])
        summary.append(line)
    return summary


def save_csv(name, rows):
    with open("results/data/" + name + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, x, panels, x_label, title, filename, order=None):
    # one line per algorithm, one panel per measurement
    if order is None:
        order = sorted({line[x] for line in summary})
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    for ax, (column, label) in zip(axes, panels):
        for name, color in zip(ALGORITHMS, COLORS):
            xs = []
            ys = []
            for line in summary:
                if line["algorithm"] == name and line[column] is not None:
                    xs.append(order.index(line[x]))
                    ys.append(line[column])
            ax.plot(xs, ys, marker="o", color=color, label=name)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_xlabel(x_label)
        ax.set_ylabel(label)
        if "expanded" in column or "runtime" in column:
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig("results/figures/" + filename, dpi=150)
    plt.close(fig)


def plot_width(summary):
    # one bar per algorithm since this experiment has a single setting
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    panels = [("mean_cost_ratio", "mean cost / optimal cost"), ("optimal_rate", "share solved optimally"),
              ("median_expanded", "median states expanded")]
    for ax, (column, label) in zip(axes, panels):
        ax.bar(range(len(summary)), [line[column] for line in summary], color=COLORS)
        ax.set_xticks(range(len(summary)))
        ax.set_xticklabels([line["algorithm"] for line in summary], rotation=30)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("D. Beam width (200-document company, 6 requirements, clearance 4, 3 hops)")
    fig.tight_layout()
    fig.savefig("results/figures/d_beam_width.png", dpi=150)
    plt.close(fig)


def main():
    os.makedirs("results/data", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)
    data = {}
    graphs = {}
    for name in ["base", "100", "150", "200"]:
        data[name] = load_dataset("data/company_" + name + ".json")
        graphs[name] = build_graph(data[name])
    effort = [("median_expanded", "median states expanded"), ("median_runtime_s", "median runtime (s)"),
              ("mean_cost_ratio", "mean cost / optimal cost")]

    print("A. knowledge base size")
    rows = []
    for name, size in [("base", 60), ("100", 100), ("150", 150), ("200", 200)]:
        for start, reqs in random_tasks(graphs[name], TASKS, 5, seed=1):
            rows += run_task(graphs[name], start, reqs, 3, 2, {"documents": size})
    save_csv("exp_a_size", rows)
    summary = summarize(rows, ["documents"])
    save_csv("exp_a_size_summary", summary)
    plot(summary, "documents", effort, "documents in the knowledge base",
         "A. Knowledge base size (5 requirements, clearance 3, 2 hops)", "a_size.png")

    print("B. number of requirements")
    rows = []
    for num in [2, 4, 6, 8]:
        for start, reqs in random_tasks(graphs["150"], TASKS, num, seed=2):
            rows += run_task(graphs["150"], start, reqs, 4, 3, {})
    save_csv("exp_b_requirements", rows)
    summary = summarize(rows, ["num_requirements"])
    save_csv("exp_b_requirements_summary", summary)
    plot(summary, "num_requirements", effort, "number of requirements",
         "B. Task size (150-document company, clearance 4, 3 hops)", "b_requirements.png")

    print("C. clearance")
    clearance_panels = [("solvable_tasks", "tasks with a complete package"),
                        ("median_candidates", "median candidate documents"),
                        ("median_expanded", "median states expanded")]
    rows = []
    for task in data["base"]["tasks"]:
        for clearance in [1, 2, 3, 4]:
            rows += run_task(graphs["base"], task["start"], task["requirements"], clearance, 2, {"task": task["id"]})
    save_csv("exp_c_clearance_benchmark", rows)
    summary = summarize(rows, ["clearance"])
    save_csv("exp_c_clearance_benchmark_summary", summary)
    plot(summary, "clearance", clearance_panels, "user clearance",
         "C. Clearance, the 8 benchmark tasks (base company, 2 hops)", "c_clearance_benchmark.png")
    rows = []
    for start, reqs in random_tasks(graphs["150"], TASKS, 4, seed=3):
        for clearance in [1, 2, 3, 4]:
            rows += run_task(graphs["150"], start, reqs, clearance, 3, {})
    save_csv("exp_c_clearance_random", rows)
    summary = summarize(rows, ["clearance"])
    save_csv("exp_c_clearance_random_summary", summary)
    plot(summary, "clearance", clearance_panels, "user clearance",
         "C. Clearance, random tasks (150-document company, 3 hops)", "c_clearance_random.png")

    print("D. beam width")
    rows = []
    for start, reqs in random_tasks(graphs["200"], TASKS, 6, seed=4):
        rows += run_task(graphs["200"], start, reqs, 4, 3, {})
    save_csv("exp_d_width", rows)
    summary = summarize(rows, [])
    save_csv("exp_d_width_summary", summary)
    plot_width(summary)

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
    plot(summary, "variant", [effort[0], effort[2], ("optimal_rate", "share solved optimally")],
         "document redundancy", "E. Redundancy (150-document company, 5 requirements)", "e_redundancy.png",
         order=["single", "original", "overlapping"])

    print("F. token budget")
    rows = []
    tasks = random_tasks(graphs["150"], TASKS, 6, seed=7)
    for factor in [1.0, 1.05, 1.1, 1.25, 1.5]:
        for start, reqs in tasks:
            rows += run_task(graphs["150"], start, reqs, 4, 3, {"budget_factor": factor}, budget_factor=factor)
    save_csv("exp_f_budget", rows)
    summary = summarize(rows, ["budget_factor"])
    save_csv("exp_f_budget_summary", summary)
    plot(summary, "budget_factor", [("success_rate", "success rate (of tasks A* solved)"), effort[0]],
         "token budget / optimal cost", "F. Token budget (150-document company, 6 requirements)", "f_budget.png")


if __name__ == "__main__":
    main()
