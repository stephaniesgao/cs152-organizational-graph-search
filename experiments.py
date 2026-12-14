# experiments comparing A* and beam search on the knowledge bases in data/.
# writes CSV files to results/data and figures to results/figures.
# run with: python experiments.py   (add --quick for a smaller, faster run)

from __future__ import annotations

import copy
import csv  # https://docs.python.org/3/library/csv.html
import gc  # https://docs.python.org/3/library/gc.html
import os
import random
import statistics  # https://docs.python.org/3/library/statistics.html
import sys
import time

import matplotlib

matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt  # https://matplotlib.org/stable/api/pyplot_summary.html

from access import MAX_CLEARANCE, MIN_CLEARANCE
from candidates import discover_documents, task_documents
from graph import build_graph, load_dataset
from search import astar, beam_search, make_problem

QUICK = "--quick" in sys.argv
DATA_DIR = "results/data"
FIGURE_DIR = "results/figures"

TASKS_PER_SETTING = 15 if QUICK else 40
TIMING_REPEATS = 3 if QUICK else 5
WIDTHS = [1, 3, 5, 10]
DATASETS = ["base", "100", "150", "200"]
DATASET_DOCS = {"base": 60, "100": 100, "150": 150, "200": 200}
# topics a random task can ask for (people_operations is left out: no real task needs it)
TASK_TOPICS = ["launch_strategy", "product_strategy", "technical_architecture", "infrastructure", "security",
               "compliance", "incident_history", "customer_feedback", "customer_research", "data_analytics",
               "pricing", "financial_planning", "project_timeline"]

# Okabe-Ito colorblind-safe colors: https://jfly.uni-koeln.de/color/
COLORS = {"A* (h=0)": "#999999", "A*": "#0072B2", "beam k=1": "#D55E00", "beam k=3": "#E69F00",
          "beam k=5": "#009E73", "beam k=10": "#CC79A7"}


# running and timing

def timed(run):
    # one search takes microseconds to milliseconds, so take the median of a few repeats.
    # garbage collection is paused while timing and put back how it was afterwards
    runtimes = []
    gc_was_on = gc.isenabled()
    gc.disable()
    try:
        for _ in range(TIMING_REPEATS):
            result = run()
            runtimes.append(result["runtime"])
    finally:
        if gc_was_on:
            gc.enable()
    result["runtime"] = statistics.median(runtimes)
    return result


def algorithm_runs(problem):
    # every algorithm on the same problem: (label, result)
    runs = [("A* (h=0)", timed(lambda: astar(problem, "zero"))), ("A*", timed(lambda: astar(problem, "max")))]
    for width in WIDTHS:
        runs.append(("beam k=%d" % width, timed(lambda k=width: beam_search(problem, k))))
    return runs


def run_instance(graph, start, requirements, clearance, hops, setting, budget_factor=None):
    # discovery once (same candidates for every algorithm), then all algorithms
    t0 = time.perf_counter()
    found = discover_documents(graph, start, clearance, hops)
    actions = task_documents(graph, found, requirements)
    discovery_time = time.perf_counter() - t0

    problem = make_problem(actions, requirements)
    reference = astar(problem)
    optimal = reference["cost"] if reference["found"] else None
    if budget_factor is not None:
        if optimal is None:
            return []
        problem = make_problem(actions, requirements, budget=optimal * budget_factor)

    rows = []
    for label, result in algorithm_runs(problem):
        ratio = ""
        if result["found"] and optimal:
            ratio = result["cost"] / optimal
        rows.append({**setting,
            "start": start, "clearance": clearance, "hops": hops, "num_requirements": len(requirements),
            "requirements": " ".join(sorted(requirements)),
            "discovered_documents": len(found), "candidate_documents": len(actions),
            "solvable": optimal is not None, "optimal_cost": optimal if optimal is not None else "",
            "algorithm": label, "found": result["found"], "reason": result["reason"],
            "cost": result["cost"], "cost_ratio": ratio,
            "requirements_covered": len(result["covered"]),
            "coverage_pct": round(100 * len(result["covered"]) / max(1, len(requirements)), 1),
            "expanded": result["expanded"], "generated": result["generated"],
            "peak_frontier": result["peak_frontier"], "runtime_s": result["runtime"],
            "discovery_s": discovery_time})
    return rows


def random_tasks(graph, count, num_requirements, seed):
    # random (start, requirements) pairs. starts are projects, people or departments everyone can see,
    # so the same task can be run at every clearance level
    rng = random.Random(seed)
    starts = []
    for node in sorted(graph.nodes):
        if graph.nodes[node]["type"] in ("project", "employee", "department") and graph.nodes[node]["clearance"] == 1:
            starts.append(node)
    tasks = []
    for _ in range(count):
        tasks.append((rng.choice(starts), rng.sample(TASK_TOPICS, num_requirements)))
    return tasks


# the experiments

def experiment_size(datasets):
    rows = []
    for name in DATASETS:
        graph = datasets[name][1]
        for start, reqs in random_tasks(graph, TASKS_PER_SETTING, 5, seed=1):
            rows += run_instance(graph, start, reqs, 3, 2, {"experiment": "size", "dataset": name,
                                                             "documents": DATASET_DOCS[name]})
    return rows


def experiment_requirements(datasets):
    rows = []
    graph = datasets["150"][1]
    for num in [2, 4, 6, 8]:
        for start, reqs in random_tasks(graph, TASKS_PER_SETTING, num, seed=2):
            rows += run_instance(graph, start, reqs, 4, 3, {"experiment": "requirements", "dataset": "150"})
    return rows


def experiment_clearance(datasets):
    rows = []
    # the hand-made benchmark tasks
    data, graph = datasets["base"]
    for task in data["tasks"]:
        for clearance in range(MIN_CLEARANCE, MAX_CLEARANCE + 1):
            rows += run_instance(graph, task["start"], task["requirements"], clearance, 2,
                                 {"experiment": "clearance_benchmark", "dataset": "base", "task": task["id"]})
    # random tasks on a larger company, the same tasks at every level
    graph = datasets["150"][1]
    for start, reqs in random_tasks(graph, TASKS_PER_SETTING, 4, seed=3):
        for clearance in range(MIN_CLEARANCE, MAX_CLEARANCE + 1):
            rows += run_instance(graph, start, reqs, clearance, 3, {"experiment": "clearance_random", "dataset": "150"})
    return rows


def experiment_width(datasets):
    rows = []
    graph = datasets["200"][1]
    for start, reqs in random_tasks(graph, TASKS_PER_SETTING, 6, seed=4):
        rows += run_instance(graph, start, reqs, 4, 3, {"experiment": "width", "dataset": "200"})
    return rows


def redundancy_variant(data, variant, seed=5):
    # "single": each document keeps only its first topic (no document covers two requirements).
    # "original": as generated.
    # "overlapping": each document also picks up one topic from another document in its project,
    # so documents share more information. these are synthetic edits made only for this experiment.
    data = copy.deepcopy(data)
    rng = random.Random(seed)
    if variant == "single":
        for doc in data["documents"]:
            doc["topics"] = doc["topics"][:1]
    elif variant == "overlapping":
        by_project = {}
        for doc in data["documents"]:
            for project in doc["projects"][:1]:
                by_project.setdefault(project, []).append(doc)
        for doc in data["documents"]:
            neighbors = by_project.get(doc["projects"][0], []) if doc["projects"] else []
            extra = []
            for other in neighbors:
                for topic in other["topics"]:
                    if topic not in doc["topics"] and topic not in extra:
                        extra.append(topic)
            if extra:
                doc["topics"] = doc["topics"] + [rng.choice(sorted(extra))]
    return data


def experiment_redundancy(datasets):
    rows = []
    base_data = datasets["150"][0]
    tasks = random_tasks(datasets["150"][1], TASKS_PER_SETTING, 5, seed=6)
    for variant in ["single", "original", "overlapping"]:
        graph = build_graph(redundancy_variant(base_data, variant))
        for start, reqs in tasks:
            rows += run_instance(graph, start, reqs, 4, 2, {"experiment": "redundancy", "dataset": "150",
                                                             "variant": variant})
    return rows


def experiment_budget(datasets):
    rows = []
    graph = datasets["150"][1]
    tasks = random_tasks(graph, TASKS_PER_SETTING, 6, seed=7)
    for factor in [1.0, 1.05, 1.1, 1.25, 1.5]:
        for start, reqs in tasks:
            rows += run_instance(graph, start, reqs, 4, 3, {"experiment": "budget", "dataset": "150",
                                                             "budget_factor": factor}, budget_factor=factor)
    return rows


# summaries

def number(value):
    if value in ("", None):
        return None
    return float(value)


def median_or_blank(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else ""


def mean_or_blank(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else ""


def summarize(rows, group_keys):
    # one line per group and algorithm. success, optimality and cost ratio only count instances
    # A* proved solvable, so every rate says what it is out of.
    groups = {}
    for row in rows:
        key = tuple(row.get(k, "") for k in group_keys) + (row["algorithm"],)
        groups.setdefault(key, []).append(row)
    summary = []
    for key, group in groups.items():
        solvable = [r for r in group if r["solvable"]]
        found = [r for r in solvable if r["found"]]
        optimal = [r for r in found if r["cost"] == r["optimal_cost"]]
        line = dict(zip(group_keys + ["algorithm"], key))
        line.update({
            "instances": len(group),
            "solvable_instances": len(solvable),
            "found_on_solvable": len(found),
            "success_rate_on_solvable": round(len(found) / len(solvable), 3) if solvable else "",
            "optimal_rate_on_solvable": round(len(optimal) / len(solvable), 3) if solvable else "",
            "mean_cost_ratio_found": mean_or_blank([number(r["cost_ratio"]) for r in found]),
            "max_cost_ratio_found": max([number(r["cost_ratio"]) for r in found]) if found else "",
            "mean_coverage_pct_unsolved": mean_or_blank([r["coverage_pct"] for r in group if not r["found"]]),
            "median_candidates": median_or_blank([r["candidate_documents"] for r in group]),
            "median_expanded": median_or_blank([r["expanded"] for r in group]),
            "median_generated": median_or_blank([r["generated"] for r in group]),
            "median_peak_frontier": median_or_blank([r["peak_frontier"] for r in group]),
            "median_runtime_s": median_or_blank([r["runtime_s"] for r in group]),
        })
        summary.append(line)
    return summary


def write_csv(name, rows):
    if not rows:
        return
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with open(os.path.join(DATA_DIR, name + ".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# figures

def plot_lines(summary, x_key, panels, x_label, title, filename, x_values=None):
    # one line per algorithm; x_values gives the order for text categories
    order = x_values or sorted({r[x_key] for r in summary})
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    for ax, (y_key, y_label) in zip(axes, panels):
        for algorithm, color in COLORS.items():
            points = [(r[x_key], number(r[y_key])) for r in summary if r["algorithm"] == algorithm and r[y_key] != ""]
            points.sort(key=lambda p: order.index(p[0]))
            ax.plot([order.index(p[0]) for p in points], [p[1] for p in points], marker="o", color=color, label=algorithm)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        if "expanded" in y_key or "runtime" in y_key:
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, filename), dpi=150)
    plt.close(fig)


def plot_bars(summary, panels, title, filename):
    # one bar per algorithm, for experiments with a single setting
    labels = [r["algorithm"] for r in summary]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    for ax, (y_key, y_label) in zip(axes, panels):
        ax.bar(range(len(labels)), [number(r[y_key]) or 0 for r in summary], color=[COLORS[a] for a in labels])
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30)
        ax.set_ylabel(y_label)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, filename), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)
    started = time.time()
    datasets = {}
    for name in DATASETS:
        data = load_dataset("data/company_%s.json" % name)
        datasets[name] = (data, build_graph(data))

    plan = [
        ("exp_a_size", experiment_size, ["dataset", "documents"]),
        ("exp_b_requirements", experiment_requirements, ["num_requirements"]),
        ("exp_c_clearance", experiment_clearance, ["experiment", "clearance"]),
        ("exp_d_width", experiment_width, []),
        ("exp_e_redundancy", experiment_redundancy, ["variant"]),
        ("exp_f_budget", experiment_budget, ["budget_factor"]),
    ]
    summaries = {}
    for name, experiment, keys in plan:
        print("Running", name)
        rows = experiment(datasets)
        summaries[name] = summarize(rows, keys)
        write_csv(name, rows)
        write_csv(name + "_summary", summaries[name])

    print("Drawing figures")
    effort = [("median_expanded", "median states expanded"), ("median_runtime_s", "median runtime (s)"),
              ("mean_cost_ratio_found", "mean cost / optimal cost")]
    plot_lines(summaries["exp_a_size"], "documents", effort, "documents in the knowledge base",
               "A. Knowledge-base size (5 requirements, clearance 3, radius 2)", "a_size.png")
    plot_lines(summaries["exp_b_requirements"], "num_requirements", effort, "number of requirements",
               "B. Task size (150-document company, clearance 4, radius 3)", "b_requirements.png")
    for kind, radius in [("benchmark", 2), ("random", 3)]:
        rows = [r for r in summaries["exp_c_clearance"] if r["experiment"] == "clearance_" + kind]
        plot_lines(rows, "clearance", [("solvable_instances", "tasks with a complete package"),
                                       ("median_candidates", "median usable candidate documents"),
                                       ("median_expanded", "median states expanded")],
                   "user clearance level", "C. Clearance, %s tasks (radius %d)" % (kind, radius),
                   "c_clearance_%s.png" % kind)
    plot_bars(summaries["exp_d_width"], [("mean_cost_ratio_found", "mean cost / optimal cost"),
                                         ("optimal_rate_on_solvable", "share solved optimally"),
                                         ("median_expanded", "median states expanded")],
              "D. Beam width (200-document company, 6 requirements, clearance 4, radius 3)", "d_beam_width.png")
    plot_lines(summaries["exp_e_redundancy"], "variant", [effort[0], effort[2],
               ("optimal_rate_on_solvable", "share solved optimally")], "document redundancy",
               "E. Document redundancy (150-document company, 5 requirements)", "e_redundancy.png",
               x_values=["single", "original", "overlapping"])
    plot_lines(summaries["exp_f_budget"], "budget_factor", [("success_rate_on_solvable", "success rate (of tasks A* solved)"),
               ("median_expanded", "median states expanded")], "token budget / optimal cost",
               "F. Token budget (150-document company, 6 requirements)", "f_budget.png")
    print("Done in %.1f seconds" % (time.time() - started))


if __name__ == "__main__":
    main()
