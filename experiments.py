# runs all the experiments and makes all the figures
# python experiments.py (or --quick for a fast check)

import csv  # https://docs.python.org/3/library/csv.html
import gc  # https://docs.python.org/3/library/gc.html
import os
import random
import statistics  # https://docs.python.org/3/library/statistics.html
import sys
import textwrap
import time

import matplotlib
matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt  # https://matplotlib.org/stable/api/pyplot_summary.html
import networkx as nx

from graph import (CLEARANCE_NAMES, EXAMPLE_QUERIES, build_org_graph, build_synthetic_graph,
                   can_access, is_valid_path, subgraph_for_clearance)
from search import astar, choose_landmarks, compute_landmark_distances, make_landmark_heuristic, rrt

QUICK = "--quick" in sys.argv
NUM_TRIALS = 5 if QUICK else 30  # RRT runs per query
GRAPH_SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]
QUERIES_PER_GRAPH = 4 if QUICK else 10
TIMING_REPEATS = 5 if QUICK else 20  # repeat A* this many times for timing
RRT_TIMING_REPEATS = 3 if QUICK else 5  # repeat each RRT trial (same seed = same run) for timing
NUM_LANDMARKS = 4
STRUCTURES = ["sparse", "dense", "community"]
DATA_DIR = os.path.join("results", "data")
FIG_DIR = os.path.join("results", "figures")
CANONICAL_START = "Authentication Migration Project"
CANONICAL_GOAL = "Adopt OAuth 2.0 Decision"

# colorblind-friendly colors: https://jfly.uni-koeln.de/color/
CLEARANCE_COLORS = {0: "#0072B2", 1: "#009E73", 2: "#E69F00", 3: "#D55E00"}
ALGO_COLORS = {"A* (h=0)": "#0072B2", "A* (landmark)": "#56B4E9",
               "A* (landmark) + preprocessing": "#009E73", "RRT": "#D55E00",
               "RRT tree size": "#D55E00", "RRT BFS visits": "#CC79A7"}

COLUMNS = ["experiment", "graph", "structure", "num_nodes", "graph_seed", "query", "start", "goal",
           "clearance", "status", "optimal_length", "algorithm", "trial_seed", "goal_sample_rate",
           "max_iterations", "found", "outcome", "path_length", "cost", "ratio",
           "astar_nodes_expanded", "rrt_iterations", "rrt_tree_size", "rrt_bfs_nodes_visited",
           "runtime_s", "preprocessing_time_s"]


# helpers

def write_csv(filename, rows, columns):
    with open(os.path.join(DATA_DIR, filename), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print("  wrote", filename, "(" + str(len(rows)) + " rows)")


def median_or_blank(values):
    return statistics.median(values) if values else ""


def fraction(part, whole):
    return round(part / whole, 4) if whole else ""


def mean_or_blank(values):
    return round(statistics.mean(values), 4) if values else ""


def number(value):
    # blank summary cells become NaN, which matplotlib just skips instead of crashing
    return float("nan") if value == "" else value


def select(rows, **conditions):
    # rows that match all the given values, like select(rows, algorithm="rrt")
    result = []
    for row in rows:
        if all(row[key] == value for key, value in conditions.items()):
            result.append(row)
    return result


def group_by(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return groups


def timed_astar(g, start, goal, clearance, heuristic):
    # one run is too fast to time well, so run it a bunch and take the median.
    # garbage collection is paused so it can't randomly land inside one timing
    runtimes = []
    gc_was_on = gc.isenabled()
    gc.disable()
    try:
        for _ in range(TIMING_REPEATS):
            result = astar(g, start, goal, clearance, heuristic=heuristic)
            runtimes.append(result["runtime"])
    finally:
        # put garbage collection back how it was, even if something crashed
        if gc_was_on:
            gc.enable()
    return result, statistics.median(runtimes)


def timed_rrt(g, start, goal, clearance, repeats, **settings):
    # same idea for RRT: the same seed gives the same run, so repeating it just
    # measures the time more reliably (and double-checks it really is the same run)
    runtimes = []
    first = None
    gc_was_on = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            result = rrt(g, start, goal, clearance, **settings)
            runtimes.append(result["runtime"])
            if first is None:
                first = result
            assert result["path"] == first["path"] and result["iterations"] == first["iterations"]
    finally:
        if gc_was_on:
            gc.enable()
    return first, statistics.median(runtimes)


def landmark_preprocessing(g, clearance):
    # landmark setup, timed separately from the searches
    runtimes = []
    gc_was_on = gc.isenabled()
    gc.disable()
    try:
        for _ in range(5):
            t0 = time.perf_counter()
            landmarks = choose_landmarks(g, NUM_LANDMARKS, clearance, seed=0)
            distances = compute_landmark_distances(g, landmarks, clearance)
            runtimes.append(time.perf_counter() - t0)
    finally:
        if gc_was_on:
            gc.enable()
    return distances, statistics.median(runtimes)


def classify(g, start, goal, clearance):
    # the right answer for this query, double-checked with networkx
    if not can_access(g, start, clearance) or not can_access(g, goal, clearance):
        return "unauthorized_endpoint", ""
    result = astar(g, start, goal, clearance)
    visible = subgraph_for_clearance(g, clearance)
    assert result["found"] == nx.has_path(visible, start, goal)
    if not result["found"]:
        return "unreachable", ""
    assert result["cost"] == nx.shortest_path_length(visible, start, goal)
    return "reachable", result["cost"]


def new_row(base, **values):
    # a row with every column filled in (blank by default)
    row = {}
    for column in COLUMNS:
        row[column] = ""
    row.update(base)
    row.update(values)
    return row


def path_columns(row, g, result, clearance):
    # fills in the path columns and makes sure the path is legal
    row["found"] = result["found"]
    if result["found"]:
        assert is_valid_path(g, result["path"], clearance), result["path"]
        assert result["path"][0] == row["start"] and result["path"][-1] == row["goal"]
        row["path_length"] = len(result["path"]) - 1
        row["cost"] = result["cost"]
        if row["optimal_length"] != "" and row["optimal_length"] > 0:
            row["ratio"] = row["path_length"] / row["optimal_length"]


def run_instance(g, base, landmark_info, run_astar=True, max_iterations=1000, goal_sample_rate=0.1):
    # runs every algorithm on one query and returns the rows
    start, goal, clearance = base["start"], base["goal"], base["clearance"]
    base["status"], base["optimal_length"] = classify(g, start, goal, clearance)
    rows = []
    if run_astar:
        distances, prep_time = landmark_info
        variants = [("astar_h0", None, ""),
                    ("astar_landmark", make_landmark_heuristic(distances, goal), prep_time)]
        for name, heuristic, prep in variants:
            result, runtime = timed_astar(g, start, goal, clearance, heuristic)
            row = new_row(base, algorithm=name, astar_nodes_expanded=result["nodes_expanded"],
                       runtime_s=runtime, preprocessing_time_s=prep)
            path_columns(row, g, result, clearance)
            # A* should always match the right answer exactly
            assert result["found"] == (base["status"] == "reachable")
            if result["found"]:
                assert result["cost"] == base["optimal_length"]
            rows.append(row)
    # runtimes are only summarized over reachable queries, so only those get repeated
    # (unreachable ones burn the whole budget and would just make the run much slower)
    repeats = RRT_TIMING_REPEATS if base["status"] == "reachable" else 1
    for seed in range(NUM_TRIALS):
        result, runtime = timed_rrt(g, start, goal, clearance, repeats, max_iterations=max_iterations,
                                    goal_sample_rate=goal_sample_rate, random_seed=seed)
        # the tree should never have a node the user can't see
        for node in result["parents"]:
            assert can_access(g, node, clearance)
        row = new_row(base, algorithm="rrt", trial_seed=seed, goal_sample_rate=goal_sample_rate,
                   max_iterations=max_iterations, rrt_iterations=result["iterations"],
                   rrt_tree_size=result["tree_size"],
                   rrt_bfs_nodes_visited=result["bfs_nodes_visited"], runtime_s=runtime)
        path_columns(row, g, result, clearance)
        if base["status"] != "reachable":
            assert not result["found"]  # RRT must never "find" a path that does not exist
            row["outcome"] = "correct_failure" if base["status"] == "unreachable" else "unauthorized_endpoint"
        else:
            assert result["found"] or result["iterations"] == max_iterations
            row["outcome"] = "success" if result["found"] else "budget_exhausted"
        rows.append(row)
    return rows


def random_pairs(g, count, seed):
    # random start/goal pairs (seeded so they're the same every run)
    rng = random.Random(seed)
    nodes = sorted(g.nodes)
    pairs = []
    for _ in range(count):
        pairs.append(tuple(rng.sample(nodes, 2)))
    return pairs


def synthetic_rows(experiment, structure, num_nodes, clearances, graph_seeds, **rrt_settings):
    # runs every query at every clearance on random graphs of one type
    rows = []
    for graph_seed in graph_seeds:
        g = build_synthetic_graph(num_nodes, structure, graph_seed)
        pairs = random_pairs(g, QUERIES_PER_GRAPH, seed=1000 + graph_seed)
        for clearance in clearances:
            landmark_info = landmark_preprocessing(g, clearance) if rrt_settings.get("run_astar", True) else None
            for q, (start, goal) in enumerate(pairs):
                base = {"experiment": experiment, "graph": structure + "_" + str(num_nodes),
                        "structure": structure, "num_nodes": num_nodes, "graph_seed": graph_seed,
                        "query": "q" + str(q), "start": start, "goal": goal, "clearance": clearance}
                rows += run_instance(g, base, landmark_info, **rrt_settings)
    return rows


def summarize(rows, keys):
    # one summary row per group. column names say what each number is out of:
    # "_reachable" = only queries where a path exists, "_s" = seconds
    summary = []
    for key, group in sorted(group_by(rows, keys).items(), key=lambda item: item[0]):
        h0 = select(group, algorithm="astar_h0")
        h0_reach = select(h0, status="reachable")
        lm_reach = select(group, algorithm="astar_landmark", status="reachable")
        rrt_all = select(group, algorithm="rrt")
        rrt_reach = select(rrt_all, status="reachable")
        rrt_unreach = select(rrt_all, status="unreachable")
        successes = select(rrt_reach, found=True)
        # ratio is blank for start == goal (optimal length 0), so those are left out
        ratios = [r["ratio"] for r in successes if r["ratio"] != ""]
        # landmark A* if you only ran one query: search plus all the preprocessing
        with_prep = [r["runtime_s"] + r["preprocessing_time_s"] for r in lm_reach]
        row = dict(zip(keys, key))
        row.update({
            "instances": len(h0),
            "reachable_fraction": fraction(len(h0_reach), len(h0)),
            "unreachable_fraction": fraction(len(select(h0, status="unreachable")), len(h0)),
            "unauthorized_fraction": fraction(len(select(h0, status="unauthorized_endpoint")), len(h0)),
            "mean_optimal_length_reachable": mean_or_blank([r["optimal_length"] for r in h0_reach]),
            "astar_h0_median_expanded_reachable": median_or_blank([r["astar_nodes_expanded"] for r in h0_reach]),
            "astar_landmark_median_expanded_reachable": median_or_blank([r["astar_nodes_expanded"] for r in lm_reach]),
            "astar_h0_median_runtime_s_reachable": median_or_blank([r["runtime_s"] for r in h0_reach]),
            "astar_landmark_median_runtime_s_reachable": median_or_blank([r["runtime_s"] for r in lm_reach]),
            "landmark_median_preprocessing_s": median_or_blank([r["preprocessing_time_s"] for r in lm_reach]),
            "astar_landmark_median_runtime_plus_preprocessing_s_reachable": median_or_blank(with_prep),
            "rrt_trials_reachable": len(rrt_reach),
            "rrt_successes_reachable": len(successes),
            "rrt_budget_exhausted_reachable": len(select(rrt_reach, outcome="budget_exhausted")),
            "rrt_success_rate_reachable": fraction(len(successes), len(rrt_reach)),
            "rrt_trials_unreachable": len(rrt_unreach),
            "rrt_found_path_on_unreachable": len(select(rrt_unreach, found=True)),
            # these medians are over every RRT trial on a reachable query, failed ones included
            "rrt_median_iterations_reachable": median_or_blank([r["rrt_iterations"] for r in rrt_reach]),
            "rrt_median_tree_size_reachable": median_or_blank([r["rrt_tree_size"] for r in rrt_reach]),
            "rrt_median_bfs_visits_reachable": median_or_blank([r["rrt_bfs_nodes_visited"] for r in rrt_reach]),
            "rrt_median_runtime_s_reachable": median_or_blank([r["runtime_s"] for r in rrt_reach]),
            "rrt_median_ratio_successes": median_or_blank(ratios),
            "rrt_mean_ratio_successes": mean_or_blank(ratios),
            "rrt_max_ratio_successes": max(ratios) if ratios else "",
            "rrt_fraction_optimal_successes": fraction(ratios.count(1.0), len(ratios)),
        })
        summary.append(row)
    return summary


# experiments

def experiment_org():
    # experiments 1 and 2: every example query at every clearance on the company graph
    g = build_org_graph()
    rows = []
    for clearance in range(4):
        landmark_info = landmark_preprocessing(g, clearance)
        for query in EXAMPLE_QUERIES:
            base = {"experiment": "exp1", "graph": "org", "structure": "org", "num_nodes": g.number_of_nodes(),
                    "query": query["name"], "start": query["start"], "goal": query["goal"],
                    "clearance": clearance}
            rows += run_instance(g, base, landmark_info)
    write_csv("exp1_algorithm_comparison.csv", rows, COLUMNS)

    # experiment 2 gets one row per query and clearance
    per_instance = []
    for (name, clearance), group in group_by(rows, ["query", "clearance"]).items():
        h0 = select(group, algorithm="astar_h0")[0]
        lm = select(group, algorithm="astar_landmark")[0]
        trials = select(group, algorithm="rrt")
        found = select(trials, found=True)
        ratios = [r["ratio"] for r in found if r["ratio"] != ""]
        per_instance.append({
            "query": name, "clearance": clearance, "clearance_name": CLEARANCE_NAMES[clearance],
            "status": h0["status"], "optimal_length": h0["optimal_length"],
            "astar_h0_expanded": h0["astar_nodes_expanded"], "astar_landmark_expanded": lm["astar_nodes_expanded"],
            "astar_h0_runtime_s": h0["runtime_s"], "astar_landmark_runtime_s": lm["runtime_s"],
            "landmark_preprocessing_s": lm["preprocessing_time_s"],
            "rrt_trials": len(trials),
            "rrt_success_rate": round(len(found) / len(trials), 4) if h0["status"] == "reachable" else "",
            "rrt_median_path_length": median_or_blank([r["path_length"] for r in found]),
            "rrt_median_ratio": median_or_blank(ratios),
            "rrt_median_runtime_s": statistics.median([r["runtime_s"] for r in trials])})
    write_csv("exp2_clearance.csv", per_instance, list(per_instance[0].keys()))
    summary = summarize(rows, ["clearance"])
    write_csv("exp2_clearance_summary.csv", summary, list(summary[0].keys()))
    return g, rows, summary


def experiment_structure():
    rows = []
    for structure in STRUCTURES:
        rows += synthetic_rows("exp3", structure, 100, [0, 1, 2, 3], GRAPH_SEEDS)
    write_csv("exp3_structure.csv", rows, COLUMNS)
    summary = summarize(rows, ["structure", "clearance"]) + summarize(rows, ["structure"])
    for row in summary:
        row.setdefault("clearance", "all")
    write_csv("exp3_structure_summary.csv", summary, list(summary[0].keys()))
    return rows, summary


def experiment_size():
    rows = []
    for num_nodes in [50, 100, 250]:
        # only 3 seeds here because big unreachable cases make RRT burn its whole budget
        rows += synthetic_rows("exp4", "community", num_nodes, [1, 3], GRAPH_SEEDS[:3])
    write_csv("exp4_size.csv", rows, COLUMNS)
    summary = summarize(rows, ["num_nodes", "clearance"])
    write_csv("exp4_size_summary.csv", summary, list(summary[0].keys()))
    return summary


def experiment_rrt_parameters():
    rows = []
    for rate in [0.0, 0.05, 0.1, 0.3, 0.5, 1.0]:
        for budget in [100, 300, 1000]:
            rows += synthetic_rows("exp5", "community", 100, [3], GRAPH_SEEDS, run_astar=False,
                                   max_iterations=budget, goal_sample_rate=rate)
    write_csv("exp5_rrt_parameters.csv", rows, COLUMNS)
    summary = summarize(select(rows, status="reachable"), ["goal_sample_rate", "max_iterations"])
    # A* wasn't run here, so drop its empty columns
    unused = ["instances", "reachable_fraction", "unreachable_fraction", "unauthorized_fraction",
              "mean_optimal_length_reachable", "astar_h0_median_expanded_reachable",
              "astar_landmark_median_expanded_reachable", "astar_h0_median_runtime_s_reachable",
              "astar_landmark_median_runtime_s_reachable", "landmark_median_preprocessing_s",
              "astar_landmark_median_runtime_plus_preprocessing_s_reachable",
              "rrt_trials_unreachable", "rrt_found_path_on_unreachable"]
    for row in summary:
        for key in unused:
            del row[key]
    write_csv("exp5_rrt_parameters_summary.csv", summary, list(summary[0].keys()))
    return summary


# figures

def draw_org(ax, g, pos, clearance, title, paths=(), tree=None):
    # colors nodes by clearance and fades the ones this user can't see
    allowed = [n for n in g.nodes if can_access(g, n, clearance)]
    hidden = [n for n in g.nodes if not can_access(g, n, clearance)]
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#bbbbbb", width=0.8)
    for nodes, alpha in [(allowed, 1.0), (hidden, 0.15)]:
        nx.draw_networkx_nodes(g, pos, nodelist=nodes, ax=ax, node_size=140, alpha=alpha,
                               node_color=[CLEARANCE_COLORS[g.nodes[n]["clearance"]] for n in nodes])
    if tree is not None:
        tree_edges = [(child, parent) for child, parent in tree.items() if parent is not None]
        nx.draw_networkx_edges(g, pos, edgelist=tree_edges, ax=ax, edge_color="#CC79A7", width=2.5)
    for path, color, style, label in paths:
        edges = list(zip(path[:-1], path[1:]))
        nx.draw_networkx_edges(g, pos, edgelist=edges, ax=ax, edge_color=color, width=3.5,
                               style=style, label=label)
    for n in g.nodes:
        x, y = pos[n]
        ax.text(x, y - 0.045, textwrap.fill(n, 16), fontsize=5.5, ha="center", va="top",
                alpha=1.0 if n in allowed else 0.35)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def clearance_legend(ax, extra=()):
    handles = [plt.Line2D([], [], marker="o", ls="", color=CLEARANCE_COLORS[c],
                          label=str(c) + " " + CLEARANCE_NAMES[c]) for c in range(4)]
    handles += list(extra)
    ax.legend(handles=handles, fontsize=7, loc="lower left", framealpha=0.9)


def figure_org(g):
    # seed 28 just because it spreads the nodes out nicely
    # https://networkx.org/documentation/stable/reference/generated/networkx.drawing.layout.spring_layout.html
    pos = nx.spring_layout(g, seed=28, k=0.5, iterations=300)
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    astar_line = plt.Line2D([], [], color="#0072B2", lw=3, label="A* optimal path")
    rrt_line = plt.Line2D([], [], color="#D55E00", lw=3, ls="--", label="RRT path (seed 0)")
    for ax, clearance in zip(axes.flat, [3, 2, 1, 0]):
        best = astar(g, CANONICAL_START, CANONICAL_GOAL, clearance)
        tree = rrt(g, CANONICAL_START, CANONICAL_GOAL, clearance, random_seed=0)
        paths = []
        title = "Clearance " + str(clearance) + " (" + CLEARANCE_NAMES[clearance] + "): "
        if best["found"]:
            paths.append((best["path"], "#0072B2", "solid", "A*"))
            title += "A* length " + str(best["cost"])
        else:
            title += "no authorized path"
        if tree["found"]:
            paths.append((tree["path"], "#D55E00", "dashed", "RRT"))
            title += ", RRT length " + str(tree["cost"])
        draw_org(ax, g, pos, clearance, title, paths)
        clearance_legend(ax, [astar_line, rrt_line])
    fig.suptitle("'" + CANONICAL_START + "' to '" + CANONICAL_GOAL + "' at each clearance level\n"
                 "(faded nodes are not visible to the user)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "org_graph_paths.png"), dpi=150)
    plt.close(fig)

    # show the tree where RRT's path is worst, to show it isn't always the shortest
    best_ratio = -1
    for c in range(4):
        result = rrt(g, CANONICAL_START, CANONICAL_GOAL, c, random_seed=0)
        if result["found"] and result["cost"] > 0:
            ratio = result["cost"] / astar(g, CANONICAL_START, CANONICAL_GOAL, c)["cost"]
            if ratio > best_ratio:
                best_ratio, clearance, tree = ratio, c, result
    fig, ax = plt.subplots(figsize=(11, 9))
    tree_line = plt.Line2D([], [], color="#CC79A7", lw=2.5, label="RRT tree edge")
    path_line = plt.Line2D([], [], color="#D55E00", lw=3, ls="--", label="returned path")
    draw_org(ax, g, pos, clearance, "RRT tree (seed 0) at clearance " + str(clearance) + ": "
             + str(tree["tree_size"]) + " tree nodes after " + str(tree["iterations"])
             + " iterations,\npath length " + str(tree["cost"]) + " (A* optimal: "
             + str(astar(g, CANONICAL_START, CANONICAL_GOAL, clearance)["cost"]) + ")",
             paths=[(tree["path"], "#D55E00", "dashed", "path")], tree=tree["parents"])
    clearance_legend(ax, [tree_line, path_line])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "rrt_tree_example.png"), dpi=150)
    plt.close(fig)


def grouped_bars(ax, groups, series, values, ylabel, title, log_scale):
    # bar chart with one cluster of bars per group
    width = 0.8 / len(series)
    for i, name in enumerate(series):
        xs = [g + i * width for g in range(len(groups))]
        ax.bar(xs, [values[(grp, name)] for grp in groups], width, label=name, color=ALGO_COLORS[name])
    ax.set_xticks([g + 0.4 - width / 2 for g in range(len(groups))])
    ax.set_xticklabels(groups)
    if log_scale:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)


def figure_structure(rows, summary):
    by_structure = {row["structure"]: row for row in summary if row["clearance"] == "all"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    values = {}
    for s in STRUCTURES:
        row = by_structure[s]
        values[(s, "A* (h=0)")] = number(row["astar_h0_median_runtime_s_reachable"]) * 1000
        values[(s, "A* (landmark)")] = number(row["astar_landmark_median_runtime_s_reachable"]) * 1000
        values[(s, "A* (landmark) + preprocessing")] = number(
            row["astar_landmark_median_runtime_plus_preprocessing_s_reachable"]) * 1000
        values[(s, "RRT")] = number(row["rrt_median_runtime_s_reachable"]) * 1000
    series = ["A* (h=0)", "A* (landmark)", "A* (landmark) + preprocessing", "RRT"]
    grouped_bars(ax, STRUCTURES, series, values, "median runtime per query (ms, log scale)",
                 "Runtime per query (100 nodes, reachable queries only, all clearances)\n"
                 "\"+ preprocessing\" = landmark setup charged to a single query", log_scale=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "runtime_comparison.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    values = {}
    for s in STRUCTURES:
        row = by_structure[s]
        values[(s, "A* (h=0)")] = number(row["astar_h0_median_expanded_reachable"])
        values[(s, "A* (landmark)")] = number(row["astar_landmark_median_expanded_reachable"])
        values[(s, "RRT tree size")] = number(row["rrt_median_tree_size_reachable"])
        values[(s, "RRT BFS visits")] = number(row["rrt_median_bfs_visits_reachable"])
    grouped_bars(ax, STRUCTURES, ["A* (h=0)", "A* (landmark)", "RRT tree size", "RRT BFS visits"], values,
                 "median count (log scale)",
                 "Search effort per query (different measures!, reachable queries only):\n"
                 "A* nodes expanded, RRT final tree size, RRT nodes visited by nearest-node BFS", log_scale=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "effort_comparison.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = []
    labels = []
    for s in STRUCTURES:
        ratios = [r["ratio"] for r in select(rows, structure=s, algorithm="rrt", found=True) if r["ratio"] != ""]
        data.append(ratios)
        labels.append(s + "\n(n=" + str(len(ratios)) + " successful trials)")
    ax.boxplot(data, tick_labels=labels, medianprops={"color": "#D55E00", "linewidth": 2})
    ax.axhline(1.0, color="#0072B2", ls="--", lw=1, label="optimal (A*)")
    ax.set_ylabel("RRT path length / optimal length")
    ax.set_title("How much longer are RRT's paths? (100 nodes, all clearances,\n"
                 "successful trials on reachable queries)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "path_length_ratio.png"), dpi=150)
    plt.close(fig)


def figure_clearance(org_summary, structure_summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    lines = [("org graph (8 example queries)", org_summary, "#000000", "o")]
    markers = {"sparse": "s", "dense": "^", "community": "D"}
    colors = {"sparse": "#E69F00", "dense": "#009E73", "community": "#CC79A7"}
    for s in STRUCTURES:
        rows = [r for r in structure_summary if r["structure"] == s and r["clearance"] != "all"]
        lines.append((s + " (100 nodes)", rows, colors[s], markers[s]))
    for label, rows, color, marker in lines:
        rows = sorted(rows, key=lambda r: r["clearance"])
        xs = [r["clearance"] for r in rows]
        axes[0].plot(xs, [number(r["reachable_fraction"]) for r in rows], marker=marker, color=color, label=label)
        points = [(r["clearance"], r["mean_optimal_length_reachable"]) for r in rows
                  if r["mean_optimal_length_reachable"] != ""]
        axes[1].plot([p[0] for p in points], [p[1] for p in points], marker=marker, color=color, label=label)
    for ax in axes:
        ax.set_xticks(range(4))
        ax.set_xticklabels([str(c) + "\n" + CLEARANCE_NAMES[c] for c in range(4)])
        ax.set_xlabel("user clearance")
    axes[0].set_ylabel("fraction of all queries with an authorized path")
    axes[0].set_title("Reachability vs. clearance")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("mean optimal path length (hops)")
    axes[1].set_title("Optimal path length (reachable queries only)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "clearance_effects.png"), dpi=150)
    plt.close(fig)


def figure_rrt_parameters(summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    rates = sorted(set(r["goal_sample_rate"] for r in summary))
    colors = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00"]
    for rate, color in zip(rates, colors):
        rows = sorted([r for r in summary if r["goal_sample_rate"] == rate], key=lambda r: r["max_iterations"])
        ax.plot([r["max_iterations"] for r in rows], [number(r["rrt_success_rate_reachable"]) for r in rows],
                marker="o", color=color, label="goal_sample_rate = " + str(rate))
    ax.set_xscale("log")
    ax.set_xticks([100, 300, 1000])
    ax.set_xticklabels(["100", "300", "1000"])
    ax.set_xlabel("max_iterations (log scale)")
    ax.set_ylabel("RRT success rate (reachable queries)")
    ax.set_title("Success vs. iteration budget\n(" + str(NUM_TRIALS) + " seeds per query; lines can overlap)")
    ax.legend(fontsize=8)

    # right side: how goal bias changes RRT's work and path quality
    rows = sorted([r for r in summary if r["max_iterations"] == 1000], key=lambda r: r["goal_sample_rate"])
    ax = axes[1]
    ax.plot(rates, [number(r["rrt_median_iterations_reachable"]) for r in rows], marker="o", color="#0072B2",
            label="median iterations")
    ax.set_xlabel("goal_sample_rate")
    ax.set_ylabel("median iterations", color="#0072B2")
    ratio_ax = ax.twinx()
    ratio_ax.plot(rates, [number(r["rrt_mean_ratio_successes"]) for r in rows], marker="s", color="#D55E00",
                  label="mean path ratio")
    ratio_ax.set_ylabel("mean RRT / optimal path length (successful runs)", color="#D55E00")
    ax.set_title("Effect of goal bias (max_iterations = 1000)")
    fig.suptitle("RRT parameters on 100-node community graphs, clearance 3")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "rrt_success_rate.png"), dpi=150)
    plt.close(fig)


def figure_scaling(summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    styles = {3: "solid", 1: "dashed"}
    for clearance in [3, 1]:
        rows = sorted([r for r in summary if r["clearance"] == clearance], key=lambda r: r["num_nodes"])
        sizes = [r["num_nodes"] for r in rows]
        suffix = " (clearance " + str(clearance) + ")"
        for key, name in [("astar_h0_median_runtime_s_reachable", "A* (h=0)"),
                          ("astar_landmark_median_runtime_s_reachable", "A* (landmark)"),
                          ("astar_landmark_median_runtime_plus_preprocessing_s_reachable",
                           "A* (landmark) + preprocessing"),
                          ("rrt_median_runtime_s_reachable", "RRT")]:
            axes[0].plot(sizes, [number(r[key]) * 1000 for r in rows], marker="o", ls=styles[clearance],
                         color=ALGO_COLORS[name], label=name + suffix)
        for key, name in [("astar_h0_median_expanded_reachable", "A* (h=0)"),
                          ("astar_landmark_median_expanded_reachable", "A* (landmark)"),
                          ("rrt_median_tree_size_reachable", "RRT tree size"),
                          ("rrt_median_bfs_visits_reachable", "RRT BFS visits")]:
            axes[1].plot(sizes, [number(r[key]) for r in rows], marker="o", ls=styles[clearance],
                         color=ALGO_COLORS[name], label=name + suffix)
    axes[0].set_ylabel("median runtime per query (ms, log scale)")
    axes[0].set_title("Runtime vs. graph size (community graphs, reachable queries)")
    axes[1].set_ylabel("median count (log scale)")
    axes[1].set_title("Effort vs. graph size (different measures, reachable queries)")
    for ax in axes:
        ax.set_xlabel("number of nodes")
        ax.set_yscale("log")
        ax.set_xticks([50, 100, 250])
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "scaling.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    t0 = time.perf_counter()
    print("Experiments 1-2: org graph")
    g, org_rows, org_summary = experiment_org()
    print("Experiment 3: graph structure")
    structure_rows, structure_summary = experiment_structure()
    print("Experiment 4: graph size")
    size_summary = experiment_size()
    print("Experiment 5: RRT parameters")
    parameter_summary = experiment_rrt_parameters()
    print("Drawing figures")
    figure_org(g)
    figure_structure(structure_rows, structure_summary)
    figure_clearance(org_summary, structure_summary)
    figure_rrt_parameters(parameter_summary)
    figure_scaling(size_summary)
    print("Done in %.1f seconds" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
