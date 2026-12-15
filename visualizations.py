# Figures for the experiments. Reads the summary CSVs that experiments.py saved in results/data
# (it doesn't rerun anything) and saves each figure to results/figures as a 300 dpi PNG and a PDF.
# run with: python visualizations.py

import csv  # https://docs.python.org/3/library/csv.html
import json
import os

import matplotlib

matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt  # https://matplotlib.org/stable/api/pyplot_summary.html
from matplotlib import ticker  # https://matplotlib.org/stable/api/ticker_api.html

ALGORITHMS = ["A* (h=0)", "A*", "beam k=1", "beam k=3", "beam k=5", "beam k=10"]
# A* in Okabe-Ito blue (https://jfly.uni-koeln.de/color/), the h=0 baseline in dark gray, and beam search
# in one orange hue that gets darker as the beam gets wider. markers and line styles tell them apart in gray
STYLES = {
    "A* (h=0)": {"color": "#555555", "marker": "s", "linestyle": "--"},
    "A*": {"color": "#0072B2", "marker": "o", "linestyle": "-"},
    "beam k=1": {"color": "#F28E2B", "marker": "^", "linestyle": ":"},
    "beam k=3": {"color": "#D55E00", "marker": "D", "linestyle": ":"},
    "beam k=5": {"color": "#A33B00", "marker": "v", "linestyle": ":"},
    "beam k=10": {"color": "#6B2500", "marker": "P", "linestyle": ":"},
}

# small fonts, since a 3-panel figure is shrunk to the width of an A4 page
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "lines.markersize": 5, "savefig.dpi": 300, "pdf.fonttype": 42,
})

# what each column shows: (panel heading, axis label, log scale?, multiply by)
# the heading says which kind of measurement it is, so effort, time, quality and completion don't get mixed up
COLUMNS = {
    "median_expanded_feasible": ("Search effort", "median states expanded\n(feasible tasks, log scale)", True, 1),
    "median_expanded_all": ("Search effort", "median states expanded\n(all tasks, log scale)", True, 1),
    "median_runtime_s_feasible": ("Search time", "median search time, ms\n(feasible tasks, log scale)", True, 1000),
    "mean_cost_ratio": ("Solution quality", "mean cost ÷ optimal cost\n(runs that found a package)", False, 1),
    "optimal_rate": ("Solution quality", "feasible tasks solved\noptimally (%)", False, 100),
    "success_rate": ("Task completion", "feasible tasks with a\ncomplete package (%)", False, 100),
}


def load_summary(name):
    # empty cells mean there was nothing to average (for example no feasible tasks)
    rows = []
    with open("results/data/" + name + "_summary.csv") as f:
        for row in csv.DictReader(f):
            for key in row:
                if key != "algorithm" and key != "variant":
                    row[key] = float(row[key]) if row[key] != "" else None
            rows.append(row)
    return rows


def document_counts():
    # real number of documents in each company, for the subtitles
    counts = {}
    for name in ["base", "100", "150", "200"]:
        with open("data/company_" + name + ".json") as f:
            counts[name] = len(json.load(f)["documents"])
    return counts


def setup_axis(ax, column):
    heading, label, log, _ = COLUMNS[column]
    ax.set_title(heading, loc="left", fontweight="bold")
    ax.set_ylabel(label)
    if log:
        # plain numbers (20, 50, 100) instead of 2 x 10^1, which is harder to read
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: "%g" % value))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    if column == "mean_cost_ratio":
        # 1.0 = the optimal cost, which A* always gets
        ax.axhline(1.0, color="#888888", linewidth=0.8, zorder=0)
    if COLUMNS[column][3] == 100:
        ax.set_ylim(-5, 105)


def draw_lines(ax, summary, x, order, column):
    # one line per algorithm. a missing value (empty CSV cell) is left out rather than drawn as 0
    scale = COLUMNS[column][3]
    for name in ALGORITHMS:
        xs = []
        ys = []
        for line in summary:
            if line["algorithm"] == name and line[column] is not None:
                xs.append(order.index(line[x]))
                ys.append(line[column] * scale)
        ax.plot(xs, ys, label=name, **STYLES[name])


def finish(fig, axes, title, subtitle, filename):
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=9.5, fontweight="bold")
    fig.text(0.01, 0.915, subtitle, ha="left", fontsize=7.5, color="#444444")
    handles, labels = axes[-1].get_legend_handles_labels()
    # one row for the legend, or two when the figure is too narrow for six entries
    columns = 6
    bottom = 0.08
    if len(axes) < 3:
        columns = 3
        bottom = 0.15
    fig.legend(handles, labels, loc="lower center", ncol=columns, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handlelength=2.6)
    fig.tight_layout(rect=(0, bottom, 1, 0.9))
    fig.subplots_adjust(top=0.76)
    fig.savefig("results/figures/" + filename + ".png")
    fig.savefig("results/figures/" + filename + ".pdf")
    plt.close(fig)


def plot(name, x, columns, x_label, labels, title, subtitle, filename):
    # one panel per measurement, x = the setting that changes. labels maps each setting to its tick label
    summary = load_summary(name)
    order = list(labels.keys())
    fig, axes = plt.subplots(1, len(columns), figsize=(2.35 * len(columns), 2.6))
    for ax, column in zip(axes, columns):
        draw_lines(ax, summary, x, order, column)
        setup_axis(ax, column)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(list(labels.values()))
        ax.set_xlabel(x_label)
    finish(fig, axes, title, subtitle, filename)


def plot_clearance(name, title, subtitle, filename):
    # the number of feasible tasks and eligible documents depend only on the task and the clearance,
    # not on the algorithm (every algorithm gets the same candidates), so they get one line each
    summary = load_summary(name)
    levels = [1.0, 2.0, 3.0, 4.0]
    one_line = []
    for line in summary:
        if line["algorithm"] == "A*":
            one_line.append(line)
    total_tasks = one_line[0]["tasks"]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.6))
    task_panels = [("feasible_tasks", "feasible tasks (of %d)" % total_tasks),
                   ("median_eligible_documents", "median eligible documents\n(all tasks)")]
    for ax, (column, label) in zip(axes[:2], task_panels):
        ax.plot(range(4), [line[column] for line in one_line], color="#222222", marker="o")
        ax.set_title("Problem size", loc="left", fontweight="bold")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    axes[0].set_ylim(0, total_tasks * 1.05)
    draw_lines(axes[2], summary, "clearance", levels, "median_expanded_all")
    setup_axis(axes[2], "median_expanded_all")
    for ax in axes:
        ax.set_xticks(range(4))
        ax.set_xticklabels(["1", "2", "3", "4"])
        ax.set_xlabel("user clearance level")
    finish(fig, axes, title, subtitle, filename)


def plot_width(subtitle):
    # a single setting, so one bar (or point) per algorithm instead of lines
    summary = load_summary("exp_d_width")
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.75))
    positions = range(len(ALGORITHMS))
    for ax, column in zip(axes, ["mean_cost_ratio", "optimal_rate", "median_expanded_feasible"]):
        for i in positions:
            for row in summary:
                if row["algorithm"] == ALGORITHMS[i]:
                    line = row
            style = STYLES[line["algorithm"]]
            value = line[column] * COLUMNS[column][3]
            if column == "mean_cost_ratio":
                # points, since a ratio axis starting at 1 would make bar lengths meaningless
                ax.plot(i, value, color=style["color"], marker=style["marker"], markersize=6,
                        linestyle="none", label=line["algorithm"])
            else:
                ax.bar(i, value, width=0.7, color=style["color"], edgecolor="white", linewidth=1)
        setup_axis(ax, column)
        ax.set_xticks(list(positions))
        ax.set_xticklabels(["A*\n(h=0)", "A*", "k=1", "k=3", "k=5", "k=10"])
        ax.grid(axis="x", visible=False)
    axes[1].set_ylim(0, 105)  # bars start at 0
    axes[2].set_yscale("linear")
    axes[2].set_ylabel("median states expanded\n(feasible tasks)")
    axes[0].set_xlim(-0.6, len(ALGORITHMS) - 0.4)
    fig.suptitle("D. Beam width", x=0.01, y=0.995, ha="left", fontsize=9.5, fontweight="bold")
    fig.text(0.01, 0.915, subtitle, ha="left", fontsize=7.5, color="#444444")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.subplots_adjust(top=0.77)
    fig.savefig("results/figures/d_beam_width.png")
    fig.savefig("results/figures/d_beam_width.pdf")
    plt.close(fig)


def main():
    os.makedirs("results/figures", exist_ok=True)
    size = document_counts()
    effort = ["median_expanded_feasible", "median_runtime_s_feasible", "mean_cost_ratio"]

    sizes = {}
    for name in ["base", "100", "150", "200"]:
        sizes[float(size[name])] = str(size[name])
    plot("exp_a_size", "documents", effort, "documents in the company", sizes,
         "A. Knowledge base size", "Same 40 random tasks on each company · 5 requirements · clearance 3 · 2 hops",
         "a_size")

    plot("exp_b_requirements", "num_requirements", effort, "requirements per task",
         {2.0: "2", 4.0: "4", 6.0: "6", 8.0: "8"}, "B. Number of requirements",
         "Same 40 random tasks, nested requirement sets · %d-document company · clearance 4 · 3 hops" % size["150"],
         "b_requirements")

    plot_clearance("exp_c_clearance_benchmark", "C. Clearance: benchmark tasks",
                   "The 8 benchmark tasks at each level · %d-document base company · 2 hops · 1 General ... 4 Restricted" % size["base"],
                   "c_clearance_benchmark")
    plot_clearance("exp_c_clearance_random", "C. Clearance: random tasks",
                   "Same 40 random tasks at each level · %d-document company · 3 hops · 1 General ... 4 Restricted" % size["150"],
                   "c_clearance_random")

    plot_width("40 random tasks · 6 requirements · %d-document company · clearance 4 · 3 hops" % size["200"])

    plot("exp_e_redundancy", "variant", ["median_expanded_feasible", "mean_cost_ratio", "optimal_rate"],
         "topics per document",
         {"single": "1 topic", "original": "original", "overlapping": "+1 topic"},
         "E. Document redundancy", "Same 40 random tasks on synthetic coverage variants · 5 requirements · %d-document company · clearance 4 · 2 hops"
         % size["150"], "e_redundancy")

    plot("exp_f_budget", "budget_percent", ["success_rate", "median_expanded_feasible"],
         "budget (% of optimal cost)", {100.0: "100", 105.0: "105", 110.0: "110", 125.0: "125",
                                                  150.0: "150"},
         "F. Token budget", "Feasible random tasks · 6 requirements · %d-document company · clearance 4 · 3 hops"
         % size["150"], "f_budget")


if __name__ == "__main__":
    main()
