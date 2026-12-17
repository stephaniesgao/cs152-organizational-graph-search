# Organizational Knowledge Acquisition Under Resource and Access Constraints

CS152 (Artificial Intelligence) final project. An agent gets a task, such as "I'm preparing the
Dispatch 3.0 launch, what should I know?", and has to collect a set of company documents that
together cover every kind of information the task needs. It may only use documents the user is
cleared to see, and it tries to use as few tokens of context as possible.

The project has two parts:

- **Core investigation** (`core/`, `experiments.py`, `visualizations.py`, `tests/`): the search problem, **A\*** and
  **beam search** implemented from scratch, and controlled experiments comparing them under access
  (clearance) and resource (token budget) constraints. Beam search is the algorithmic extension beyond
  the course material.
- **Practical extension** (`practical_extension/`): an interactive command-line system showing how the
  same search could help people in a company find what they need. It imports the core package and
  adds no search logic of its own. It is an extra on top of the core investigation, not part of it.

The company (Kestrel Route Systems) and all of its data are synthetic: the documents, which topics they
cover and their token counts are modeled metadata, not real documents.

## Repository map

```
core/                       core investigation: the algorithms and the constraints
  graph.py                  loads a dataset into a NetworkX graph
  access.py                 access constraint: clearance levels and the access rule
  candidates.py             BFS discovery from the start entity (respects clearance), documents -> actions
  search.py                 search problem, heuristic, A* and beam search, token-budget constraint
experiments.py              experiments A-F: writes the measurements to results/data/*.csv
visualizations.py           figures from the saved CSVs: results/figures/*.png (300 dpi) and *.pdf
tests/
  test_search.py            correctness: A* vs brute force, heuristic, beam search, discovery, ground truth
  test_dataset.py           dataset validity and reproducibility
company_data.py             the synthetic company and templates for the larger versions
build_dataset.py            builds data/: relationships, larger versions, ground truth, validation
data/                       the generated datasets and ground truth (committed)
results/                    saved experiment CSVs and figures (committed)
practical_extension/
  main.py                   interactive command-line system (uses core/ only)
```

Where to look:
- **A\* and beam search:** `astar()` and `beam_search()` in `core/search.py`, with `make_problem()`,
  `get_successors()` and `heuristic()` shared by both.
- **Access constraint:** `can_access()` in `core/access.py`, applied during discovery in
  `discover_documents()` in `core/candidates.py`.
- **Resource constraint:** the `budget` argument of `make_problem()`, used for pruning in `astar()` and
  `beam_search()`.

## Running

Requires Python 3.9+. Run every command from the project folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

Core investigation (doesn't use the practical extension):

```bash
pytest -q
```

```bash
python experiments.py
```

`experiments.py` overwrites `results/data/*.csv`. To keep the saved results,
run it on a copy of the project folder.

Redraw the seven figures from the saved summary CSVs, without rerunning any experiment:

```bash
python visualizations.py
```

This overwrites the PNG and PDF files in `results/figures/` (the plotted values come out the same).

Rebuild the datasets in `data/` (overwrites them; the output is the same every time):

```bash
python build_dataset.py
```

Practical extension:

```bash
python -m practical_extension.main
```

Add `100`, `150` or `200` at the end to use the bigger companies.

## Core investigation

### How it works

1. **Discovery (the organizational graph).** Nodes are departments, employees, projects, decisions,
   documents and topics; edges are relationships such as `authored_by`, `produced_by`, `depends_on`,
   `supports` and `references`. Starting from the entity the task is about, a breadth-first search
   follows relationships in either direction for up to 2 hops (`core/candidates.py`).
   - It only steps on entities the user is cleared to see, so restricted entities block whole routes.
     A document can be unreachable without being restricted itself.
   - It never walks through topic nodes, since those would link every document on a topic to every other.
   - Hops measure how far discovery looks, not search cost. 2 hops is a design choice for a small,
     well-connected company; some experiments use 3 on the bigger companies.
2. **Selection (the search).** Each discovered document that isn't marked outdated or superseded and
   covers at least one requirement is **eligible** and becomes an action. A\* or beam search then picks
   a combination (`core/search.py`).

### Search problem

The search space is separate from the graph: its states are sets of covered requirements, not graph nodes.

- **State:** the set of requirements covered so far. Two packages covering the same requirements have the
  same options left and the same costs from there on (each document's cost and coverage are fixed), so only
  the cheaper one needs keeping. With R requirements there are at most 2^R states.
- **Initial state:** nothing covered. **Goal:** every requirement of the task covered.
- **Actions:** add an eligible document that covers at least one requirement not covered yet. So nothing is
  picked twice, and since costs are positive, leaving out documents that add nothing never loses the
  cheapest package.
- **Cost:** the document's token count; path cost is the package's total tokens.
- **Reachable goal:** if no eligible document covers some requirement, the task can't be completed. The search
  then aims for the requirements that can be covered and reports the task as not complete.
- **Budget (optional):** packages over the budget aren't allowed. The search always tries to cover the whole
  reachable goal (it doesn't look for the best partial package, which would be maximum coverage), and
  returns an empty package if nothing fits.
- **Result status:** `complete`, `reachable_part_only`, `nothing_fits_budget` (A\* only prunes states that
  can't fit, so no package fits) or `beam_found_nothing` (beam search may have discarded a valid package).
  Uncoverable requirements are listed separately in `unreachable`, since that can combine with a budget failure.
- **Clearance:** 1 General, 2 Internal, 3 Confidential, 4 Restricted. A user sees an entity if their
  clearance is at least the entity's.

This is weighted set cover, which is NP-hard (Karp, 1972).

### Algorithms

**A\*** uses a priority queue on f = g + h, where g is the tokens used so far.
- h(n) = the largest, over the requirements still missing from the reachable goal, of the cheapest document
  covering that requirement. `heuristic_kind="zero"` gives uniform-cost search as a baseline.
- **Admissible:** any way to finish must include a document covering that requirement. Max rather than sum,
  because one document can cover several requirements.
- **Consistent:** adding document d either covers the requirement r that set h, so cost(d) ≥ h(n), or leaves
  r missing, so h(next) ≥ h(n). Either way h(n) ≤ cost(d) + h(next). So a state has its cheapest g when it's
  first popped, and closed states never need reopening.
- **Complete and optimal:** the state space is finite and costs are positive, so A\* finds the cheapest package
  for the reachable goal whenever one exists. That's the cheapest among the eligible candidates within the
  budget, not necessarily in the whole company.
- Budget pruning drops a state when g + h is over the budget; since h never overestimates, nothing that
  fits is lost.

**Beam search** uses the same states, successors, costs and f.
- At each depth (number of documents) it keeps only the best k states, ranked by f, then g, then document
  names so results are deterministic.
- It keeps the cheapest complete package seen at any depth and carries on, because the first one found isn't
  always the cheapest (3 cheap documents can cost less than 2 expensive ones). States with f at least that
  package's cost are dropped, which is safe since h never overestimates.
- **Not optimal**, even when it finds a package.
- Without a budget it always finds a complete package for the reachable goal, because every state can still
  be finished. That's a property of this problem, not of beam search in general. With a budget it can fail
  even when A\* succeeds.

**Statistics** (same definitions for both): generated = successors produced by `get_successors`; expanded =
states whose successors were generated; peak frontier size = most heap entries for A\* (old duplicates
included), most states in one level before the cut for beam search. Neither is total memory.

**Complexity,** with C eligible candidates, R requirements and beam width k:
- Discovery is a BFS over the organizational graph: O(V + E).
- A\* expands at most 2^R states; each makes up to C successors at O(R) each for the set union and h, plus
  O(log Q) to push onto a heap of Q entries. It stores g and a parent for each state reached.
- Beam search runs at most R levels (each step covers something new), expanding at most k states per level:
  at most k·R·C successors. Each level also holds and sorts a next-level dictionary of up to k·C states.

### Data

`company_data.py` defines the synthetic company: 8 departments, 19 employees, 12 projects, 13 decisions,
60 documents, 14 topics and 8 benchmark tasks; 126 nodes and 534 relationships (378 organizational,
156 topic links).

`build_dataset.py` turns it into:
- `data/company_base.json`, plus larger versions `company_100/150/200.json` that add more projects of the
  same kinds (105, 152 and 203 documents)
- `ground_truth_*.json`: for every task and clearance, the eligible documents, any missing requirements, and
  the optimal cost and documents, found by enumerating minimal covers (independent of A\* and beam search,
  but using the same discovery code)
- `dataset_report.txt`: validation results and a summary

The files are committed. Rebuild them with `python build_dataset.py`.

### Experiments

Every algorithm (A\* with h = 0, A\*, beam search with k = 1, 3, 5, 10) runs on exactly the same candidates,
costs and budget. Runtimes are the median of 5 repeats and only time the search, not discovery or building
the problem; they depend on the machine, so states expanded is the more reliable effort measure. Random tasks
use fixed seeds and starts that everyone can see.

- **A. Size:** the same 40 tasks on the 60, 105, 152 and 203-document companies (tasks are picked from the base
  company, which is part of every bigger version).
- **B. Number of requirements:** 40 tasks with 8 requirements in random order; the 2, 4 and 6 versions use the
  first 2, 4 and 6, so smaller tasks are parts of bigger ones.
- **C. Clearance 1–4:** the 8 benchmark tasks, plus 40 random tasks, each at every level.
- **D. Beam width:** k = 1, 3, 5 and 10 on the 203-document company.
- **E. Redundancy:** synthetic changes to which topics documents cover: single-topic documents, the original
  data, and documents with one extra topic from another document in the same project (`covers` links rebuilt).
- **F. Token budget:** optimal cost (worked out without a budget) × 100, 105, 110, 125 or 150%, rounded down
  to whole tokens. Feasible tasks only.

Summary columns:
- `feasible_tasks`: the whole task can be done at that clearance, with no budget.
- `success_rate`, `optimal_rate`: out of the feasible tasks.
- `mean_cost_ratio`, `max_cost_ratio`: cost ÷ A\*'s optimum, over runs that found a complete package.
- `median_..._all` covers every task, `median_..._feasible` only feasible ones.
- In the raw CSVs, a failed run has cost 0 (not a package, never counted as a success), and `status` says
  what happened.

### Tests

- A\* (both heuristics) against brute force over every document subset on small random problems, including
  ones where only the reachable goal can be covered.
- The heuristic is admissible and consistent on every state of small problems.
- Beam search keeps at most k states per level and returns valid packages (no repeats, each document adds
  something new, within budget), plus small fixed examples where it's worse than A\* or fails under a budget.
- Discovery never returns restricted documents, routes use real relationships, and more clearance never
  finds fewer documents.
- A\* matches the ground truth for every benchmark task and clearance on all four companies.
- The datasets are valid, reproducible, and the bigger ones contain the base company.

## Practical extension

`practical_extension/main.py` is an interactive command-line system built on the core package: it calls
`discover_documents()`, `make_problem()`, `astar()` and `beam_search()` and only handles menus and
output. Run it with `python -m practical_extension.main`.

Everything is picked from numbered menus. Enter accepts the default shown in brackets, and 0 goes back
to the main menu during setup.

1. **Find documents for a task** walks through four steps: (1) your clearance, (2) a benchmark task or
   your own topics, (3) a starting point, either the suggested one or one picked by type from the entities
   you're allowed to see, and (4) A\* or beam search (with a beam width) and an optional token budget.
   The results screen shows the outcome, tokens used against the budget, each recommended document with
   the information it provides and its discovery path (one relationship per line), and a search summary
   that says whether the result is the lowest-cost package among the eligible documents (A\*) or only a
   valid one (beam search). Incomplete results separate information no eligible document covers from
   requirements that didn't fit the budget. Afterwards you can view detailed statistics (states expanded
   and generated, peak frontier size, search time), change the search settings, or return to the menu.
2. **Compare clearance levels** runs one task as if the user had each clearance level and shows A\* and
   beam search token costs side by side. This is a demonstration, not something a real user could do.

## Limitations

- Synthetic data: topics are predefined metadata and token counts estimate context use, not retrieval
  latency. Results say nothing about real-world answer quality.
- A\* is optimal only among the candidates discovery finds (start entity, clearance, hop limit).
- Authorization is a simulated clearance model, not a security boundary; the user picks their own clearance.
- Search timings leave out discovery and problem construction; peak frontier size is not total memory.
- Under a budget, both searches return nothing rather than the best partial package.
- Some experiment groups are small (for example only 11–14 of the 40 tasks in A are feasible).

## References

- Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics, 4*(2), 100–107.
- Lowerre, B. T. (1976). *The HARPY speech recognition system* (PhD thesis). Carnegie Mellon University. (beam search)
- Karp, R. M. (1972). Reducibility among combinatorial problems. In *Complexity of Computer Computations* (pp. 85–103). Plenum. (set cover is NP-hard)
- Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson. Chapters 3–4.
- Hagberg, A. A., Schult, D. A., & Swart, P. J. (2008). Exploring network structure, dynamics, and function using NetworkX. *Proceedings of the 7th Python in Science Conference*, 11–15.
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95.
- Python `heapq` documentation: https://docs.python.org/3/library/heapq.html
- pytest documentation: https://docs.pytest.org
- Okabe, M., & Ito, K. (2008). *Color Universal Design*. https://jfly.uni-koeln.de/color/ (figure colors)
