# A* vs. Beam Search for Cost-Constrained Organizational Knowledge Acquisition

CS152 (Artificial Intelligence) final project. An agent gets a task, such as "I'm preparing the
Dispatch 3.0 launch, what should I know?", and has to collect a set of company documents that
together cover every kind of information the task needs. It may only use documents the user is
cleared to see, and it tries to use as few tokens of context as possible. **A\*** and **beam search**
are both implemented from scratch and compared on the same problems.

The company (Kestrel Route Systems) and all of its data are synthetic: the documents, which topics they
cover and their token counts are made-up metadata, not real documents.

## How it works

1. **Discovery (the graph).** The knowledge base is a graph of departments, employees, projects,
   decisions, documents and topics, connected by relationships such as `authored_by`, `produced_by`,
   `depends_on`, `supports` and `references`. Starting from the entity the task is about, a
   breadth-first search follows relationships, in either direction, for up to 2 hops.
   - Graph hops measure how far discovery looks. They are not the search cost.
   - It only steps on entities the user is cleared to see, so restricted projects and documents block
     whole routes, not just themselves. A document can be unreachable at a clearance level without
     being restricted itself, if every route to it goes through something that is.
   - 2 hops is a design choice, not a tuned value: the company is small and well connected, so more
     hops reach most of it. Some experiments use 3 hops on the bigger companies.
   - It never walks through topic nodes, since those would link every document on a topic to every other.
   - The documents it reaches are the candidates (`candidates.py`).
2. **Selection (the search).** Each candidate that is current (not superseded or outdated) and covers
   at least one requirement becomes an action. A\* or beam search then picks the cheapest combination
   (`search.py`).

## Search problem

This search space is separate from the organizational graph: its states are sets of covered
requirements, not graph nodes.

- **State:** the set of requirements covered so far.
  - Two packages that cover the same requirements have the same options left and the same costs from
    there on, so only the cheaper one is kept. This holds because each document's cost and coverage are
    fixed and don't depend on which other documents were picked or in what order.
  - A\* keeps the cheapest known route per coverage set; beam search deduplicates within each depth.
  - A\* reconstructs documents from parent pointers; beam search keeps the selected document list.
- **Initial state:** nothing covered. **Goal:** every requirement of the task covered.
- **Actions:** add an accessible candidate document that covers at least one requirement not covered yet.
  - So a document can't be picked twice.
  - A document that adds nothing new is never picked.
  - Limiting actions this way never removes the cheapest answer, because costs are positive.
- **Cost:** the document's token count. Path cost is the package's total tokens.
- **Optional token budget:** packages over the budget are not allowed.
- **Reachable goal:** if no eligible document covers some requirement, the original task can't be
  completed. The search then aims for the **reachable goal** (the requirements some document does cover),
  returns a package for that, and reports the task as not complete (`status = "reachable_part_only"`).
  A\* finds the cheapest such package; beam search may return a more expensive one.
- **Budget:** the search always tries to cover the whole reachable goal. It does not look for the best
  partial package that fits a budget (that would be a different problem, maximum coverage). If no
  complete package fits, it returns an empty package.
- **Result status:** `complete`, `reachable_part_only`, `nothing_fits_budget` (A\* checked every option)
  or `beam_found_nothing` (beam search may have thrown a valid package away, so this does not prove
  none exists). The requirements no document covers are also listed in `unreachable`, since that can
  happen together with a budget failure.
- **Clearance:** 1 General, 2 Internal, 3 Confidential, 4 Restricted. A user sees an entity if their
  clearance is at least the entity's.

This is weighted set cover, which is NP-hard (Karp, 1972). With R requirements there are at most
2^R states, however many documents or graph nodes there are.

## Algorithms

- **A\*:** priority queue on f = g + h, where g is the tokens used so far.
  - h(n) = the largest, over the requirements still missing from the reachable goal, of the cheapest
    document covering that requirement.
  - h is **admissible**: any way to reach the goal must include some document covering that requirement.
    Taking the max rather than the sum matters, because one document can cover several requirements.
  - h is **consistent**: adding document d either covers requirement r, so r's cheapest document
    costs at most cost(d), or leaves r for h(next). Either way h(n) ≤ cost(d) + h(next).
  - Because h is consistent, a state already has its cheapest g when it's first popped, so closed
    states never need reopening.
  - **Complete and optimal:** the state space is finite and costs are positive, so A\* finds a package
    whenever one exists, and it's the cheapest one for the reachable goal using the eligible candidates
    and within the budget. It is not necessarily the cheapest in the whole company, since discovery
    only finds documents within the hop limit and the user's clearance.
  - Budget pruning drops a state when g + h is over the budget. Since h never overestimates, nothing
    that fits the budget is lost.
  - `heuristic_kind="zero"` gives uniform-cost search, used as a baseline.
- **Beam search:** the same states, successors, costs and f as A\*.
  - At each depth (number of documents) it keeps only the best k states and throws the rest away.
  - It remembers the cheapest complete package seen at any depth and keeps going, because the first
    one found is not always the cheapest (a 3-document package can be cheaper than a 2-document one).
  - It drops states whose f is already at least the best complete package. h never overestimates,
    so nothing cheaper can come from them. This only saves work; it doesn't change what beam search keeps.
  - It is **not optimal**, even when it finds a package: the cheapest package may come from a state it threw away.
  - Without a budget it always finds a complete package for the reachable goal. Every state can still be
    finished by adding more documents, so the beam never empties before reaching it. That's a property of
    this problem, not of beam search in general.
  - With a budget it can fail even when A\* finds a package.
- **Statistics,** the same definitions for both algorithms:
  - generated = successors produced by `get_successors`
  - expanded = states whose successors were generated
  - peak frontier size = for A\*, the most heap entries (including old duplicate entries); for beam
    search, the most states in one level before cutting it to k. Neither is the program's total memory.
- **Complexity,** with C eligible candidates, R requirements and beam width k:
  - The organizational graph (nodes and edges) only matters for discovery, which is a BFS: O(V + E).
  - A\* expands at most 2^R states. Each expansion makes up to C successors, each costing O(R) for the
    set union and h, plus O(log Q) to push onto a heap with Q entries. It stores g and parent for each
    state reached, plus the heap.
  - Beam search runs at most R levels, since every step covers at least one new requirement. Each level
    expands at most k states, so at most k·R expansions and k·R·C successors. Per level it also holds the
    next-level dictionary (up to k·C states) and sorts it.
- **Runtime** in the experiments is only the search itself. Discovery and building the problem are not included.

## Data

`company_data.py` defines the synthetic company:
- 8 departments, 19 employees, 12 projects, 13 decisions, 60 documents, 14 topics
- 8 benchmark tasks; 126 nodes and 534 recorded relationships (378 organizational, 156 topic links)

`build_dataset.py` turns it into:
- `data/company_base.json`
- larger versions (`company_100/150/200.json`) that add more projects of the same kinds (105, 152 and 203 actual documents, respectively)
- brute-force ground truth for every task and clearance level (`ground_truth_*.json`)
- a validation and summary report (`dataset_report.txt`)

The JSON files are already committed. Rebuild them with:

```bash
python build_dataset.py
```

## Setup

Requires Python 3.9+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Interactive command-line prototype:

```bash
python main.py
```

You choose:
- your clearance first, so restricted starting points aren't shown to you
- a task, or your own topics
- the starting entity
- A\* or beam search, the beam width and an optional token budget

A second mode runs one task at every clearance level and compares both algorithms. That's a
demonstration for the project, not something a real user could do.

It shows the chosen documents, what each covers, the relationship route that found it, the total
tokens, which requirements are covered or missing, and the search statistics. Use `python main.py 150`
for the bigger company.

Tests:

```bash
pytest -q
```

Experiments (writes `results/data/*.csv` and `results/figures/*.png`):

```bash
python experiments.py
```


## Experiments

Every algorithm runs on exactly the same candidates, costs and budget for each instance:
- A\* with h = 0
- A\*
- beam search with k = 1, 3, 5 and 10

Runtimes are the median of 5 repeats, in seconds, and only time the search (not discovery or
building the problem). They are microseconds to milliseconds and depend on the machine, so states
expanded is the more reliable effort measure.

- **A. Size:** the same 40 tasks on the 60, 105, 152 and 203-document companies. The tasks are picked
  once from the base company, which is part of every bigger version. The number of documents in the
  company is not the number of eligible candidates for a task; both are in the CSV.
- **B. Number of requirements:** each of 40 tasks gets 8 requirements in a random order, and the 2, 4
  and 6 versions use the first 2, 4 and 6 of them, so the smaller tasks are parts of the bigger ones.
- **C. Clearance 1–4:** the 8 benchmark tasks, plus 40 random tasks, each run at every level.
- **D. Beam width:** k = 1, 3, 5 and 10 on the 203-document company.
- **E. Redundancy:** synthetic changes to which topics documents cover (not changes to real contents):
  - single-topic documents
  - the original data
  - documents get one extra topic from another document in the same project
  The `covers` relationships are rebuilt to match.
- **F. Token budget:** budget = optimal cost × 100, 105, 110, 125 or 150%, rounded down to whole
  tokens. The optimal cost is worked out with no budget. Only feasible tasks are used.

Random tasks use fixed seeds and starts that everyone can see.

What the summary columns are out of:
- `feasible_tasks`: tasks where the whole original task can be done at that clearance (no budget).
- `success_rate`, `optimal_rate`: out of the feasible tasks.
- `mean_cost_ratio`, `max_cost_ratio`: out of the runs that found a complete package (cost ÷ A\*'s optimum).
- `median_..._all`: over every task. `median_..._feasible`: only feasible tasks, so effort isn't mixed up
  with tasks that can't be done.
- A failed run has cost 0 in the raw CSV. That isn't a package, and it's never counted as a success.
- `status` in the raw CSV says what happened to each run (see above).

## Tests

- A\* (both heuristics) against brute-force enumeration of every document combination, on random small
  problems. When the original task can't be done, against the brute-force cheapest package for the
  reachable goal.
- The heuristic is admissible and consistent, checked on every state of small problems.
- Beam search keeps at most k states per level, every package is valid (no repeats, each document adds
  something new, within budget, complete), and hand-made examples where it is worse than A\* or fails
  under a budget.
- Discovery never returns restricted documents, every route uses real relationships, and higher
  clearance never finds fewer documents.
- A\* matches the brute-force answer key for every benchmark task and clearance on all four companies.
  The answer key checks document selection on its own, but it uses the same discovery code.
- The datasets are valid, reproducible, and the bigger ones contain the base company.

## Interpretation and limitations

- The task topics are predefined metadata, not inferred from free text; the costs are synthetic token
  estimates of context use, not retrieval latency.
- Discovery uses a directed NetworkX graph but follows edges in either direction, excluding topic nodes.
  The default depth is two hops; some experiments use three. A\* is optimal only over the resulting
  eligible candidates, not necessarily over all documents in the company.
- Search timings exclude graph discovery and problem construction. Peak frontier counts are not total
  memory use; the beam-search metric includes the temporary deduplicated next level.
- Authorization is a simulated clearance model, not a production security boundary. The CLI asks for
  clearance before showing starting points, but the user chooses their own clearance.
- The dataset is synthetic; coverage and relevance are defined by the annotated topics. Results do not
  establish real-world answer quality.
- Beam search can return more expensive packages, and can fail under a tight budget.
- Under a budget, the search returns nothing rather than the best partial package.
- Some experiment groups are small (for example only 11–14 of the 40 tasks in A are feasible).

## Files

| File | Contents |
|---|---|
| `access.py` | Clearance levels and the access rule |
| `graph.py` | Loads a dataset into a NetworkX graph |
| `candidates.py` | Discovery: BFS from the start entity, and turning documents into actions |
| `search.py` | The problem definition, the heuristic, A\* and beam search |
| `main.py` | Command-line prototype |
| `experiments.py` | Experiments A–F and the figures |
| `company_data.py` | The fictional company and templates for the larger versions |
| `build_dataset.py` | Builds `data/`: relationships, larger versions, ground truth, validation |
| `test_search.py`, `test_dataset.py` | Tests, including A\* against brute force and ground truth |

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
