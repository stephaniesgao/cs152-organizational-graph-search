# A* vs. Beam Search for Cost-Constrained Organizational Knowledge Acquisition

CS152 (Artificial Intelligence) final project. An agent gets a task, such as "I'm preparing the
Dispatch 3.0 launch, what should I know?", and has to collect a set of company documents that
together cover every kind of information the task needs. It may only use documents the user is
cleared to see, and it tries to use as few tokens of context as possible. **A\*** and **beam search**
are both implemented from scratch and compared on the same problems.

The company (Kestrel Route Systems) and all of its data are fictional.

## How it works

1. **Discovery (the graph).** The knowledge base is a graph of departments, employees, projects,
   decisions, documents and topics, connected by relationships such as `authored_by`, `produced_by`,
   `depends_on`, `supports` and `references`. Starting from the entity the task is about, a
   breadth-first search follows relationships, in either direction, for up to 2 hops.
   - It only steps on entities the user is cleared to see, so restricted projects and documents block
     whole routes, not just themselves.
   - It never walks through topic nodes, since those would link every document on a topic to every other.
   - The documents it reaches are the candidates (`candidates.py`).
2. **Selection (the search).** Each candidate that is current (not superseded or outdated) and covers
   at least one requirement becomes an action. A\* or beam search then picks the cheapest combination
   (`search.py`).

## Search problem

- **State:** the set of requirements covered so far.
  - Two packages that cover the same requirements have the same options left, so only the cheaper one is kept.
  - The documents are recovered from parent pointers.
- **Initial state:** nothing covered. **Goal:** every requirement covered.
- **Actions:** add an accessible candidate document that covers at least one requirement not covered yet.
  - So a document can't be picked twice.
  - A document that adds nothing new is never picked.
  - Limiting actions this way never removes the cheapest answer, because costs are positive.
- **Cost:** the document's token count. Path cost is the package's total tokens.
- **Optional token budget:** packages over the budget are not allowed.
- **Impossible tasks:** if some requirement has no accessible document, the search reports which ones
  are missing and returns the cheapest package covering the rest.
- **Clearance:** 1 General, 2 Internal, 3 Confidential, 4 Restricted. A user sees an entity if their
  clearance is at least the entity's.

This is weighted set cover, which is NP-hard (Karp, 1972). In the worst case there are 2^R states for R requirements.

## Algorithms

- **A\*:** priority queue on f = g + h, where g is the tokens used so far.
  - h(n) = the largest, over the missing requirements, of the cheapest document covering that requirement.
  - h is **admissible**: any completion must include some document covering that requirement.
    Taking the max rather than the sum matters, because one document can cover several requirements.
  - h is **consistent**: adding document d either covers requirement r, so r's cheapest document
    costs at most cost(d), or leaves r for h(next). Either way h(n) ≤ cost(d) + h(next).
  - Because h is consistent, closed states never need reopening, and A\* returns an optimal package.
  - `heuristic_kind="zero"` gives uniform-cost search, used as a baseline.
- **Beam search:** the same states, successors, costs and f as A\*.
  - At each depth (number of documents) it keeps only the best k states and throws the rest away.
  - It remembers the cheapest complete package seen at any depth, because the first one found is not
    always the cheapest.
  - It is **not optimal**.
  - Without a budget it always finds some package when one exists, since any partial package can be completed.
  - With a budget it can fail (`beam_exhausted`) even when A\* finds a package.
- **Complexity:** A\* expands at most 2^R states. Each expansion checks all C candidates (O(C·R))
  and computes h (O(R)) for each successor. Beam search expands at most k states per depth, over at
  most R depths: O(k·R·C) successors in total.

## Data

`company_data.py` is the hand-written company:
- 8 departments, 19 employees, 12 projects, 13 decisions, 60 documents, 14 topics
- 8 benchmark tasks

`build_dataset.py` turns it into:
- `data/company_base.json`
- larger versions (`company_100/150/200.json`) that add more projects of the same kinds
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

Interactive prototype ("Latent"):

```bash
python main.py
```

You choose:
- a task, or your own topics
- the starting entity
- an algorithm: A\*, beam search, or both compared at every clearance level
- your clearance, the beam width and an optional token budget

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

Add `--quick` for a smaller, faster run that doesn't match the committed results.

## Experiments

Every algorithm runs on exactly the same candidates and costs for each instance:
- A\* with h = 0
- A\*
- beam search with k = 1, 3, 5 and 10

Runtimes are the median of 5 repeats, in seconds.

- **A. Size:** the base, 100, 150 and 200-document companies.
- **B. Number of requirements:** 2, 4, 6 and 8.
- **C. Clearance 1–4:** the 8 benchmark tasks, plus random tasks.
- **D. Beam width:** k = 1, 3, 5 and 10 on the 200-document company.
- **E. Redundancy:**
  - single-topic documents
  - the original data
  - a synthetic variant where documents share extra topics
- **F. Token budget:** 1.0–1.5 × the optimal cost. This is where beam search can fail.

The tasks in B to F are random, drawn with fixed seeds, and use starts that everyone can see.

Summary columns that end in `_on_solvable` count only the instances A\* solved. `cost_ratio` is
beam search's cost divided by A\*'s optimal cost.

## Files

| File | Contents |
|---|---|
| `access.py` | Clearance levels and the access rule |
| `graph.py` | Loads a dataset into a NetworkX graph |
| `candidates.py` | Discovery: BFS from the start entity, and turning documents into actions |
| `search.py` | The problem definition, the heuristic, A\* and beam search |
| `main.py` | Latent command-line prototype |
| `experiments.py` | Experiments A–F and the figures |
| `company_data.py` | The fictional company, by hand, plus the templates for the larger versions |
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
