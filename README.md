# Access-Constrained Search in Organizational Knowledge Graphs

CS152 (Artificial Intelligence) final project. Compares **A\*** and a
**graph-adapted Rapidly-exploring Random Tree (RRT)**, both implemented from
scratch, for finding authorized paths between known entities (projects,
documents, decisions, teams, people) in a synthetic organizational knowledge
graph. Every node has a required clearance (0 Public, 1 Internal,
2 Confidential, 3 Executive); nodes above the user's clearance act as
obstacles and never appear in a returned path.

## Search problem

- **Graph:** undirected G = (V, E). Nodes are entities (project, document, decision, team, person); edges are labelled relationships (`authored_by`, `depends_on`, ...). Every edge costs 1, so path cost = number of hops.
- **Query:** a start node, a goal node, and a user clearance c in {0, 1, 2, 3}.
- **States:** the current node. **Actions:** move along an edge to a neighbour the user can access (`c >= node clearance`). **Goal test:** current node == goal.
- Both endpoints must be accessible. Unauthorized nodes never appear in a returned path or an RRT tree, and both algorithms use the same access check (`graph.authorized_neighbors`).
- The graphs are synthetic: one hand-built fictional company graph (41 nodes) and seeded random sparse / dense / community graphs.

## Setup

Requires Python 3.9+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Interactive demo (pick start, goal, clearance, and algorithm from numbered menus):

```bash
python main.py
```

Tests:

```bash
pytest -q
```

Experiments (regenerates every CSV in `results/data/` and PNG in
`results/figures/` with fixed seeds; about 5 minutes):

```bash
python experiments.py
```

A fast smoke run with fewer trials (does not match the committed results):

```bash
python experiments.py --quick
```

## Files

| File | Contents |
|---|---|
| `graph.py` | Organizational graph, clearance rules, example queries, synthetic graph generator (sparse / dense / community) |
| `search.py` | A\* (h = 0 or landmark/ALT heuristic) and graph-adapted RRT |
| `main.py` | Command-line demo |
| `experiments.py` | Experiments 1–5 and all figures |
| `test_search.py` | Graph, authorization and search correctness tests (NetworkX used as an independent oracle) |
| `results/data/` | Experiment results (CSV) |
| `results/figures/` | Figures (PNG) |

## Algorithm notes

These describe this implementation. V and E are the nodes and edges the user is allowed to use, k is the number of landmarks (4), and d is the largest node degree.

- **A\*** is complete: the graph is finite and costs are positive. A closed node is never reopened, so A\* is optimal when h is **consistent** (admissible alone isn't enough here). h = 0, which is uniform-cost search, and the landmark h are both consistent.
  - Time: each node is expanded at most once, so there are about 2E heap pushes. Old copies stay in the heap and are skipped. Each push is O(log V), and neighbour lists are sorted, giving O((V + E) log V + E·(cost of h)). h costs O(1) for h = 0 and O(k) for landmarks.
  - Memory: g-scores, parents and the closed set are O(V). The heap can hold old copies, so O(V + E) in the worst case.
- **Landmark heuristic:** h(n) = max over landmarks L of |d(L, goal) - d(L, n)|, with hop distances measured on the user's filtered graph.
  - It is admissible and consistent by the triangle inequality, as long as every edge costs at least 1.
  - Preprocessing is about 2k BFS runs, roughly O(k(V + E log d)) time, with O(kV) memory for the distance tables. This is separate from the search, and the experiments time it separately.
- **Graph-adapted RRT** runs this loop each iteration:
  1. Sample a random accessible node, or the goal with probability `goal_sample_rate`.
  2. BFS from the sample until it hits the tree. The first tree node reached is the hop-nearest one.
  3. Add that node's BFS predecessor: one real edge closer to the sample.

  Each step adds exactly one new node, so the tree never has cycles. A tree node grows roughly in proportion to how many nodes are closest to it (ties are split at random), which is a graph version of RRT's Voronoi bias. That differs from BFS/DFS, which grow in queue order.
  - Time: O(V log V) once to sort the allowed nodes, then O(V + E log d) per iteration for the BFS.
  - Memory: O(V) for the tree, plus O(V) temporary for each BFS.
- **What RRT guarantees:**
  - **Not optimal:** it keeps the first path its tree hits and never rewires.
  - **Can fail on a fixed budget:** with a fixed `max_iterations` it can fail even when a path exists.
  - **Probabilistically complete:** this holds on our finite graph when the goal is reachable. While the goal isn't in the tree, sampling it always adds a node. That happens with probability p = rate + (1 - rate)/A each iteration, where A is the number of accessible nodes, so p > 0 even at rate 0. At most A - 1 additions are ever needed, so the chance of still failing goes to 0 as the budget grows. This says nothing about path length.
  - **`goal_sample_rate = 1.0` is a special case:** only the goal is sampled, so every step moves one hop closer to it along a shortest path. It finds an optimal path in exactly d(start, goal) iterations, and never grows at all if the goal is unreachable.
- **What the experiments show:** a 100% success rate over 30 seeds is evidence, not proof, that RRT always succeeds.

## Outputs

`python experiments.py` writes:

- **`results/data/expN_*.csv`:** one row per algorithm run.
  - `status` is `reachable`, `unreachable` (both endpoints accessible but no route) or `unauthorized_endpoint`.
  - RRT `outcome` is `success`, `budget_exhausted`, `correct_failure` or `unauthorized_endpoint`.
  - Runtimes are in seconds. A\* runtimes are medians of 20 repeats; RRT runtimes on reachable queries are medians of 5 repeats of the same seeded run.
- **`results/data/*_summary.csv`:** one row per group.
  - `_reachable` means the value only covers queries with a path.
  - `_successes` means it only covers successful RRT runs.
  - RRT medians include failed runs.
  - Timing columns (all in seconds, all from the same graphs and queries):
    - `astar_*_runtime_s`: search only.
    - `landmark_median_preprocessing_s`: building the landmark tables once for a graph and clearance level.
    - `..._plus_preprocessing_s`: building the tables and then answering one query. It is not spread over many queries; when the tables are reused, each extra query costs only the search-only time.
    - `rrt_*_runtime_s`: the whole RRT call, including its setup and every nearest-node BFS.
- **`results/figures/*.png`:** the figures, which state their units and which queries they include.

## References

Algorithms

- Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics, 4*(2), 100–107. (A\*)
- Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson. Chapter 3. (uniform-cost search, A\*, admissible and consistent heuristics)
- Goldberg, A. V., & Harrelson, C. (2005). Computing the shortest path: A\* search meets graph theory. *Proceedings of the 16th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*, 156–165. (landmark/ALT heuristic, farthest landmark selection)
- LaValle, S. M. (1998). *Rapidly-exploring random trees: A new tool for path planning* (Technical Report TR 98-11). Computer Science Department, Iowa State University. (RRT)
- LaValle, S. M., & Kuffner, J. J. (2001). Randomized kinodynamic planning. *The International Journal of Robotics Research, 20*(5), 378–400. (RRT)
- LaValle, S. M. (2006). *Planning Algorithms*. Cambridge University Press. Chapter 5. (sampling-based planning, RRT, goal bias)

Software and tools

- Hagberg, A. A., Schult, D. A., & Swart, P. J. (2008). Exploring network structure, dynamics, and function using NetworkX. *Proceedings of the 7th Python in Science Conference (SciPy 2008)*, 11–15. (graph storage; shortest paths used only as a test oracle)
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95. (figures)
- Python Software Foundation. *heapq — Heap queue algorithm*. https://docs.python.org/3/library/heapq.html (A\* priority queue)
- pytest documentation. https://docs.pytest.org (tests)
- Okabe, M., & Ito, K. (2008). *Color Universal Design (CUD): How to make figures and presentations that are friendly to colorblind people*. https://jfly.uni-koeln.de/color/ (figure colors)
