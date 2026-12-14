# Access-Constrained Search in Organizational Knowledge Graphs

CS152 (Artificial Intelligence) final project. Compares **A\*** and a
**graph-adapted Rapidly-exploring Random Tree (RRT)**, both implemented from
scratch, for finding authorized paths between known entities (projects,
documents, decisions, teams, people) in a synthetic organizational knowledge
graph. Every node has a required clearance (0 Public, 1 Internal,
2 Confidential, 3 Executive); nodes above the user's clearance act as
obstacles and never appear in a returned path.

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
`results/figures/` with fixed seeds; about 2–3 minutes):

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
