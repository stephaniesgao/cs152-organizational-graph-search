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
| `tests/test_graph.py` | Graph and authorization tests |
| `tests/test_search.py` | Search correctness tests (NetworkX used as an independent oracle) |
| `results/data/` | Experiment results (CSV) |
| `results/figures/` | Figures (PNG) |
