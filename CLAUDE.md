# Standing instructions for Claude Code

- Code must stay at an undergraduate CS152 level: plain functions, dicts/lists/sets, heapq. No classes unless unavoidable, no inheritance, no clever one-liners.
- A* and RRT are implemented by hand in `search.py`. NetworkX may only be used for graph storage and as a test oracle.
- Unauthorized nodes (`user_clearance < node clearance`) must never appear in any returned path or RRT tree.
- Do not create notebooks, reports, essays, or a `docs/` directory.
- Results: CSV in `results/data/`, PNG in `results/figures/`. Never hand-write result values.
- Run `pytest -q` before every commit.
