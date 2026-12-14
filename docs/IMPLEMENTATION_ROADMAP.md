# Implementation Roadmap

This roadmap is ordered to keep the project understandable and to make correctness checks available before the interface is built.

## Stage 0 — Audit the existing prototype

The current repository contains an earlier A* versus graph-adapted RRT pathfinding implementation.

- Preserve the old code in version history.
- Identify reusable graph and test utilities.
- Do not reuse the old pathfinding state representation for context acquisition.
- Update documentation before refactoring the implementation.

**Exit condition:** The revised project specification is agreed and the old implementation is clearly identified as a legacy prototype.

## Stage 1 — Generate and validate the synthetic organization

- Generate the core company entities, documents and typed relationships.
- Generate benchmark tasks and ground-truth coverage.
- Store the data in a readable structured format.
- Validate IDs, relationship types, references, clearances and topic coverage.
- Produce graph statistics and inspect example multi-hop paths.

**Exit condition:** Every benchmark task has valid starting entities and requirements, and relevant documents are reachable at the intended clearance levels.

## Stage 2 — Implement the organizational graph

- Load the structured data.
- Build the typed graph.
- Implement relationship-aware forward/reverse traversal.
- Implement deterministic BFS candidate discovery.
- Enforce clearance during traversal.
- Retain discovery provenance for each candidate document.

**Exit condition:** Tests show that multi-hop discovery finds expected documents, respects traversal rules and never exposes inaccessible nodes.

## Stage 3 — Implement the context-acquisition state model

- Map task requirements to bit positions.
- Convert each candidate document's topic coverage to a bitmask.
- Represent a state by its covered-requirement mask.
- Implement successor generation.
- Track transition costs and parent pointers.
- Implement goal testing and token-budget checks.

**Exit condition:** Hand-worked small examples produce the expected states, costs and reconstructed document collections.

## Stage 4 — Implement A*

- Implement the priority queue and best-cost table.
- Implement the admissible heuristic.
- Add stale-entry handling and deterministic tie-breaking.
- Track generated/expanded states and peak frontier size.
- Verify optimality against exhaustive enumeration on small cases.

**Exit condition:** A* returns minimum-cost solutions on all independently checked small instances.

## Stage 5 — Implement Beam Search

- Use the same state and successor definitions as A*.
- Expand states by document-count depth.
- Deduplicate by coverage mask and keep the lowest-cost route.
- Rank with the same g + h score.
- Retain at most k non-goal states per depth.
- Track the best complete solution found across all depths.

**Exit condition:** Beam width is respected, returned packages are valid, and tests include examples where Beam Search is suboptimal or fails after pruning.

## Stage 6 — Build the test suite

Test:
- Graph validation and traversal
- Forward and reverse relationship policies
- Cycles and duplicate discoveries
- Access restrictions
- Coverage masks and successor generation
- Heuristic admissibility/consistency on small instances
- A* optimality
- Beam width and pruning
- Impossible tasks and budgets
- Result reconstruction and provenance

**Exit condition:** All tests pass, including independent optimality checks.

## Stage 7 — Run experiments

- Implement paired A*/Beam Search benchmark runs.
- Vary beam width, clearance, graph depth, graph size and redundancy.
- Add graph discovery ablation.
- Separate discovery, search-only and end-to-end timing.
- Save raw results and summary tables to versioned output files.
- Generate figures from raw results.

**Exit condition:** Every reported result can be reproduced from a documented command, dataset version and seed.

## Stage 8 — Build the practical interface

Only after the graph and algorithms work:

- Let the user choose a benchmark task and starting entity.
- Let the user choose a clearance level.
- Let the user choose A* or Beam Search and set beam width.
- Show candidate discovery and graph provenance.
- Show the resulting context package, coverage and token cost.
- Show search statistics and algorithm comparisons.

A lightweight interface is sufficient. Do not add an LLM, RAG, embeddings or a vector database.

**Exit condition:** The interface demonstrates the same tested functions used by the experiments; it does not contain a separate, untested implementation.

## Stage 9 — Prepare the CS152 submission

- Ensure the three-page report matches the implemented system.
- Include the original proposal and required appendices.
- Document the state space, heuristic, algorithm comparison and experimental method.
- Report limitations and negative results honestly.
- Include clear run instructions and dependencies.
- Complete the AI statement and HC/LO appendix separately.

**Exit condition:** The report, code, results and documentation describe the same final implementation.
