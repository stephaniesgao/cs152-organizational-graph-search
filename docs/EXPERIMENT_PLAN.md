# Experimental Plan

## 1. Evaluation goals

The experiments should answer four main questions:

1. How do A* and Beam Search compare in computation and context-package quality on the same knowledge-acquisition problems?
2. How does Beam Search width affect its search effort and solution quality?
3. How do user clearance restrictions change candidate discovery and the availability/cost of a sufficient context package?
4. Does multi-hop organizational graph traversal discover useful documents that a direct-neighbour or flat baseline would miss?

## 2. Fair comparison rules

For every paired A* and Beam Search run, hold constant:

- Organizational graph and dataset version
- Benchmark task and starting entity
- Required information topics
- Graph traversal policy and maximum depth
- User clearance
- Discovered candidate document set
- Document topic coverage and token costs
- Optional context-token budget

The algorithms must use the same successor function, transition costs and goal test.

Graph discovery time must be measured separately from search-only runtime. Also report end-to-end time for the complete pipeline.

Use deterministic candidate ordering and tie-breaking. Use fixed seeds for synthetic data generation. Repeat timing measurements and report medians.

## 3. Research questions and experiments

### Experiment 1: Core A* vs Beam Search comparison

Run both algorithms on every benchmark task at selected clearance levels.

Measure:
- Search runtime
- States generated
- States expanded
- Maximum frontier/beam size
- Whether a complete context package was found
- Total token cost
- Number and percentage of requirements covered

Use A* as the optimal-cost reference when it finds a feasible solution. Report Beam Search's optimality gap:

optimality gap (%) = 100 × (Beam cost − A* cost) / A* cost

Only calculate this when both algorithms find a solution and A* returns a positive optimal cost.

### Experiment 2: Beam width

Run Beam Search with several widths, for example k = 1, 3, 5, 10 and 20.

Investigate:
- Runtime and states expanded
- Maximum beam size
- Success rate
- Context cost
- Optimality gap relative to A*

The expected trade-off is a hypothesis, not a result to assume. Wider beams may improve solution quality but increase computation.

### Experiment 3: Access restrictions

Run the same tasks at clearance levels 0, 1, 2 and 3.

Measure:
- Number of accessible graph nodes
- Number of candidate documents discovered
- Relevant-document recall
- Whether all task requirements remain coverable
- A* optimal context cost when feasible
- Beam Search solution cost and success
- Search effort

Do not expose inaccessible document titles, summaries or other restricted metadata in user-facing outputs. Aggregate counts may be reported for the experiment if the evaluation environment is authorized to inspect the full synthetic dataset.

### Experiment 4: Graph discovery ablation

Compare candidate-discovery strategies:

1. **Direct-only:** Documents directly connected to the starting entity through allowed relationships.
2. **Multi-hop graph discovery:** Documents reached by configured relationship traversal up to the task's depth limit.
3. **All-accessible-documents upper bound:** All authorized documents in the dataset, whether or not they are reachable under the task traversal policy.

The third condition is an experimental upper bound, not the proposed product behaviour.

Measure:
- Candidate document count
- Relevant-document precision and recall against task ground truth
- Number of requirements coverable by the candidate set
- Whether a complete context package exists
- Best context cost found by A* on each candidate set

This experiment isolates the contribution of multi-hop graph relationships.

### Experiment 5: Dataset scaling

Generate reproducible datasets with increasing document counts, for example 40, 80, 100 and 150 documents.

Preserve coherent entity types, relationship patterns, topic overlap and clearance distributions. Do not use random untyped edges.

Measure:
- Graph size and edge count
- Candidate documents discovered
- Graph traversal runtime
- A* and Beam Search runtime
- States generated and expanded
- Context cost and success

Use the same task-generation rules and fixed seeds for reproducibility.

### Experiment 6: Document redundancy and overlap

Vary how many documents cover overlapping sets of topics.

Investigate whether:
- Multi-topic documents reduce the minimum context cost.
- Redundant documents increase the number of alternative search states.
- Beam Search's width affects its ability to retain useful combinations.
- A* continues to find the optimal context package.

## 4. Metrics and definitions

| Metric | Definition |
|---|---|
| Candidate count | Number of accessible candidate documents discovered |
| Relevant-document precision | Relevant discovered documents divided by all discovered candidates |
| Relevant-document recall | Relevant discovered documents divided by all ground-truth relevant documents reachable/available under the evaluation condition |
| Requirements covered | Number of required topics covered by the returned package |
| Coverage rate | Requirements covered divided by total requirements |
| Context cost | Sum of token counts of selected documents |
| States generated | Number of successor states produced |
| States expanded | Number of non-goal states expanded |
| Peak frontier/beam size | Maximum number of retained states at once |
| Search runtime | Time spent inside A* or Beam Search |
| Discovery runtime | Time spent traversing the organizational graph |
| End-to-end runtime | Discovery plus search and necessary per-query processing |
| Optimality gap | Relative cost difference from A*'s optimal solution |

Do not call token count retrieval latency. It is the context-consumption cost in this model.

## 5. Correctness and independent checks

Before interpreting performance results:

- Verify A* against exhaustive enumeration on small candidate sets.
- Check that every returned document is accessible.
- Check that every returned document was in the discovered candidate set.
- Check that every returned document contributes new coverage at the point it is added.
- Check that the returned package covers the reported requirements.
- Check that its total token cost is correct.
- Check that the token budget is not exceeded.
- Check that Beam Search never retains more than k non-goal states at a depth.
- Check that Beam Search is not incorrectly described as optimal.
- Check that impossible cases are distinguished from search-budget or traversal-depth limitations.

## 6. Reporting results

Use tables and plots that answer the research questions. Prefer:
- Runtime versus dataset size
- States expanded versus dataset size
- Beam width versus solution cost / optimality gap
- Beam width versus runtime
- Clearance level versus candidate count and task feasibility
- Direct-only versus multi-hop graph discovery precision/recall
- A* versus Beam Search context cost on paired tasks

Report medians for repeated timing runs and show variability where useful. Record the random seed and dataset version for every experiment.

Do not fabricate, extrapolate or hand-edit results. All reported numbers must come from running the implemented algorithms on the documented datasets.
