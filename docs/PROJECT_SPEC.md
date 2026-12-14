# Project Specification: Cost-Constrained Organizational Knowledge Acquisition

## 1. Project overview

**Working title:** A* vs. Beam Search for Cost-Constrained Organizational Knowledge Acquisition

**Application prototype:** Latent

**Research question:** How do A* and Beam Search compare when selecting a low-token-cost collection of documents that satisfies a task's information requirements, after candidate documents have been discovered through an access-controlled organizational knowledge graph?

The project investigates two related but distinct problems:

1. **Knowledge discovery:** Which documents can be discovered from a starting organizational entity by traversing meaningful relationships?
2. **Context acquisition:** Which combination of the discovered, authorized documents covers the task's requirements at the lowest total context cost?

The first stage uses graph traversal. The second stage is the main A* versus Beam Search comparison.

## 2. Scope and assumptions

The project uses a synthetic fictional organization. Tasks, starting entities and required information topics are predefined. The project does not attempt to interpret arbitrary natural-language requests or judge document relevance using an LLM.

A document's topic coverage is represented explicitly in the dataset. Its token count is a proxy for how much context it consumes when included in the final context package. It is not a measurement of network retrieval time.

The implementation is in Python. The project targets CS152 #search and #aicoding; it does not target #ailogic and does not require Prolog.

## 3. End-to-end pipeline

1. Load and validate the organizational knowledge graph and benchmark tasks.
2. Read a task's starting entity, required topics, traversal settings, user clearance and optional token budget.
3. Traverse permitted organizational relationships from the starting entity.
4. Collect accessible documents reached by traversal and retain a discovery path for each candidate.
5. Filter candidates to documents that cover at least one required topic.
6. Convert each candidate document's topic coverage into a bitmask.
7. Run A* or Beam Search on the same candidate set and task.
8. Return the selected documents, their provenance, covered requirements, total token cost and algorithm statistics.

Candidate discovery and context acquisition must remain separate in the code and in performance reporting.

## 4. Organizational knowledge graph

Represent the organization as a typed graph:

- Nodes: team/department, project, employee, document, decision and topic.
- Edges: typed organizational relationships with explicit source and target semantics.
- Node attributes: stable ID, type, name and required clearance, plus type-specific metadata.
- Document attributes: title, summary, document type, token count, required clearance, status and creation date. Document-topic coverage should be represented consistently, preferably through covers relationships to topic nodes.

A directed typed graph is preferred so relationship meaning is explicit. If NetworkX is retained, a MultiDiGraph supports multiple relationship types between the same pair of nodes. A simpler representation is acceptable only if it preserves typed edges and their direction.

### 4.1 Relationship direction

Use consistent canonical directions, for example:

- Project → Team: owned_by
- Employee → Team: member_of
- Document → Employee: authored_by
- Document → Project: produced_by
- Project → Project: depends_on (the source project depends on the target)
- Document → Decision: supports_decision
- Newer Document/Decision → Older Document/Decision: supersedes
- Document → Document: references
- Document → Topic: covers
- Employee → Topic: expert_in
- Team ↔ Team: collaborates_with
- Compatible entities ↔ Compatible entities: related_to

The graph stores the semantic direction of each relationship. Candidate discovery may traverse an edge forward or backward according to a configurable relationship traversal policy. When traversing backward, provenance must record that the edge was traversed in reverse; it must not silently change the meaning of the relationship.

### 4.2 Candidate discovery

Use a deterministic breadth-first traversal from the task's starting entity.

- The starting entity must exist and be accessible to the user.
- Traverse only configured relationship types and permitted directions.
- Use a configurable maximum traversal depth; the default should be documented and tested.
- Do not revisit nodes unnecessarily.
- Collect accessible document nodes reached within the depth limit.
- Do not expose or expand inaccessible nodes. This prevents restricted documents or entities from acting as visible bridges.
- Record each candidate document's discovery path, relationship types, traversal directions and depth.
- If a document is reachable by multiple paths, retain at least its shortest deterministic discovery path.

The graph should materially affect candidate discovery. The system must not replace graph traversal with a flat category filter.

Graph edges do not have the context-acquisition token cost. The token cost is charged when a document is added to a context package.

## 5. Access-control model

Use ordered clearance levels, for example:

- 0: Public
- 1: Internal
- 2: Confidential
- 3: Executive

Every graph node has required_clearance; ordinary organizational metadata can default to 0, while sensitive documents and decisions receive higher levels.

A user with clearance c may traverse a node only if c >= required_clearance(node). An inaccessible node is not returned, expanded or exposed in the interface. If the starting entity is inaccessible, discovery stops with an access-denied result.

Access restrictions affect candidate discovery before the search algorithms run. Both A* and Beam Search receive the same authorized candidate set.

An optional maximum context-token budget B is also supported. A transition that would make the accumulated token cost exceed B is rejected.

If no authorized candidate set can cover all required topics, report that no complete context package is available at that clearance level. Do not describe a budget-exhausted or candidate-limited search as proof that the full organizational knowledge base has no solution unless the candidate-discovery procedure is exhaustive for the defined task.

## 6. Formal context-acquisition search problem

Let:

- R = {r1, ..., rm} be the task's required topics.
- D be the accessible candidate documents discovered from the organizational graph.
- C(d) be the subset of required topics covered by document d.
- cost(d) be the document's token count.
- B be an optional maximum context-token budget.

Each candidate document is represented by a bitmask over the m required topics.

### 6.1 State

A search state is a coverage bitmask M, where bit i is 1 exactly when requirement ri is covered by the selected documents.

The initial state is M = 0.

The goal state is M = 2^m - 1, meaning every requirement is covered.

Parent pointers store the previous mask and the document added, allowing the final document collection to be reconstructed.

### 6.2 Actions and transitions

From state M, a candidate document d is a valid action only if it contributes at least one previously uncovered requirement:

new_M = M OR C(d), with new_M != M.

The transition cost is cost(d). Documents with no new coverage are not added. This prevents redundant additions and means a selected document never needs to be selected again.

### 6.3 Path cost and objective

g(M) is the sum of token counts for the documents selected along the path to M.

The objective is to find a goal state with minimum g(M), subject to access restrictions and the optional budget.

### 6.4 Why the coverage mask is a valid state key

The search objective depends only on which requirements remain uncovered and the accumulated cost. Once a document has been selected, it covers only requirements already represented in the mask; selecting it again cannot add new coverage.

Therefore, for this model, two paths reaching the same coverage mask have the same possible useful future actions. Keep the lowest-cost path to each mask and retain its parent information. This dominance rule relies on the stated model: there are no additional constraints based on document identity, department quotas or interactions between selected documents.

If such constraints are added later, the state representation must be expanded accordingly.

## 7. A* implementation

A* is the optimal-search baseline.

Use:

f(M) = g(M) + h(M)

where g(M) is the cost already incurred and h(M) is an admissible lower bound on the cost required to cover all remaining topics.

For each uncovered requirement r, let min_cost(r) be the minimum token cost of any accessible candidate document covering r.

Use:

h(M) = max(min_cost(r) for each uncovered requirement r)

and h(goal) = 0.

If an uncovered requirement has no accessible candidate document, the task is unsolvable from the current candidate set.

### 7.1 Heuristic justification

Any complete solution must include at least one document covering each currently uncovered requirement. For each requirement r, the remaining solution cost is at least min_cost(r). The total remaining cost is therefore at least the maximum of these individual lower bounds. The heuristic does not add the bounds together, because one document may cover several requirements.

The heuristic is also consistent for this transition model: if the next document covers a requirement attaining the current maximum, its cost is at least that requirement's minimum document cost; if it does not cover that requirement, the requirement remains uncovered and its lower bound remains in the next state's heuristic. Thus h(M) <= cost(d) + h(new_M).

### 7.2 Required implementation details

Implement A* directly in Python using a priority queue. Include:

- Best known g cost for each coverage mask.
- Priority based on g + h.
- Deterministic tie-breaking.
- Stale-entry handling.
- Parent pointers for solution reconstruction.
- Goal testing when a state is removed from the priority queue.
- Optional token-budget pruning.
- Counts for generated and expanded states.
- Maximum frontier size and runtime.
- Clear handling of impossible tasks.

Under the finite candidate set, positive document costs and consistent heuristic above, A* should return a minimum-token-cost context package if one exists within the budget.

## 8. Beam Search implementation

Beam Search is the bounded-width comparison algorithm.

Use the same:

- Initial state.
- Coverage-mask state representation.
- Candidate documents.
- Successor function.
- Transition costs.
- Goal test.
- Access restrictions.
- Optional token budget.
- Evaluation score f = g + h.

At each depth (number of documents selected):

1. Expand every state in the current beam.
2. Generate valid successors.
3. Deduplicate successors by coverage mask, retaining the lowest-cost route to each mask.
4. Separate complete goal states from non-goal states and record the best goal found so far.
5. Rank non-goal states by g + h, with deterministic tie-breaking.
6. Retain only the best k non-goal states for the next depth.

Continue until no non-goal beam states remain or the maximum possible useful depth is reached. Return the lowest-cost complete solution encountered, not simply the first goal generated. If no goal is encountered, report failure within the beam search.

Beam Search is not guaranteed to find an optimal solution because a promising state may be discarded during width pruning. The beam width k must be configurable.

## 9. Fair algorithm comparison

For every paired A* and Beam Search run, both algorithms must receive exactly the same:

- Task and required topics.
- Starting entity.
- Graph-discovered candidate documents.
- User clearance.
- Token budget.
- Document costs and topic coverage.

The algorithms must use the same successor function, transition costs and goal test.

Measure graph discovery separately from algorithm execution. Report both search-only runtime and end-to-end runtime.

Use deterministic candidate ordering and tie-breaking. Repeat timing measurements and report medians; do not mix dataset-generation time or one-time graph construction with search-only time.

## 10. Scope boundaries

The project does not require:

- An LLM or natural-language task interpretation.
- RAG or vector search.
- Embedding models or vector databases.
- Prolog or logic programming.
- Real company data.
- Production-grade authentication or security infrastructure.

The access-control mechanism is a controlled simulation for the search experiment, not a claim of production security.

## 11. Success criteria

The revised project is ready for evaluation when:

1. The organizational graph has meaningful typed relationships and passes structural validation.
2. Candidate documents are discovered through multi-hop graph traversal from task starting entities.
3. Access restrictions affect which nodes and documents can be discovered.
4. A* returns an optimal solution on small cases verified by exhaustive enumeration.
5. Beam Search respects its beam width and can return valid, non-optimal solutions.
6. Both algorithms use identical problem definitions and candidate sets.
7. Experiments report search-only and end-to-end metrics separately.
8. The prototype shows selected documents, coverage, cost and graph provenance.
9. The README and report accurately distinguish implemented functionality from planned functionality.
