# Latent: Organizational Knowledge Acquisition

CS152 Artificial Intelligence final project.

**Research direction:** Comparing A* and Beam Search for cost-constrained acquisition of organizational knowledge.

## Project question

How can an AI agent discover a useful collection of documents from an interconnected organizational knowledge base, while respecting access restrictions and minimizing the amount of context it needs to acquire?

The project uses a synthetic company with projects, teams, employees, documents, decisions and knowledge topics. An employee task specifies an initial organizational entity and the information requirements to satisfy. The system explores the organizational graph to discover candidate documents, filters those documents according to the employee's clearance, and then compares A* with Beam Search on the document-selection problem.

## Intended system

1. **Organizational knowledge graph:** Represents company entities and typed relationships.
2. **Graph-based candidate discovery:** Traverses relationships from a task's starting entity to find potentially relevant documents. Discovery paths are retained as provenance.
3. **Access control:** Nodes above the user's clearance are not exposed or traversed.
4. **Context acquisition search:** A* and Beam Search select an accessible set of documents that covers the task's required information topics.
5. **Results and explanation:** The system reports the selected documents, their graph provenance, topic coverage, total token cost and search statistics.

The organizational graph and the search state space are different structures. The organizational graph represents company knowledge. The search state space represents possible collections of retrieved documents.

## Search problem

| Component | Definition |
|---|---|
| Initial state | Empty document collection; no requirements covered |
| State | A bitmask representing which task requirements are covered |
| Action | Add an accessible candidate document that covers at least one uncovered requirement |
| Transition cost | The document's token count |
| Path cost | Sum of token counts for selected documents |
| Goal test | Every required topic is covered |
| Constraints | User clearance and an optional maximum context-token budget |
| Objective | Find a minimum-token-cost sufficient document collection |

Token count is used as a proxy for context-window consumption. It is not a measure of network retrieval latency or algorithm runtime.

### Algorithms

- **A*** is the optimal-search baseline. It uses the evaluation function f(n) = g(n) + h(n), where g(n) is the context cost already selected and h(n) is an admissible lower bound on the remaining cost.
- **Beam Search** uses the same states, actions, costs and evaluation score, but retains only the best k non-goal states at each depth. It can use less memory and expand fewer states, but it is not guaranteed to find an optimal solution.

Both algorithms must receive the same candidate documents for each task and clearance setting.

## Organizational graph and synthetic data

The intended core dataset is a coherent fictional organization with approximately:

- 6–8 departments or teams
- 8–12 projects
- 15–20 employees
- 40–60 documents
- 10–15 decisions
- 10–15 knowledge topics
- 200–350 meaningful typed relationships

The graph should contain cross-department links, project dependencies, shared documents, decisions supported by multiple sources, overlapping topic coverage, superseded documents and multi-hop discovery paths. The dataset is synthetic and should be labelled as such.

## Evaluation

The planned experiments compare:

- Runtime and number of states expanded/generated
- Total context-token cost
- Percentage of task requirements covered
- Beam Search optimality gap relative to A*
- Success and failure under different clearance levels
- Effects of beam width, graph traversal depth, graph size and document redundancy
- Multi-hop graph discovery against simpler candidate-discovery baselines

Graph discovery time and search-algorithm time should be measured separately, as well as end-to-end time.

## Learning outcomes

- **Primary:** CS152 #search
- **Also targeted:** CS152 #aicoding
- The project does not target #ailogic or require Prolog.

## Scope boundaries

This is a controlled search-algorithm project, not a production RAG system. It does not require an LLM, embeddings, a vector database, Prolog or natural-language understanding. Tasks and information requirements are predefined so the search algorithms can be evaluated against known ground truth.

## Documentation

- [Project specification](docs/PROJECT_SPEC.md)
- [Knowledge graph and data model](docs/DATA_MODEL.md)
- [Experimental plan](docs/EXPERIMENT_PLAN.md)
- [Implementation roadmap](docs/IMPLEMENTATION_ROADMAP.md)

## Current repository status

The existing Python implementation is an earlier A* versus graph-adapted RRT pathfinding prototype. It searches for a path between a known start entity and goal entity. The documents in docs/ describe the revised knowledge-acquisition project that the codebase is being moved toward.

Until the refactor is complete, the existing main.py, search.py, graph.py and experiments.py still run the earlier pathfinding formulation. Their current outputs should not be presented as results for the revised project.

## Existing prototype setup

The following commands apply to the earlier prototype only:

~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
pytest -q
python experiments.py --quick
~~~
