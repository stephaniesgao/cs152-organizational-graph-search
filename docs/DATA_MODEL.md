# Knowledge Graph and Data Model

## 1. Purpose

This document defines the synthetic organizational dataset and graph structure used by the knowledge-acquisition prototype.

The dataset should model a believable medium-sized technology company. It is synthetic, generated for controlled experiments, and must not be presented as real company information.

The graph should be structurally meaningful. Do not create random edges merely to increase density.

## 2. Target dataset size

Core graph target:

| Entity type | Approximate count |
|---|---:|
| Teams/departments | 6–8 |
| Projects | 8–12 |
| Employees | 15–20 |
| Documents | 40–60 |
| Decisions | 10–15 |
| Topics | 10–15 |
| Total nodes | Approximately 100–130 |
| Total typed relationships | Approximately 200–350 |

These are targets, not reasons to add meaningless entities or edges. Coherence, valid references and useful multi-hop relationships matter more than exact counts.

Larger reproducible datasets may be generated for scaling experiments, targeting approximately 80, 100 and 150 documents. Preserve the same organizational logic when scaling.

## 3. Node types and attributes

Every node must have a stable unique ID, a node type, a display name and a required clearance level from 0 to 3.

### Team / department

- ID
- Name
- Description
- Responsibilities
- Optional parent organization unit

### Project

- ID
- Name
- Description
- Status
- Start and end dates where applicable
- Required clearance

### Employee

- ID
- Name
- Role
- Required clearance for profile visibility
- Areas of expertise should be represented through expert_in relationships

### Document

- ID
- Title
- Substantive summary
- Document type
- Creation date
- Status: current, outdated, superseded or archived
- Token count (positive integer)
- Required clearance
- Optional source/version metadata

Document authorship, project association, ownership and topic coverage should be represented by graph relationships rather than duplicated inconsistently across fields.

### Decision

- ID
- Name
- Description or rationale summary
- Decision date
- Status
- Required clearance

### Topic

- ID
- Name
- Description

## 4. Relationship types and canonical direction

Use typed directed edges. The source and target have the following meanings:

| Relationship | Source → Target | Meaning |
|---|---|---|
| owned_by | Project → Team | Team owns the project |
| member_of | Employee → Team | Employee belongs to the team |
| authored_by | Document → Employee | Employee authored the document |
| produced_by | Document → Project | Project produced the document |
| depends_on | Project → Project | Source project depends on target project |
| supports_decision | Document → Decision | Document supports the decision |
| supersedes | Newer document/decision → Older document/decision | Source replaces target |
| references | Document → Document | Source references target |
| covers | Document → Topic | Document covers the topic |
| expert_in | Employee → Topic | Employee has expertise in topic |
| collaborates_with | Team ↔ Team | Teams collaborate |
| related_to | Compatible entities ↔ Compatible entities | Meaningful general relationship |

Each edge has a stable ID, source ID, target ID, relationship type and optional description or metadata.

If the graph library supports multiple typed edges between the same nodes, retain them. Otherwise validate that the chosen representation does not silently overwrite distinct relationships.

## 5. Traversal policy

Canonical edge direction preserves relationship meaning. Discovery traversal can follow selected relationships forward, backward or both ways.

The traversal policy must be explicit and configurable. For example:

- From a project, discover its owning team.
- From a team, discover its members and projects.
- From an employee, discover authored documents and expertise topics.
- From a project, discover produced documents and dependencies.
- From a decision, discover supporting documents.
- From a topic, discover documents that cover it.
- From an older document, discover newer documents that supersede it.

When an edge is traversed in reverse, provenance must record the original relationship type and the reverse traversal direction.

Do not treat every relationship as interchangeable. The allowed relationship types and directions should be chosen to support plausible discovery paths.

## 6. Document coverage and task requirements

A task defines a finite set of required topic IDs. Documents connect to topics through covers edges.

A document may cover multiple topics. A topic may be covered by multiple documents. This overlap is essential to create meaningful document-selection choices.

For a given task, only the intersection of a document's topics and the task's required topics contributes to its coverage mask.

Documents with no coverage of any task requirement may still exist in the graph as realistic distractors, but should not become useful context-acquisition actions.

## 7. Access-control data

Use four ordered clearance levels:

| Level | Name |
|---:|---|
| 0 | Public |
| 1 | Internal |
| 2 | Confidential |
| 3 | Executive |

Every node has required_clearance. Most ordinary organizational metadata can be level 0 or 1; sensitive documents and decisions should use levels 2 or 3.

A node is traversable only when the user's clearance is greater than or equal to its required clearance. Inaccessible nodes must not be returned, expanded or shown in the interface.

The dataset should contain tasks where:
- A sufficient context package exists at clearance 0 or 1.
- Higher clearance unlocks additional or cheaper alternatives.
- A task is impossible at a lower clearance but possible at a higher one.
- A task remains impossible because the required information is not reachable from the chosen starting entity.

## 8. Benchmark task format

Each task should include:

- Task ID
- Task description
- Starting entity ID
- Required topic IDs
- Maximum graph traversal depth
- Optional context-token budget
- Ground-truth relevant document IDs
- Ground-truth essential/alternative document coverage
- Notes about clearance-dependent feasibility

Illustrative structure:

~~~json
{
  "task_id": "prepare_product_launch",
  "description": "Prepare a launch using lessons from previous projects.",
  "starting_entity_id": "project_product_launch",
  "required_topic_ids": [
    "topic_launch_strategy",
    "topic_technical_readiness",
    "topic_customer_feedback",
    "topic_financial_planning"
  ],
  "max_traversal_depth": 5,
  "context_budget_tokens": 9000,
  "ground_truth_relevant_document_ids": [
    "doc_launch_retrospective",
    "doc_technical_readiness",
    "doc_customer_research",
    "doc_launch_financial_review"
  ]
}
~~~

Ground truth is evaluation metadata. It must not be used by the search algorithms to choose documents.

## 9. Graph discovery provenance

For each discovered candidate document, retain:

- Document ID
- Discovery depth
- Ordered node path from the starting entity
- Ordered relationship types
- Direction in which each relationship was traversed

If multiple paths reach the same document, retain at least the shortest deterministic path. The interface should use this provenance to explain why a document was discovered.

## 10. Validation requirements

Validate the generated dataset before running experiments:

- Node IDs are unique.
- Every edge endpoint exists.
- Every relationship type is recognized.
- Relationship source and target types are valid.
- Required clearance values are in the defined range.
- Document token counts are positive integers.
- Document summaries and titles are non-empty.
- Every covers edge points from a document to an existing topic.
- Every task starting entity exists.
- Every task requirement refers to an existing topic.
- Ground-truth document IDs exist.
- Ground-truth coverage is consistent with the document-topic relationships.
- The graph contains real cross-team and multi-hop connections.
- There are no accidental duplicate edges.
- Every benchmark task has a documented feasibility outcome at each tested clearance level.

## 11. Structural quality checks

Report:
- Node counts by type.
- Edge counts by relationship type.
- Connected components in the underlying undirected view.
- In-degree and out-degree distributions.
- Number of documents reachable from each benchmark starting entity at each clearance level.
- Distribution of document token counts and clearances.
- Distribution of topics covered per document.
- Number of cross-team relationships.
- Typical discovery depths for relevant documents.

The main benchmark tasks should have relevant documents discoverable through more than one relationship hop. Include some plausible distractor documents and alternative discovery paths.
