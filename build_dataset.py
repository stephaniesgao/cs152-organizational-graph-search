# builds data/ from company_data.py: the base company (60 documents), larger versions with
# 100/150/200 documents, ground truth for every benchmark task, and a validation report.
# run with: python build_dataset.py

from __future__ import annotations

import copy
import json
import os
import random
from datetime import date

import networkx as nx

import company_data as cd
from access import MAX_CLEARANCE, MIN_CLEARANCE
from candidates import DEFAULT_MAX_HOPS, discover_documents, task_documents
from graph import ENTITY_LISTS, build_graph

SCALED_SIZES = [100, 150, 200]
DOCUMENT_TYPES = ["project_report", "technical_documentation", "meeting_notes", "research_report",
                  "project_retrospective", "financial_analysis", "customer_feedback_report",
                  "decision_record", "security_review", "internal_policy", "incident_postmortem"]
STATUSES = ["current", "outdated", "superseded", "draft"]

# which entity types each relationship may connect: (source type, target type)
RELATION_TYPES = {
    "member_of": [("employee", "department")],
    "contributes_to": [("employee", "project"), ("department", "project")],
    "owned_by": [("project", "department")],
    "depends_on": [("project", "project")],
    "related_to": [("project", "project"), ("document", "project"), ("decision", "project")],
    "produced_by": [("document", "project")],
    "authored_by": [("document", "employee")],
    "supports": [("document", "decision")],
    "decided_by": [("decision", "employee")],
    "supersedes": [("document", "document")],
    "references": [("document", "document")],
    "covers": [("document", "topic")],
    "expert_in": [("employee", "topic")],
    "collaborates_with": [("employee", "employee"), ("department", "department")],
}


# relationships

def build_relationships(data: dict) -> list[dict]:
    relations = []
    seen = set()

    def add(source, target, kind, description):
        # related_to and collaborates_with go both ways, so A-B and B-A count as the same link
        key = (source, target, kind)
        if kind in ("related_to", "collaborates_with"):
            key = (min(source, target), max(source, target), kind)
        if key not in seen:
            seen.add(key)
            relations.append({"source": source, "target": target, "type": kind, "description": description})

    for emp in data["employees"]:
        add(emp["id"], emp["department"], "member_of", emp["role"])
        for project in emp["projects"]:
            add(emp["id"], project, "contributes_to", "works on the project")
        for topic in emp["expertise"]:
            add(emp["id"], topic, "expert_in", "named area of expertise")
    for project in data["projects"]:
        add(project["id"], project["owner"], "owned_by", "owning department")
        for dep in project["participants"]:
            add(dep, project["id"], "contributes_to", "participating department")
        for other in project["depends_on"]:
            add(project["id"], other, "depends_on", "needs this project's output")
        for other in project["related"]:
            add(project["id"], other, "related_to", "overlapping scope or customers")
    for decision in data["decisions"]:
        for person in decision["responsible"]:
            add(decision["id"], person, "decided_by", "accountable for the decision")
        for project in decision["projects"]:
            add(decision["id"], project, "related_to", "decision about this project")
        for doc in decision["supporting_documents"]:
            add(doc, decision["id"], "supports", "evidence used for the decision")
    for doc in data["documents"]:
        add(doc["id"], doc["author"], "authored_by", "author")
        for i, project in enumerate(doc["projects"]):
            if i == 0:
                add(doc["id"], project, "produced_by", "main project")
            else:
                add(doc["id"], project, "related_to", "also used by this project")
        for topic in doc["topics"]:
            add(doc["id"], topic, "covers", "information topic")
        if doc["supersedes"]:
            add(doc["id"], doc["supersedes"], "supersedes", "newer version")
        for other in doc["references"]:
            add(doc["id"], other, "references", "cites or builds on")
    for source, target, why in data["collaborations"]:
        add(source, target, "collaborates_with", why)
    return relations


def base_dataset() -> dict:
    data = {"version": "base", "company": cd.COMPANY, "clearance_levels": cd.CLEARANCE_LEVELS,
            "topics": cd.TOPICS, "departments": cd.DEPARTMENTS, "employees": cd.EMPLOYEES,
            "projects": cd.PROJECTS, "decisions": cd.DECISIONS, "documents": cd.DOCUMENTS,
            "collaborations": [list(c) for c in cd.COLLABORATIONS], "tasks": cd.TASKS}
    data = copy.deepcopy(data)
    data["relationships"] = build_relationships(data)
    return data


# larger versions: more projects of the same kinds (see the templates in company_data.py)

def random_date(rng, year):
    return date(year, rng.randint(1, 12), rng.randint(1, 28)).isoformat()


def add_project(data, rng, kind, name, project_id):
    archetype = cd.ARCHETYPES[kind]
    owner = archetype["owner"]
    author_departments = []
    for template in archetype["docs"]:
        if template[2] not in author_departments:
            author_departments.append(template[2])
    year = rng.randint(2023, 2025)
    status = rng.choice(["completed", "completed", "in_progress", "planned", "cancelled"])
    anchor = rng.choice(archetype["anchor"])
    related = [p["id"] for p in data["projects"] if p.get("kind") == kind and rng.random() < 0.3][:1]
    data["projects"].append({
        "id": project_id, "name": name, "owner": owner, "kind": kind,
        "participants": [d for d in author_departments if d != owner], "related": related,
        "depends_on": [anchor], "status": status, "start": "%d-%02d" % (year, rng.randint(1, 12)),
        "end": None if status in ("planned", "in_progress") else "%d-%02d" % (year + 1, rng.randint(1, 12)),
        "clearance": 1 if rng.random() < 0.85 else 2,
        "description": "%s project owned by %s that builds on %s." % (kind.capitalize(), owner, anchor)})

    new_docs = []
    for title, doc_type, author_dep, topics, (low, high), clearance, summary in archetype["docs"]:
        staff = [e for e in data["employees"] if e["department"] == author_dep]
        author = rng.choice(staff)
        if project_id not in author["projects"]:
            author["projects"].append(project_id)
        # most documents keep their usual level; about one in five is classified a level up or down
        clearance += rng.choice([0, 0, 0, 0, -1, 1])
        doc = {"id": "DOC-%03d" % (len(data["documents"]) + 1), "title": title.format(p=name), "type": doc_type,
               "author": author["id"], "department": author_dep, "projects": [project_id], "topics": list(topics),
               "tokens": rng.randint(low // 100, high // 100) * 100,
               "clearance": max(MIN_CLEARANCE, min(MAX_CLEARANCE, clearance)),
               "created": random_date(rng, year + rng.randint(0, 1)), "status": "current", "supersedes": None,
               "references": [], "summary": summary.format(p=name, n=rng.randint(3, 40))}
        # documents in a project often cite an earlier one from the same project
        if new_docs and rng.random() < 0.6:
            doc["references"].append(rng.choice(new_docs)["id"])
        data["documents"].append(doc)
        new_docs.append(doc)
    # the last document cites the base company's main document on the same subject
    new_docs[-1]["references"].append(archetype["cites"])

    # sometimes the plan was rewritten: keep the old draft and mark it superseded
    if rng.random() < 0.3:
        newer = new_docs[0]
        old = dict(newer, id="DOC-%03d" % (len(data["documents"]) + 1), title=newer["title"] + " (earlier draft)",
                   status="superseded", tokens=rng.randint(10, newer["tokens"] // 100) * 100, references=[],
                   created=random_date(rng, year - 1),
                   summary="Earlier version of the %s, replaced after review." % newer["title"])
        data["documents"].append(old)
        newer["supersedes"] = old["id"]
        new_docs.append(old)

    owner_staff = [e["id"] for e in data["employees"] if e["department"] == owner]
    data["decisions"].append({
        "id": "DEC-%02d" % (len(data["decisions"]) + 1), "name": "Approve the %s scope" % name,
        "date": random_date(rng, year), "clearance": rng.choice([2, 2, 3]), "responsible": [owner_staff[0]],
        "projects": [project_id], "supporting_documents": [d["id"] for d in new_docs[:2]],
        "description": "Go-ahead for %s with the scope in its first plan." % name,
        "rationale": "Fits the %s roadmap and reuses work from %s." % (owner, anchor),
        "consequences": "Staff from %s assigned for the project." % ", ".join(author_departments)})


def scaled_dataset(target_documents: int, seed: int) -> dict:
    rng = random.Random(seed)
    data = base_dataset()
    data["version"] = "scaled_%d" % target_documents
    kinds = sorted(cd.ARCHETYPES)
    departments = sorted(cd.ROLES)
    count = 0
    while len(data["documents"]) < target_documents:
        # a new hire every other project keeps the people-to-work ratio about the same
        if count % 2 == 0:
            department = departments[count % len(departments)]
            data["employees"].append({
                "id": "EMP-%02d" % (len(data["employees"]) + 1),
                "name": cd.FIRST_NAMES[count % 20] + " " + cd.LAST_NAMES[count * 7 % 20],
                "role": cd.ROLES[department], "department": department, "authorization": rng.choice([1, 2, 2, 3]),
                "expertise": [cd.DEPARTMENT_EXPERTISE[department]], "projects": []})
        project_id = "PRJ-%02d" % (len(data["projects"]) + 1)
        add_project(data, rng, kinds[count % len(kinds)], cd.PROJECT_NAMES[count % len(cd.PROJECT_NAMES)], project_id)
        count += 1
    for project in data["projects"]:
        project.pop("kind", None)
    data["relationships"] = build_relationships(data)
    return data


# ground truth, computed by brute force from the graph and metadata (independent of A* and beam search)

def minimal_covers(actions: dict, requirements: frozenset) -> list[frozenset]:
    # every set of documents that covers all requirements with no document that could be dropped.
    # depth-first: take the first uncovered requirement and branch on every document covering it.
    # a branch stops once an already-chosen document isn't needed, since more documents can't make it needed again.
    found = set()

    def all_needed(chosen):
        for doc_id in chosen:
            others = frozenset()
            for other in chosen:
                if other != doc_id:
                    others = others | actions[other][1]
            if actions[doc_id][1] <= others:
                return False
        return True

    def extend(chosen, covered):
        if covered >= requirements:
            found.add(frozenset(chosen))
            return
        need = sorted(requirements - covered)[0]
        for doc_id in sorted(actions):
            if need in actions[doc_id][1] and doc_id not in chosen and all_needed(chosen + [doc_id]):
                extend(chosen + [doc_id], covered | actions[doc_id][1])

    extend([], frozenset())
    return list(found)


def task_ground_truth(graph: nx.DiGraph, task: dict, clearance: int, max_hops: int = DEFAULT_MAX_HOPS) -> dict:
    requirements = frozenset(task["requirements"])
    discovered = discover_documents(graph, task["start"], clearance, max_hops)
    actions = task_documents(graph, discovered, requirements)
    everything = task_documents(graph, discover_documents(graph, task["start"], MAX_CLEARANCE, max_hops), requirements)
    missing = sorted(r for r in requirements if not any(r in covers for _, covers in actions.values()))

    def cost(cover):
        return sum(actions[d][0] for d in cover)

    covers = minimal_covers(actions, requirements) if not missing else []
    covers.sort(key=lambda c: (cost(c), sorted(c)))
    essential = sorted(frozenset.intersection(*covers)) if covers else []
    # redundant: another discovered document covers at least the same requirements for no more tokens
    redundant = []
    for doc_id, (tokens, doc_covers) in actions.items():
        for other, (other_tokens, other_covers) in actions.items():
            if other != doc_id and other_covers >= doc_covers and (other_tokens, other) < (tokens, doc_id):
                redundant.append(doc_id)
                break
    return {
        "task": task["id"], "clearance": clearance, "max_hops": max_hops,
        "start_accessible": graph.nodes[task["start"]]["clearance"] <= clearance,
        "discovered_documents": sorted(discovered),
        "relevant_documents": sorted(actions),
        "unnecessary_documents": sorted(d for d in discovered if d not in actions),
        "documents_by_requirement": {r: sorted(d for d in actions if r in actions[d][1]) for r in sorted(requirements)},
        "missing_requirements": missing,
        "achievable": not missing,
        "withheld_relevant_documents": sorted(d for d in everything if d not in actions),
        "optimal_cost": cost(covers[0]) if covers else None,
        "optimal_documents": sorted(covers[0]) if covers else [],
        "number_of_minimal_covers": len(covers),
        "cheapest_covers": [{"documents": sorted(c), "cost": cost(c)} for c in covers[:5]],
        "essential_documents": essential,
        "relevant_not_essential": sorted(d for d in actions if d not in essential),
        "redundant_documents": sorted(redundant),
    }


def all_ground_truth(data: dict) -> list[dict]:
    graph = build_graph(data)
    result = []
    for task in data["tasks"]:
        for clearance in range(MIN_CLEARANCE, MAX_CLEARANCE + 1):
            result.append(task_ground_truth(graph, task, clearance))
    return result


# validation

# (list, field, type it must point to); fields holding a list are checked entry by entry
REFERENCES = [
    ("employees", "department", "department"), ("employees", "projects", "project"), ("employees", "expertise", "topic"),
    ("projects", "owner", "department"), ("projects", "participants", "department"),
    ("projects", "depends_on", "project"), ("projects", "related", "project"),
    ("decisions", "projects", "project"), ("decisions", "responsible", "employee"),
    ("decisions", "supporting_documents", "document"),
    ("documents", "author", "employee"), ("documents", "department", "department"),
    ("documents", "projects", "project"), ("documents", "topics", "topic"),
    ("documents", "supersedes", "document"), ("documents", "references", "document"),
    ("tasks", "start", None), ("tasks", "requirements", "topic"),
]


def validate(data: dict) -> list[str]:
    problems = []
    kind_of = {}
    for list_name, node_type in ENTITY_LISTS.items():
        for entity in data[list_name]:
            if entity["id"] in kind_of:
                problems.append("duplicate id " + entity["id"])
            kind_of[entity["id"]] = node_type

    for list_name, field_name, wanted in REFERENCES:
        for entity in data[list_name]:
            refs = entity[field_name]
            if not isinstance(refs, list):
                refs = [refs] if refs else []
            for ref in refs:
                if ref not in kind_of:
                    problems.append("%s.%s points to missing %s" % (entity["id"], field_name, ref))
                elif wanted and kind_of[ref] != wanted:
                    problems.append("%s.%s points to a %s, not a %s" % (entity["id"], field_name, kind_of[ref], wanted))

    for entity in data["employees"] + data["projects"] + data["decisions"] + data["documents"]:
        level = entity.get("authorization", entity.get("clearance"))
        if level not in (1, 2, 3, 4):
            problems.append(entity["id"] + " has an invalid clearance")
    by_id = {d["id"]: d for d in data["documents"]}
    for doc in data["documents"]:
        if not isinstance(doc["tokens"], int) or doc["tokens"] <= 0:
            problems.append(doc["id"] + " has a non-positive token count")
        if not doc["topics"] or doc["type"] not in DOCUMENT_TYPES or doc["status"] not in STATUSES:
            problems.append(doc["id"] + " has missing topics or an unknown type or status")
        if len(doc["summary"]) < 60:
            problems.append(doc["id"] + " has a thin summary")
        older = by_id.get(doc["supersedes"])
        if older and (older["created"] >= doc["created"] or older["status"] not in ("superseded", "outdated")):
            problems.append(doc["id"] + " supersedes a document that isn't older or isn't marked old")
        date.fromisoformat(doc["created"])

    seen = set()
    for rel in data["relationships"]:
        pair = (kind_of.get(rel["source"]), kind_of.get(rel["target"]))
        if pair not in RELATION_TYPES.get(rel["type"], []):
            problems.append("%s %s -> %s connects the wrong entity types" % (rel["type"], rel["source"], rel["target"]))
        key = (rel["source"], rel["target"], rel["type"])
        if key in seen:
            problems.append("duplicate relationship %s" % (key,))
        seen.add(key)
    return problems


def check_task_variety(truth: list[dict]) -> list[str]:
    # the benchmark needs tasks solvable at clearance 1 and tasks that are impossible somewhere
    problems = []
    if not any(t["achievable"] for t in truth if t["clearance"] == 1):
        problems.append("no task is achievable at clearance 1")
    if all(t["achievable"] for t in truth):
        problems.append("no task is impossible at any clearance")
    return problems


# report

def summary_lines(data: dict) -> list[str]:
    graph = build_graph(data)
    counts = {}
    for rel in data["relationships"]:
        counts[rel["type"]] = counts.get(rel["type"], 0) + 1
    topic_links = counts["covers"] + counts["expert_in"]
    # connectivity of the organization itself, without the topic hubs
    org = graph.subgraph([n for n in graph if graph.nodes[n]["type"] != "topic"]).to_undirected()
    components = [len(c) for c in nx.connected_components(org)]
    tokens = sorted(d["tokens"] for d in data["documents"])
    levels = [sum(1 for d in data["documents"] if d["clearance"] == c) for c in range(1, 5)]
    return [
        "%d nodes: %s" % (graph.number_of_nodes(), ", ".join("%d %ss" % (len(data[k]), t) for k, t in ENTITY_LISTS.items())),
        "%d relationships = %d organizational + %d topic links (covers, expert_in)"
        % (len(data["relationships"]), len(data["relationships"]) - topic_links, topic_links),
        "by type: " + ", ".join("%s %d" % kv for kv in sorted(counts.items())),
        "connected components without topics: %d (sizes %s); mean degree %.1f; average distance %.2f hops"
        % (len(components), sorted(components, reverse=True), 2 * org.number_of_edges() / org.number_of_nodes(),
           nx.average_shortest_path_length(org) if len(components) == 1 else float("nan")),
        "documents on several projects: %d, on several topics: %d; decisions with several supporting documents: %d"
        % (sum(len(d["projects"]) > 1 for d in data["documents"]), sum(len(d["topics"]) > 1 for d in data["documents"]),
           sum(len(d["supporting_documents"]) > 1 for d in data["decisions"])),
        "tokens per document: min %d, median %d, max %d; documents by clearance 1-4: %s"
        % (tokens[0], tokens[len(tokens) // 2], tokens[-1], levels),
    ]


def report(datasets: dict, truth: list[dict], problems: dict) -> str:
    data = datasets["base"]
    lines = ["KNOWLEDGE BASE REPORT (made by build_dataset.py; the company and all its data are fictional)", "",
             "%s (%s). %s" % (data["company"]["name"], data["company"]["industry"], data["company"]["description"]), ""]
    for dep in data["departments"]:
        members = ", ".join(e["name"] for e in data["employees"] if e["department"] == dep["id"])
        owns = ", ".join(p["name"] for p in data["projects"] if p["owner"] == dep["id"]) or "none"
        lines.append("%s %s: %s Members: %s. Owns: %s." % (dep["id"], dep["name"], dep["description"], members, owns))
    for name, dataset in datasets.items():
        lines += ["", "Dataset %s (%d documents)" % (name, len(dataset["documents"]))]
        lines += ["  " + line for line in summary_lines(dataset)]
        lines.append("  validation: " + ("no problems found" if not problems[name] else "; ".join(problems[name])))
    lines += ["", "Benchmark tasks (base dataset, discovery radius %d hops)" % DEFAULT_MAX_HOPS]
    for task in data["tasks"]:
        lines.append("%s %s, start %s: %s" % (task["id"], task["name"], task["start"], task["description"]))
        lines.append("  requirements: " + ", ".join(task["requirements"]))
        for t in truth:
            if t["task"] != task["id"]:
                continue
            if t["achievable"]:
                result = "achievable; optimal %d tokens = %s; %d relevant documents, %d minimal covers, %d withheld" % (
                    t["optimal_cost"], " + ".join(t["optimal_documents"]), len(t["relevant_documents"]),
                    t["number_of_minimal_covers"], len(t["withheld_relevant_documents"]))
            elif not t["start_accessible"]:
                result = "impossible: the starting entity needs higher clearance"
            else:
                result = "impossible: nothing reachable covers %s (%d relevant documents withheld)" % (
                    ", ".join(t["missing_requirements"]), len(t["withheld_relevant_documents"]))
            lines.append("  clearance %d: %s" % (t["clearance"], result))
    return "\n".join(lines) + "\n"


def main():
    os.makedirs("data", exist_ok=True)
    datasets = {"base": base_dataset()}
    for size in SCALED_SIZES:
        datasets[str(size)] = scaled_dataset(size, seed=size)
    problems = {}
    truths = {}
    for name, dataset in datasets.items():
        truths[name] = all_ground_truth(dataset)
        problems[name] = validate(dataset) + check_task_variety(truths[name])
        with open("data/company_%s.json" % name, "w") as f:
            json.dump(dataset, f, indent=1)
        with open("data/ground_truth_%s.json" % name, "w") as f:
            json.dump(truths[name], f, indent=1)
    text = report(datasets, truths["base"], problems)
    with open("data/dataset_report.txt", "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
