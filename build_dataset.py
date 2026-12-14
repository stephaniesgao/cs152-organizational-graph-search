# builds everything in data/ from company_data.py:
# the base company, bigger versions (100/150/200 documents), the answer key for every task, and a report.
# run with: python build_dataset.py

import copy
import json
import random
from datetime import date

import networkx as nx

import company_data as cd
from candidates import MAX_HOPS, discover_documents, task_documents
from graph import ENTITY_LISTS, build_graph

DOCUMENT_TYPES = ["project_report", "technical_documentation", "meeting_notes", "research_report",
                  "project_retrospective", "financial_analysis", "customer_feedback_report",
                  "decision_record", "security_review", "internal_policy", "incident_postmortem"]
STATUSES = ["current", "outdated", "superseded", "draft"]

# which types of things each relationship can connect, as (from, to)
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

def add_relation(relations, seen, source, target, kind, reason=None):
    # related_to and collaborates_with go both ways, so A-B and B-A are the same link
    key = (source, target, kind)
    if kind in ["related_to", "collaborates_with"]:
        key = (min(source, target), max(source, target), kind)
    if key not in seen:
        seen.add(key)
        relation = {"source": source, "target": target, "type": kind}
        if reason:
            relation["description"] = reason
        relations.append(relation)


def build_relationships(data):
    relations = []
    seen = set()
    for emp in data["employees"]:
        add_relation(relations, seen, emp["id"], emp["department"], "member_of")
        for project in emp["projects"]:
            add_relation(relations, seen, emp["id"], project, "contributes_to")
        for topic in emp["expertise"]:
            add_relation(relations, seen, emp["id"], topic, "expert_in")
    for project in data["projects"]:
        add_relation(relations, seen, project["id"], project["owner"], "owned_by")
        for dep in project["participants"]:
            add_relation(relations, seen, dep, project["id"], "contributes_to")
        for other in project["depends_on"]:
            add_relation(relations, seen, project["id"], other, "depends_on")
        for other in project["related"]:
            add_relation(relations, seen, project["id"], other, "related_to")
    for decision in data["decisions"]:
        for person in decision["responsible"]:
            add_relation(relations, seen, decision["id"], person, "decided_by")
        for project in decision["projects"]:
            add_relation(relations, seen, decision["id"], project, "related_to")
        for doc in decision["supporting_documents"]:
            add_relation(relations, seen, doc, decision["id"], "supports")
    for doc in data["documents"]:
        add_relation(relations, seen, doc["id"], doc["author"], "authored_by")
        for i in range(len(doc["projects"])):
            # the first project is the one that made the document, the others just use it
            if i == 0:
                add_relation(relations, seen, doc["id"], doc["projects"][i], "produced_by")
            else:
                add_relation(relations, seen, doc["id"], doc["projects"][i], "related_to")
        for topic in doc["topics"]:
            add_relation(relations, seen, doc["id"], topic, "covers")
        if doc["supersedes"]:
            add_relation(relations, seen, doc["id"], doc["supersedes"], "supersedes")
        for other in doc["references"]:
            add_relation(relations, seen, doc["id"], other, "references")
    for source, target, reason in data["collaborations"]:
        add_relation(relations, seen, source, target, "collaborates_with", reason)
    return relations


def base_dataset():
    data = {"version": "base", "company": cd.COMPANY, "clearance_levels": cd.CLEARANCE_LEVELS,
            "topics": cd.TOPICS, "departments": cd.DEPARTMENTS, "employees": cd.EMPLOYEES,
            "projects": cd.PROJECTS, "decisions": cd.DECISIONS, "documents": cd.DOCUMENTS,
            "collaborations": [list(c) for c in cd.COLLABORATIONS], "tasks": cd.TASKS}
    data = copy.deepcopy(data)  # so the bigger versions don't change the original lists
    data["relationships"] = build_relationships(data)
    return data


# bigger versions: more projects of the same kinds, using the templates in company_data.py

def random_date(rng, year):
    return date(year, rng.randint(1, 12), rng.randint(1, 28)).isoformat()


def add_project(data, rng, kind, name, project_id):
    template = cd.ARCHETYPES[kind]
    owner = template["owner"]
    departments = []
    for doc_template in template["docs"]:
        if doc_template[2] not in departments:
            departments.append(doc_template[2])
    year = rng.randint(2023, 2025)
    status = rng.choice(["completed", "completed", "in_progress", "planned", "cancelled"])
    anchor = rng.choice(template["anchor"])  # the base project it builds on
    related = []
    for project in data["projects"]:
        if project.get("kind") == kind and rng.random() < 0.3:
            related.append(project["id"])
    start = "%d-%02d" % (year, rng.randint(1, 12))
    end = None
    if status not in ["planned", "in_progress"]:
        end = "%d-%02d" % (year + 1, rng.randint(1, 12))
    clearance = 1
    if rng.random() >= 0.85:
        clearance = 2
    data["projects"].append({
        "id": project_id, "name": name, "owner": owner, "kind": kind,
        "participants": [d for d in departments if d != owner], "related": related[:1],
        "depends_on": [anchor], "status": status, "start": start, "end": end, "clearance": clearance,
        "description": "%s project owned by %s that builds on %s." % (kind.capitalize(), owner, anchor)})

    new_docs = []
    for title, doc_type, author_dep, topics, (low, high), clearance, summary in template["docs"]:
        author = rng.choice([e for e in data["employees"] if e["department"] == author_dep])
        if project_id not in author["projects"]:
            author["projects"].append(project_id)
        # most documents keep their usual clearance, some go one level up or down
        clearance = clearance + rng.choice([0, 0, 0, 0, -1, 1])
        clearance = max(1, min(4, clearance))
        tokens = rng.randint(low // 100, high // 100) * 100
        created = random_date(rng, year + rng.randint(0, 1))
        doc = {"id": "DOC-%03d" % (len(data["documents"]) + 1), "title": title.format(p=name), "type": doc_type,
               "author": author["id"], "department": author_dep, "projects": [project_id], "topics": list(topics),
               "tokens": tokens, "clearance": clearance, "created": created, "status": "current",
               "supersedes": None, "references": [], "summary": summary.format(p=name, n=rng.randint(3, 40))}
        # documents often cite an earlier document from the same project
        if new_docs and rng.random() < 0.6:
            doc["references"].append(rng.choice(new_docs)["id"])
        data["documents"].append(doc)
        new_docs.append(doc)
    # the last one cites the main base document on the same subject
    new_docs[-1]["references"].append(template["cites"])

    # sometimes there's an old draft that got replaced
    if rng.random() < 0.3:
        newer = new_docs[0]
        old = dict(newer)
        old["id"] = "DOC-%03d" % (len(data["documents"]) + 1)
        old["title"] = newer["title"] + " (earlier draft)"
        old["status"] = "superseded"
        old["tokens"] = rng.randint(10, newer["tokens"] // 100) * 100
        old["references"] = []
        old["created"] = random_date(rng, year - 1)
        old["summary"] = "Earlier version of the %s, replaced after review." % newer["title"]
        data["documents"].append(old)
        newer["supersedes"] = old["id"]
        new_docs.append(old)

    decided_by = [e["id"] for e in data["employees"] if e["department"] == owner][0]
    decision_date = random_date(rng, year)
    data["decisions"].append({
        "id": "DEC-%02d" % (len(data["decisions"]) + 1), "name": "Approve the %s scope" % name,
        "date": decision_date, "clearance": rng.choice([2, 2, 3]), "responsible": [decided_by],
        "projects": [project_id], "supporting_documents": [new_docs[0]["id"], new_docs[1]["id"]],
        "description": "Go-ahead for %s with the scope in its first plan." % name,
        "rationale": "Fits the %s roadmap and reuses work from %s." % (owner, anchor),
        "consequences": "Staff from %s assigned for the project." % ", ".join(departments)})


def scaled_dataset(target, seed):
    rng = random.Random(seed)
    data = base_dataset()
    data["version"] = "scaled_%d" % target
    kinds = sorted(cd.ARCHETYPES)
    departments = sorted(cd.ROLES)
    count = 0
    while len(data["documents"]) < target:
        # hire someone every other project so there are enough people for the work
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


# answer key: the cheapest package for each task is worked out by brute force, without A* or beam search.
# it still uses the same discovery (candidates.py) to decide which documents are available, so it checks
# the document selection, not the graph walk. it's about the modeled topics and token costs, not about
# what the documents would really say

def still_needed(documents, chosen):
    # True if every chosen document covers something the others don't
    for doc_id in chosen:
        others = set()
        for other in chosen:
            if other != doc_id:
                others |= documents[other]
        if documents[doc_id] <= others:
            return False
    return True


def minimal_covers(documents, requirements, chosen=None, covered=frozenset()):
    # every set of documents that covers all the requirements where no document could be dropped.
    # documents = {doc_id: requirements it covers}. picks the first missing requirement and tries
    # every document covering it. stops early once a chosen document isn't needed anymore.
    # why it finds all of them: take any minimal cover C. the missing requirement is covered by some
    # document in C, and we try all of them. any part of C still passes still_needed (each document in C
    # covers something the others in C don't, so also something the others in the part don't).
    # so we never prune on the way to C, and we stop exactly when we reach C.
    # with positive costs the cheapest package is always a minimal cover (dropping a document saves tokens),
    # so the cheapest minimal cover is the optimum
    if chosen is None:
        chosen = []
    if requirements <= covered:
        return [frozenset(chosen)]
    need = min(requirements - covered)  # first missing requirement, alphabetically
    result = []
    for doc_id in sorted(documents):
        if need in documents[doc_id] and doc_id not in chosen and still_needed(documents, chosen + [doc_id]):
            for cover in minimal_covers(documents, requirements, chosen + [doc_id], covered | documents[doc_id]):
                if cover not in result:
                    result.append(cover)
    return result


def task_answer_key(graph, task, clearance):
    requirements = frozenset(task["requirements"])
    discovered = discover_documents(graph, task["start"], clearance)
    tokens = {}
    covers = {}
    for doc_id, (doc_tokens, topics) in task_documents(graph, discovered, requirements).items():
        tokens[doc_id] = doc_tokens
        covers[doc_id] = topics & requirements
    everything = task_documents(graph, discover_documents(graph, task["start"], 4), requirements)

    by_requirement = {}
    missing = []
    for req in sorted(requirements):
        by_requirement[req] = sorted(d for d in covers if req in covers[d])
        if not by_requirement[req]:
            missing.append(req)

    options = []
    if not missing:
        for cover in minimal_covers(covers, requirements):
            options.append((sum(tokens[d] for d in cover), sorted(cover)))
        options.sort()
    in_every_cover = []  # documents that are part of every minimal package
    for doc_id in sorted(covers):
        if options and all(doc_id in docs for cost, docs in options):
            in_every_cover.append(doc_id)
    # dominated: another eligible document covers the same required topics or more, for fewer tokens
    # (ties broken by id). that's about the modeled topics and costs, not the real contents
    dominated = []
    for doc_id in covers:
        for other in covers:
            covers_as_much = covers[other] >= covers[doc_id]
            cheaper = (tokens[other], other) < (tokens[doc_id], doc_id)
            if other != doc_id and covers_as_much and cheaper:
                dominated.append(doc_id)
                break

    return {
        "task": task["id"], "clearance": clearance, "max_hops": MAX_HOPS,
        "start_accessible": graph.nodes[task["start"]]["clearance"] <= clearance,
        "discovered_documents": sorted(discovered),
        # eligible = discovered, current, and covering at least one required topic
        "eligible_documents": sorted(covers),
        # discovered but not eligible: covers no required topic, or is outdated/superseded
        "ineligible_documents": sorted(d for d in discovered if d not in covers),
        "documents_by_requirement": by_requirement,
        "missing_requirements": missing,
        "achievable": len(missing) == 0,
        # eligible at clearance 4 from the same start but not discovered at this clearance. the
        # document itself might not be restricted, the route to it might go through something that is
        "not_reachable_at_this_clearance": sorted(d for d in everything if d not in covers),
        "optimal_cost": options[0][0] if options else None,
        "optimal_documents": options[0][1] if options else [],
        "number_of_minimal_covers": len(options),
        "cheapest_covers": [{"documents": docs, "cost": cost} for cost, docs in options[:5]],
        "in_every_minimal_cover": in_every_cover,
        "dominated_documents": sorted(dominated),
    }


def answer_key(data):
    graph = build_graph(data)
    result = []
    for task in data["tasks"]:
        for clearance in [1, 2, 3, 4]:
            result.append(task_answer_key(graph, task, clearance))
    return result


# checking the data

# (list, field, what it has to point to). None means anything that exists
REFERENCES = [
    ("employees", "department", "department"), ("employees", "projects", "project"),
    ("employees", "expertise", "topic"),
    ("projects", "owner", "department"), ("projects", "participants", "department"),
    ("projects", "depends_on", "project"), ("projects", "related", "project"),
    ("decisions", "projects", "project"), ("decisions", "responsible", "employee"),
    ("decisions", "supporting_documents", "document"),
    ("documents", "author", "employee"), ("documents", "department", "department"),
    ("documents", "projects", "project"), ("documents", "topics", "topic"),
    ("documents", "supersedes", "document"), ("documents", "references", "document"),
    ("tasks", "start", None), ("tasks", "requirements", "topic"),
]


def validate(data):
    problems = []
    kind_of = {}
    for list_name, node_type in ENTITY_LISTS.items():
        for entity in data[list_name]:
            if entity["id"] in kind_of:
                problems.append("duplicate id " + entity["id"])
            kind_of[entity["id"]] = node_type

    for list_name, field, wanted in REFERENCES:
        for entity in data[list_name]:
            refs = entity[field]
            if not isinstance(refs, list):
                refs = [refs] if refs else []
            for ref in refs:
                if ref not in kind_of:
                    problems.append(entity["id"] + " " + field + " points to missing " + ref)
                elif wanted is not None and kind_of[ref] != wanted:
                    problems.append(entity["id"] + " " + field + " should point to a " + wanted)

    # an employee's authorization (what they can see) is a different thing from the clearance
    # needed to see something, so they're checked separately
    for emp in data["employees"]:
        if emp["authorization"] not in [1, 2, 3, 4] or "clearance" in emp:
            problems.append(emp["id"] + " has a bad authorization")
    for entity in data["projects"] + data["decisions"] + data["documents"]:
        if entity["clearance"] not in [1, 2, 3, 4]:
            problems.append(entity["id"] + " has a bad clearance")
    docs_by_id = {doc["id"]: doc for doc in data["documents"]}
    for doc in data["documents"]:
        if not isinstance(doc["tokens"], int) or doc["tokens"] <= 0:
            problems.append(doc["id"] + " has a bad token count")
        if not doc["topics"] or doc["type"] not in DOCUMENT_TYPES or doc["status"] not in STATUSES:
            problems.append(doc["id"] + " has no topics or a bad type or status")
        if len(doc["summary"]) < 60:
            problems.append(doc["id"] + " has a very short summary")
        older = docs_by_id.get(doc["supersedes"])
        if older and (older["created"] >= doc["created"] or older["status"] not in ["superseded", "outdated"]):
            problems.append(doc["id"] + " replaces a document that isn't older or isn't marked as old")

    seen = set()
    type_of_pair = {}
    covers_links = set()
    for rel in data["relationships"]:
        pair = (kind_of.get(rel["source"]), kind_of.get(rel["target"]))
        if pair not in RELATION_TYPES.get(rel["type"], []):
            problems.append(rel["type"] + " can't connect " + rel["source"] + " and " + rel["target"])
        if (rel["source"], rel["target"], rel["type"]) in seen:
            problems.append("duplicate relationship " + rel["source"] + " " + rel["type"] + " " + rel["target"])
        seen.add((rel["source"], rel["target"], rel["type"]))
        # the graph is a DiGraph, which keeps one edge per (source, target). a second relationship
        # between the same two things in the same direction would silently replace the first
        key = (rel["source"], rel["target"])
        if key in type_of_pair and type_of_pair[key] != rel["type"]:
            problems.append(rel["source"] + " -> " + rel["target"] + " has two relationship types")
        type_of_pair[key] = rel["type"]
        if rel["type"] == "covers":
            covers_links.add(key)
    # the covers links have to match the documents' topic lists
    topic_pairs = set()
    for doc in data["documents"]:
        for topic in doc["topics"]:
            topic_pairs.add((doc["id"], topic))
    if topic_pairs != covers_links:
        problems.append("covers relationships don't match the documents' topics")
    return problems


# report

def describe(data):
    graph = build_graph(data)
    counts = {}
    for rel in data["relationships"]:
        counts[rel["type"]] = counts.get(rel["type"], 0) + 1
    topic_links = counts["covers"] + counts["expert_in"]
    # connectivity without the topic nodes
    org = graph.subgraph([n for n in graph if graph.nodes[n]["type"] != "topic"]).to_undirected()
    parts = nx.number_connected_components(org)
    tokens = sorted(doc["tokens"] for doc in data["documents"])
    relationships = len(data["relationships"])
    lines = ["  %d nodes, %d relationships (%d organizational, %d topic links)"
             % (graph.number_of_nodes(), relationships, relationships - topic_links, topic_links)]
    for list_name in ENTITY_LISTS:
        lines.append("  %s: %d" % (list_name, len(data[list_name])))
    lines.append("  relationships by type: " + ", ".join("%s %d" % (k, counts[k]) for k in sorted(counts)))
    if parts == 1:
        lines.append("  without topics the company is one connected piece, average distance %.2f hops"
                     % nx.average_shortest_path_length(org))
    else:
        lines.append("  without topics the company is in %d pieces" % parts)
    lines.append("  tokens per document: min %d, median %d, max %d" % (tokens[0], tokens[len(tokens) // 2], tokens[-1]))
    for level in [1, 2, 3, 4]:
        count = 0
        for doc in data["documents"]:
            if doc["clearance"] == level:
                count += 1
        lines.append("  documents at clearance %d: %d" % (level, count))
    return lines


def main():
    datasets = {"base": base_dataset()}
    for size in [100, 150, 200]:
        datasets[str(size)] = scaled_dataset(size, seed=size)

    base = datasets["base"]
    lines = ["KNOWLEDGE BASE REPORT (made by build_dataset.py, the company and everything in it is made up)", "",
             base["company"]["name"] + ": " + base["company"]["description"], ""]
    for dep in base["departments"]:
        members = [e["name"] for e in base["employees"] if e["department"] == dep["id"]]
        lines.append(dep["id"] + " " + dep["name"] + ": " + dep["description"] + " Members: " + ", ".join(members))

    for name, data in datasets.items():
        key = answer_key(data)
        problems = validate(data)
        if not any(t["achievable"] for t in key if t["clearance"] == 1):
            problems.append("no task can be done at clearance 1")
        if all(t["achievable"] for t in key):
            problems.append("every task can be done at every clearance")
        with open("data/company_" + name + ".json", "w") as f:
            json.dump(data, f, indent=1)
        with open("data/ground_truth_" + name + ".json", "w") as f:
            json.dump(key, f, indent=1)
        lines += ["", "Dataset " + name + " (%d documents)" % len(data["documents"])]
        lines += describe(data)
        lines.append("  validation: " + ("no problems found" if not problems else "; ".join(problems)))

    lines += ["", "Benchmark tasks (base company, %d hops)" % MAX_HOPS]
    for task in base["tasks"]:
        lines.append(task["id"] + ", start " + task["start"] + ": " + task["description"])
        lines.append("  needs: " + ", ".join(task["requirements"]))
        for t in answer_key(base):
            if t["task"] != task["id"]:
                continue
            if t["achievable"]:
                result = "possible, cheapest is %d tokens (%s), %d ways to do it" % (
                    t["optimal_cost"], " + ".join(t["optimal_documents"]), t["number_of_minimal_covers"])
            elif not t["start_accessible"]:
                result = "impossible, can't see the starting point"
            else:
                result = "impossible, nothing reachable covers " + ", ".join(t["missing_requirements"])
            lines.append("  clearance %d: %s" % (t["clearance"], result))

    with open("data/dataset_report.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
