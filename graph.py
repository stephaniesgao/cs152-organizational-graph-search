# loads a knowledge-base JSON file (made by build_dataset.py) into a NetworkX graph

from __future__ import annotations

import json

import networkx as nx  # https://networkx.org/documentation/stable/reference/classes/digraph.html

# each list in the JSON and the node type its entries become
ENTITY_LISTS = {
    "departments": "department",
    "employees": "employee",
    "projects": "project",
    "decisions": "decision",
    "documents": "document",
    "topics": "topic",
}


def load_dataset(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def build_graph(dataset: dict) -> nx.DiGraph:
    graph = nx.DiGraph()
    for list_name, node_type in ENTITY_LISTS.items():
        for entity in dataset[list_name]:
            attributes = dict(entity)
            attributes["type"] = node_type
            # departments, employees and topics are visible to everyone; the rest carry a clearance
            attributes["clearance"] = entity.get("clearance", 1)
            if node_type == "document":
                attributes["topics"] = frozenset(entity["topics"])
            label = entity.get("title", entity.get("name"))
            attributes["label"] = label
            graph.add_node(entity["id"], **attributes)
    for rel in dataset["relationships"]:
        graph.add_edge(rel["source"], rel["target"], type=rel["type"],
                       description=rel.get("description", ""))
    return graph


def load_graph(path: str) -> nx.DiGraph:
    return build_graph(load_dataset(path))


def relation_between(graph: nx.DiGraph, a: str, b: str) -> str:
    # describes the edge between two neighbors in reading order, e.g. "authored_by" or "<- authored_by"
    if graph.has_edge(a, b):
        return graph.edges[a, b]["type"]
    return "<- " + graph.edges[b, a]["type"]
