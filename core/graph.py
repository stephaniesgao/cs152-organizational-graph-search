# Loads a kb (a JSON file from build_dataset.py) into a NetworkX graph

import json

import networkx as nx  # https://networkx.org/documentation/stable/reference/classes/digraph.html

# The lists in the JSON file and the node type for each
ENTITY_LISTS = {"departments": "department", "employees": "employee", "projects": "project",
                "decisions": "decision", "documents": "document", "topics": "topic"}


def load_dataset(path):
    with open(path) as f:
        return json.load(f)


def build_graph(data):
    graph = nx.DiGraph()
    for list_name, node_type in ENTITY_LISTS.items():
        for entity in data[list_name]:
            graph.add_node(entity["id"], **entity)
            graph.nodes[entity["id"]]["type"] = node_type
            graph.nodes[entity["id"]]["label"] = entity.get("title", entity.get("name"))
            # Departments, people and topics don't have a clearance, everyone can see them
            # An employee's "authorization" (what they could see) is a separate field and isn't used here
            graph.nodes[entity["id"]]["clearance"] = entity.get("clearance", 1)
            if node_type == "document":
                graph.nodes[entity["id"]]["topics"] = frozenset(entity["topics"])
    for rel in data["relationships"]:
        graph.add_edge(rel["source"], rel["target"], type=rel["type"])
    return graph


def load_graph(path):
    return build_graph(load_dataset(path))


def link_arrow(graph, a, b):
    '''
    How to show the step from a to b: Relationships have a direction but discovery can walk them either way, so a step against the direction is drawn backwards so like:
        - DOC-1 --[authored_by]--> EMP-1 (walking with the relationship)
        - EMP-1 <--[authored_by]-- DOC-1 (walking against it)
    '''
    if graph.has_edge(a, b):
        return "--[" + graph.edges[a, b]["type"] + "]-->"
    return "<--[" + graph.edges[b, a]["type"] + "]--"
