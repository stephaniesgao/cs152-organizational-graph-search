"""Interactive command-line demo: search the organizational graph with A* or RRT.

Run with:  python main.py
"""

import time

from graph import CLEARANCE_NAMES, build_org_graph, can_access
from search import (
    astar,
    choose_landmarks,
    compute_landmark_distances,
    make_landmark_heuristic,
    rrt,
)


def show_entities(graph, names):
    print("\nOrganizational entities:")
    for number, name in enumerate(names, start=1):
        node = graph.nodes[name]
        level = CLEARANCE_NAMES[node["clearance"]]
        print(f"  {number:2d}. {name}  [{node['type']}, {level}]")


def ask_number(prompt, low, high):
    """Keep asking until the user types a whole number between low and high."""
    while True:
        answer = input(prompt).strip()
        if answer.isdigit() and low <= int(answer) <= high:
            return int(answer)
        print(f"  Please enter a number from {low} to {high}.")


def run_astar(graph, start, goal, clearance):
    print("\nA* heuristic:  1. h(n) = 0 (uniform-cost)   2. Landmark (ALT)")
    choice = ask_number("Choose heuristic: ", 1, 2)
    if choice == 1:
        return astar(graph, start, goal, clearance)
    # Preprocessing is timed separately: in practice it is done once per
    # clearance level and reused for many queries.
    prep_start = time.perf_counter()
    landmarks = choose_landmarks(graph, 4, clearance, seed=0)
    landmark_distances = compute_landmark_distances(graph, landmarks, clearance)
    prep_time = time.perf_counter() - prep_start
    heuristic = make_landmark_heuristic(landmark_distances, goal)
    print(f"  Landmarks: {', '.join(landmarks)}")
    print(f"  Landmark preprocessing time: {prep_time * 1000:.3f} ms (not included below)")
    return astar(graph, start, goal, clearance, heuristic=heuristic)


def run_rrt(graph, start, goal, clearance):
    seed = ask_number("Random seed (0-9999): ", 0, 9999)
    return rrt(graph, start, goal, clearance, max_iterations=1000,
               goal_sample_rate=0.1, random_seed=seed)


def print_result(graph, result, algorithm):
    print()
    if not result["found"]:
        print("No authorized path was found.")
        if algorithm == "RRT":
            print("(RRT may also fail when its iteration budget runs out; try another seed.)")
    else:
        print("Path found:")
        for step, node in enumerate(result["path"]):
            if step == 0:
                print(f"    {node}")
            else:
                relation = graph.edges[result["path"][step - 1], node]["relation"]
                # Edges are undirected, so show the relation label without an arrow.
                print(f"      --[{relation}]-- {node}")
        print(f"Path length (hops): {len(result['path']) - 1}")
        print(f"Path cost: {result['cost']}")

    print(f"Runtime: {result['runtime'] * 1000:.3f} ms")
    if algorithm == "A*":
        print(f"Nodes expanded: {result['nodes_expanded']}")
    else:
        print(f"Iterations used: {result['iterations']}")
        print(f"Tree vertices: {result['tree_size']}")
        print(f"BFS nodes visited by nearest-node queries: {result['bfs_nodes_visited']}")


def main():
    graph = build_org_graph()
    names = sorted(graph.nodes)
    print("Access-Constrained Search in an Organizational Knowledge Graph")

    while True:
        show_entities(graph, names)
        start = names[ask_number("\nStart entity number: ", 1, len(names)) - 1]
        goal = names[ask_number("Goal entity number: ", 1, len(names)) - 1]

        print("\nClearance levels: " + ", ".join(f"{k}={v}" for k, v in CLEARANCE_NAMES.items()))
        clearance = ask_number("Your clearance level (0-3): ", 0, 3)

        # Report permission problems clearly instead of just "no path".
        if not can_access(graph, start, clearance):
            print(f"\nAccess denied: '{start}' requires a higher clearance.")
        elif not can_access(graph, goal, clearance):
            print(f"\nAccess denied: '{goal}' requires a higher clearance.")
        else:
            print("\nAlgorithm:  1. A*   2. RRT (graph-adapted)")
            if ask_number("Choose algorithm: ", 1, 2) == 1:
                print_result(graph, run_astar(graph, start, goal, clearance), "A*")
            else:
                print_result(graph, run_rrt(graph, start, goal, clearance), "RRT")

        again = input("\nRun another search? (y/n): ").strip().lower()
        if again != "y":
            print("Goodbye.")
            break


if __name__ == "__main__":
    main()
