# interactive demo, run with: python main.py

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
    # keeps asking until you type a valid number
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
    # timed separately since you'd normally do this once and reuse it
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


def print_result(graph, result, algorithm, start, goal, clearance):
    print()
    if not result["found"] and algorithm == "A*":
        # A* is complete, so this really means there is no route
        print("No authorized path exists: every route to the goal goes through a node")
        print("your clearance doesn't allow.")
    elif not result["found"]:
        # RRT running out of iterations doesn't prove there is no path, so check with A*
        print(f"RRT used all {result['iterations']} iterations without reaching the goal.")
        if astar(graph, start, goal, clearance)["found"]:
            print("A path DOES exist (A* found one), so RRT just ran out of budget. Try another seed.")
        else:
            print("A* confirms no authorized path exists, so RRT could never have found one.")
    else:
        print("Path found:")
        for step, node in enumerate(result["path"]):
            if step == 0:
                print(f"    {node}")
            else:
                relation = graph.edges[result["path"][step - 1], node]["relation"]
                # no arrow since edges go both ways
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

        # say exactly why if a node is off limits, instead of just "no path"
        if not can_access(graph, start, clearance):
            needed = CLEARANCE_NAMES[graph.nodes[start]["clearance"]]
            print(f"\nAccess denied: '{start}' needs {needed} clearance, so no search was run.")
        elif not can_access(graph, goal, clearance):
            needed = CLEARANCE_NAMES[graph.nodes[goal]["clearance"]]
            print(f"\nAccess denied: '{goal}' needs {needed} clearance, so no search was run.")
        else:
            print("\nAlgorithm:  1. A*   2. RRT (graph-adapted)")
            if ask_number("Choose algorithm: ", 1, 2) == 1:
                print_result(graph, run_astar(graph, start, goal, clearance), "A*", start, goal, clearance)
            else:
                print_result(graph, run_rrt(graph, start, goal, clearance), "RRT", start, goal, clearance)

        again = input("\nRun another search? (y/n): ").strip().lower()
        if again != "y":
            print("Goodbye.")
            break


if __name__ == "__main__":
    main()
