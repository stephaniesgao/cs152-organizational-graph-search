"""Access-constrained search: A* (with a landmark heuristic) and graph-adapted RRT.

Both algorithms only ever move through nodes the user is authorized to see
(graph.can_access / graph.authorized_neighbors), so restrictions are identical.

Canonical RRT (LaValle 1998) grows a tree in a continuous space: sample a random
point, find the nearest tree vertex (Euclidean distance), "steer" a small step
epsilon toward the sample, and keep the new vertex only if the step is
collision-free. Our adaptation to a graph:
  - continuous space        -> the set of authorized nodes
  - Euclidean distance      -> hop distance in the authorized subgraph (not plot coordinates)
  - steer by epsilon        -> move exactly one existing edge toward the sample
  - collision checking      -> authorization check (restricted nodes are obstacles)
Why this is not just randomized BFS/DFS: BFS/DFS pick the next node from a frontier
in a fixed order. RRT instead picks a random target anywhere in the space and grows
from whichever tree node is nearest to it. Tree nodes that border large unexplored
regions are nearest to more of the space, so they get chosen more often (the
"Voronoi bias"): the tree is pulled toward unexplored areas, and the direction of
growth is set by the samples, not by frontier order.
RRT's first path is generally NOT optimal; A* with an admissible heuristic is.
Complexity: each RRT iteration runs a BFS for the nearest node, O(V + E) in the worst
case, so RRT is O(max_iterations * (V + E)). A* with a consistent heuristic expands
each node at most once: O((V + E) log V).
"""

import heapq
import random
import time
from collections import deque

from graph import can_access, authorized_neighbors, path_cost


def reconstruct_path(parents, goal):
    """Follow parent links back from goal to the root (whose parent is None)."""
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parents[node]
    path.reverse()
    return path


# ---------------------------------------------------------------- A* search

def astar(graph, start, goal, user_clearance, heuristic=None):
    """A* over authorized nodes. heuristic=None means h = 0 (uniform-cost search)."""
    start_time = time.perf_counter()
    result = {"found": False, "path": None, "cost": None, "nodes_expanded": 0, "runtime": 0.0}

    # A user can never start from, or reach, a node they are not allowed to see.
    if not can_access(graph, start, user_clearance) or not can_access(graph, goal, user_clearance):
        result["runtime"] = time.perf_counter() - start_time
        return result

    if heuristic is None:
        def heuristic(node):
            return 0

    # Step 1: frontier initialization. Entries are (f, tie_counter, node);
    # the counter breaks ties in insertion order so nodes are never compared.
    counter = 0
    frontier = [(heuristic(start), counter, start)]
    g_score = {start: 0}
    parents = {start: None}
    closed = set()
    nodes_expanded = 0

    while frontier:
        # Step 2: node selection - take the entry with the smallest f = g + h.
        f, _, node = heapq.heappop(frontier)
        if node in closed:
            continue  # stale entry: this node was already expanded with a better g
        closed.add(node)

        # Step 3: goal check when popped (not when pushed), which guarantees optimality.
        if node == goal:
            # Step 6: path reconstruction.
            path = reconstruct_path(parents, goal)
            result["found"] = True
            result["path"] = path
            result["cost"] = g_score[goal]
            break

        nodes_expanded += 1
        # Step 4: neighbor expansion - only neighbors the user may access.
        for neighbor in authorized_neighbors(graph, node, user_clearance):
            # Never reopening closed nodes is safe because our heuristics
            # (h = 0 and landmarks) are consistent.
            if neighbor in closed:
                continue
            # Step 5: cost update - keep the cheaper way of reaching neighbor.
            new_g = g_score[node] + graph.edges[node, neighbor].get("weight", 1)
            if neighbor not in g_score or new_g < g_score[neighbor]:
                g_score[neighbor] = new_g
                parents[neighbor] = node
                counter += 1
                heapq.heappush(frontier, (new_g + heuristic(neighbor), counter, neighbor))

    result["nodes_expanded"] = nodes_expanded
    result["runtime"] = time.perf_counter() - start_time
    return result


# ------------------------------------------------- landmark (ALT) heuristic

def bfs_distances(graph, source, user_clearance):
    """Hop distance from source to every authorized node reachable from it.

    Hops equal true cost because all experiment edges have weight 1.
    """
    if not can_access(graph, source, user_clearance):
        return {}
    distances = {source: 0}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for neighbor in authorized_neighbors(graph, node, user_clearance):
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    return distances


def choose_landmarks(graph, num_landmarks, user_clearance, seed=0):
    """Farthest-point selection: spread landmarks out over the authorized subgraph."""
    authorized = sorted(n for n in graph.nodes if can_access(graph, n, user_clearance))
    if not authorized:
        return []
    rng = random.Random(seed)
    landmarks = [rng.choice(authorized)]
    # closest[n] = distance from n to its nearest chosen landmark.
    # Nodes unreachable from every landmark are treated as infinitely far,
    # so other components also get a landmark.
    closest = {}
    for n in authorized:
        closest[n] = float("inf")
    while len(landmarks) < min(num_landmarks, len(authorized)):
        newest = bfs_distances(graph, landmarks[-1], user_clearance)
        for n in authorized:
            if n in newest and newest[n] < closest[n]:
                closest[n] = newest[n]
        best_node = None
        for n in authorized:  # sorted order makes ties deterministic
            if n not in landmarks and (best_node is None or closest[n] > closest[best_node]):
                best_node = n
        landmarks.append(best_node)
    return landmarks


def compute_landmark_distances(graph, landmarks, user_clearance):
    """Preprocessing: one BFS per landmark. Returns {landmark: {node: distance}}."""
    landmark_distances = {}
    for landmark in landmarks:
        landmark_distances[landmark] = bfs_distances(graph, landmark, user_clearance)
    return landmark_distances


def make_landmark_heuristic(landmark_distances, goal):
    """Return h(n) = max over landmarks L of |d(L, goal) - d(L, n)|.

    Admissible: the distances were computed in the SAME authorized subgraph that
    A* searches. In that undirected graph with nonnegative costs the triangle
    inequality gives d(L,goal) <= d(L,n) + d(n,goal) and d(L,n) <= d(L,goal) + d(goal,n),
    so |d(L,goal) - d(L,n)| <= d(n,goal): h never overestimates. (Distances are
    hop counts, so this assumes every edge weight is at least 1; ours are all 1.) The same argument
    with any neighbor m gives h(n) <= cost(n,m) + h(m), so h is also consistent.
    Landmarks computed at a HIGHER clearance (a bigger graph) are still admissible
    for a lower-clearance user, just weaker: they lower-bound the full-graph distance,
    which is <= the restricted distance. The reverse (lower-clearance distances used
    by a higher-clearance user) is NOT safe. We compute per clearance anyway.
    """
    def heuristic(node):
        best = 0
        for distances in landmark_distances.values():
            # Skip a landmark if goal or node is in a different component from it.
            if goal in distances and node in distances:
                estimate = abs(distances[goal] - distances[node])
                if estimate > best:
                    best = estimate
        return best
    return heuristic


# ------------------------------------------------------- graph-adapted RRT

def nearest_and_steer(graph, tree_parents, sample, user_clearance, rng=None):
    """Find the tree node nearest to sample and the one-edge step toward sample.

    BFS outward from the sample, one distance level at a time, reaches nodes in
    order of hop distance, so the first level containing tree nodes holds the
    nearest ones. Hop distances are small integers, so several tree nodes are
    often equally near; we pick one at random (rng) instead of always the
    alphabetically first, which would bias growth toward early names.
    The node a tree node was reached from (its BFS predecessor) is its neighbor
    one hop closer to the sample: that is the steering step.
    Returns (nearest, new_node, nodes_visited).
    """
    if sample in tree_parents:
        return sample, None, 0
    came_from = {sample: None}
    current_level = [sample]
    nodes_visited = 0
    while current_level:
        next_level = []
        nearest_candidates = []
        for node in current_level:
            nodes_visited += 1
            for neighbor in authorized_neighbors(graph, node, user_clearance):
                if neighbor in came_from:
                    continue
                came_from[neighbor] = node
                if neighbor in tree_parents:
                    nearest_candidates.append(neighbor)
                else:
                    next_level.append(neighbor)
        if nearest_candidates:
            if rng is None:
                nearest = nearest_candidates[0]
            else:
                nearest = rng.choice(nearest_candidates)
            return nearest, came_from[nearest], nodes_visited
        current_level = next_level
    # No tree node reachable: sample is in another authorized component.
    return None, None, nodes_visited


def rrt(graph, start, goal, user_clearance, max_iterations=1000,
        goal_sample_rate=0.1, random_seed=None):
    """Grow a random tree from start over authorized nodes until it reaches goal."""
    start_time = time.perf_counter()
    result = {"found": False, "path": None, "cost": None, "iterations": 0,
              "tree_size": 0, "bfs_nodes_visited": 0, "runtime": 0.0, "parents": {}}
    if not can_access(graph, start, user_clearance) or not can_access(graph, goal, user_clearance):
        result["runtime"] = time.perf_counter() - start_time
        return result

    rng = random.Random(random_seed)
    # Sorted so that the same seed always gives the same samples.
    authorized = sorted(n for n in graph.nodes if can_access(graph, n, user_clearance))
    tree_parents = {start: None}
    bfs_nodes_visited = 0
    iterations = 0
    found = (start == goal)

    while not found and iterations < max_iterations:
        iterations += 1
        # Step 1: random sampling, biased toward the goal some of the time.
        if rng.random() < goal_sample_rate:
            sample = goal
        else:
            sample = rng.choice(authorized)

        # Steps 2 and 3: nearest-node selection and one-edge steering.
        nearest, new_node, visited = nearest_and_steer(graph, tree_parents, sample,
                                                       user_clearance, rng)
        bfs_nodes_visited += visited
        if new_node is None:
            continue  # sample already in tree, or unreachable from the tree

        # Step 4: permission check (the "collision check"). This can never fail,
        # because the BFS above only walks authorized edges; we keep it so the
        # safety rule is stated explicitly where the tree grows.
        if not can_access(graph, new_node, user_clearance) or not graph.has_edge(nearest, new_node):
            continue

        # Step 5: tree expansion.
        tree_parents[new_node] = nearest

        # Step 6: goal check.
        if new_node == goal:
            found = True

    if found:
        # Step 7: path reconstruction.
        path = reconstruct_path(tree_parents, goal)
        result["found"] = True
        result["path"] = path
        result["cost"] = path_cost(graph, path)
    result["iterations"] = iterations
    result["tree_size"] = len(tree_parents)
    result["bfs_nodes_visited"] = bfs_nodes_visited
    result["parents"] = tree_parents
    result["runtime"] = time.perf_counter() - start_time
    return result
