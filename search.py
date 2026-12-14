# A* and graph-adapted RRT. Both only ever move through nodes the user is allowed to see.

import heapq  # https://docs.python.org/3/library/heapq.html
import random  # https://docs.python.org/3/library/random.html
import time
from collections import deque  # https://docs.python.org/3/library/collections.html

from graph import can_access, authorized_neighbors, path_cost


def reconstruct_path(parents, goal):
    # walk back from the goal to the start, then flip it
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parents[node]
    path.reverse()
    return path


# A*: https://doi.org/10.1109/TSSC.1968.300136
# admissible/consistent heuristics: https://aima.cs.berkeley.edu/ (ch. 3)
# complete: the graph is finite and costs are positive, so it always ends, and it finds a path if one exists.
# optimal: if h never overestimates (h = 0 and the landmark h both qualify).
# time O((V + E) log V) with a consistent h, since each node is expanded once; memory O(V) for frontier, g, parents.
# nodes_expanded doesn't count the goal itself (we stop when it's popped).
def astar(graph, start, goal, user_clearance, heuristic=None):
    start_time = time.perf_counter()
    result = {"found": False, "path": None, "cost": None, "nodes_expanded": 0, "runtime": 0.0}

    # can't start from or go to a node you're not allowed to see
    if not can_access(graph, start, user_clearance) or not can_access(graph, goal, user_clearance):
        result["runtime"] = time.perf_counter() - start_time
        return result

    # no heuristic = h(n) is always 0, which is just uniform-cost search
    if heuristic is None:
        def heuristic(node):
            return 0

    # step 1: set up the frontier (a heapq priority queue).
    # the counter breaks ties so nodes never get compared
    counter = 0
    frontier = [(heuristic(start), counter, start)]
    g_score = {start: 0}
    parents = {start: None}
    closed = set()
    nodes_expanded = 0

    while frontier:
        # step 2: pick the node with the smallest f = g + h
        f, _, node = heapq.heappop(frontier)
        if node in closed:
            continue  # this is an old copy of a node we already expanded
        closed.add(node)

        # step 3: check for the goal when popped (not when pushed) so the path is optimal
        if node == goal:
            # step 6: rebuild the path
            path = reconstruct_path(parents, goal)
            result["found"] = True
            result["path"] = path
            result["cost"] = g_score[goal]
            break

        nodes_expanded += 1
        # step 4: look at neighbors the user is allowed to see
        for neighbor in authorized_neighbors(graph, node, user_clearance):
            # skipping closed nodes is fine because our heuristics are consistent
            if neighbor in closed:
                continue
            # step 5: keep the cheaper way of getting to this neighbor
            new_g = g_score[node] + graph.edges[node, neighbor].get("weight", 1)
            if neighbor not in g_score or new_g < g_score[neighbor]:
                g_score[neighbor] = new_g
                parents[neighbor] = node
                counter += 1
                heapq.heappush(frontier, (new_g + heuristic(neighbor), counter, neighbor))

    result["nodes_expanded"] = nodes_expanded
    result["runtime"] = time.perf_counter() - start_time
    return result


def bfs_distances(graph, source, user_clearance):
    # hop count from source to every node the user can reach (all our edges cost 1)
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


# landmark heuristic: https://www.microsoft.com/en-us/research/publication/computing-the-shortest-path-a-search-meets-graph-theory/
# preprocessing is k BFS runs: O(k (V + E)) time and O(k V) memory for k landmarks
def choose_landmarks(graph, num_landmarks, user_clearance, seed=0):
    # this is for spreading landmarks out: keep picking the node farthest from the ones we have
    authorized = sorted(n for n in graph.nodes if can_access(graph, n, user_clearance))
    if not authorized:
        return []
    rng = random.Random(seed)
    landmarks = [rng.choice(authorized)]
    # distance from each node to its closest landmark so far
    # (infinity if no landmark reaches it, so other components get a landmark too)
    closest = {}
    for n in authorized:
        closest[n] = float("inf")
    while len(landmarks) < min(num_landmarks, len(authorized)):
        newest = bfs_distances(graph, landmarks[-1], user_clearance)
        for n in authorized:
            if n in newest and newest[n] < closest[n]:
                closest[n] = newest[n]
        best_node = None
        for n in authorized:
            if n not in landmarks and (best_node is None or closest[n] > closest[best_node]):
                best_node = n
        landmarks.append(best_node)
    return landmarks


def compute_landmark_distances(graph, landmarks, user_clearance):
    # this is the preprocessing step: one BFS per landmark
    landmark_distances = {}
    for landmark in landmarks:
        landmark_distances[landmark] = bfs_distances(graph, landmark, user_clearance)
    return landmark_distances


def make_landmark_heuristic(landmark_distances, goal):
    # h(n) = biggest |d(L, goal) - d(L, n)| over all landmarks L
    # admissible: triangle inequality gives |d(L, goal) - d(L, n)| <= d(n, goal), as long as the
    # distances come from the same filtered graph the user searches and every edge costs at least 1
    # consistent: neighbors n, n' are in the same component so they use the same landmarks, and
    # |d(L, n) - d(L, n')| <= 1 <= cost(n, n'), so h(n) <= cost(n, n') + h(n')
    def heuristic(node):
        best = 0
        for distances in landmark_distances.values():
            # skip landmarks that can't reach both nodes
            if goal in distances and node in distances:
                estimate = abs(distances[goal] - distances[node])
                if estimate > best:
                    best = estimate
        return best
    return heuristic


# RRT: http://msl.cs.illinois.edu/~lavalle/papers/Lav98c.pdf
# the step is always a node outside the tree (everything the BFS passed first was outside it),
# so each extension adds exactly one new node with one parent and the tree can't get a cycle.
# time O(V + E) per iteration for the BFS; memory O(V) for the tree plus the BFS's temporary dict.
# here it's adapted to a graph: distance = hops, and steering = moving one edge
def nearest_and_steer(graph, tree_parents, sample, user_clearance, rng=None):
    # BFS out from the sample one level at a time. the first tree node we hit is
    # the closest one, and the node we reached it from is one step toward the sample.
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
            # pick randomly when there's a tie, otherwise it'd always favor alphabetical order
            if rng is None:
                nearest = nearest_candidates[0]
            else:
                nearest = rng.choice(nearest_candidates)
            return nearest, came_from[nearest], nodes_visited
        current_level = next_level
    # the sample can't be reached from the tree at all
    return None, None, nodes_visited


# not optimal: it returns the first path the random tree hits, which can be a detour.
# not complete with a fixed budget: it can run out of iterations even when a path exists.
# but if the goal is reachable, every iteration has a chance of at least goal_sample_rate + (1 - rate)/V
# of growing the tree, and it needs at most V growth steps, so P(success) -> 1 as max_iterations grows.
# with goal_sample_rate = 1.0 every step moves one hop closer to the goal along a shortest path,
# so it finds an optimal path in exactly d(start, goal) iterations (if the goal is reachable).
def rrt(graph, start, goal, user_clearance, max_iterations=1000,
        goal_sample_rate=0.1, random_seed=None):
    start_time = time.perf_counter()
    result = {"found": False, "path": None, "cost": None, "iterations": 0,
              "tree_size": 0, "bfs_nodes_visited": 0, "runtime": 0.0, "parents": {}}
    if not can_access(graph, start, user_clearance) or not can_access(graph, goal, user_clearance):
        result["runtime"] = time.perf_counter() - start_time
        return result

    rng = random.Random(random_seed)
    # sorted so the same seed always gives the same samples
    authorized = sorted(n for n in graph.nodes if can_access(graph, n, user_clearance))
    tree_parents = {start: None}
    bfs_nodes_visited = 0
    iterations = 0
    found = (start == goal)

    while not found and iterations < max_iterations:
        iterations += 1
        # step 1: pick a random node, or the goal some of the time (goal bias: http://lavalle.pl/planning/ch5.pdf)
        if rng.random() < goal_sample_rate:
            sample = goal
        else:
            sample = rng.choice(authorized)

        # steps 2 and 3: find the nearest tree node and take one step toward the sample
        nearest, new_node, visited = nearest_and_steer(graph, tree_parents, sample,
                                                       user_clearance, rng)
        bfs_nodes_visited += visited
        if new_node is None:
            continue  # sample is already in the tree or can't be reached

        # step 4: permission check (like a collision check). the BFS already
        # avoids restricted nodes, this just makes the rule obvious
        if not can_access(graph, new_node, user_clearance) or not graph.has_edge(nearest, new_node):
            continue

        # step 5: add the new node to the tree
        tree_parents[new_node] = nearest

        # step 6: did we reach the goal?
        if new_node == goal:
            found = True

    if found:
        # step 7: rebuild the path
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
