# Sampling-based motion planning — RRT & PRM

In this solution you will find both solutions one for RRT and other for PRM.
---

## Running it

Install the dependencies:

```bash
# uv
uv add numpy pandas matplotlib

# or pip
pip install numpy pandas matplotlib
```

`start`, `goal` and the CSV paths are set in each script's `__main__`
(default `start = [-0.5, -0.5]`, `goal = [0.5, 0.5]`, files resolved relative
to the script directory).

```bash
# RRT
python3 RRT.py        # or: uv run python RRT.py

# PRM (samples a roadmap, then A*)
python3 PRM.py        # or: uv run python PRM.py
```

Each grows/builds the graph, writes `nodes.csv` / `edges.csv` / `path.csv`,
then opens a matplotlib window showing the obstacles (black), all edges
(blue) and the solution path (red).

To redraw a previous run without replanning:

```bash
python3 draw_scene.py
```

---

- **`RRT.py`** — Rapidly-exploring Random Tree planner (`RRT` class + `__main__`
  example). Grows a single tree from `start` until it can reach `goal`.
- **`PRM.py`** — Probabilistic Road Map planner (`PRM` class + `__main__`
  example). Samples a batch of collision-free nodes, wires them into a graph,
  then runs A* over it.
- **`a_star.py`** — standalone A* graph search (`a_star` class) used by `PRM` to
  extract the lowest-cost path from the roadmap.
- **`draw_scene.py`** — reads the output CSVs and draws obstacles, graph edges
  and the final path with matplotlib.
- **`import_export_csv.py`** — thin pandas helpers `import_csv` / `export_csv`.

---

## RRT (`RRT.py`)

Standard RRT with goal biasing. Each iteration of `run()`:

1. **`sample_free()`** — with probability `GOAL_TENDENCY` (0.1) return the
   goal itself (goal biasing), otherwise a point drawn uniformly at random
   from inside the frame.
2. **`nearest(x_rand)`** — find the tree node closest to the sample
   (vectorized Euclidean distance over all node positions).
3. **`steer(x_near, x_rand)`** — take a step from the nearest node towards
   the sample, capped at `delta_max`. If the sample is already within
   `delta_max`, return it directly.
4. **`check_out_of_bounds(x_new)`** and **`check_collision(x_near, x_new)`**
   — reject the candidate if it leaves the frame or if the *segment*
   `x_near → x_new` passes within `obstacle_radius + robot_radius` of any
   obstacle. The collision test projects each obstacle centre onto the
   segment and clamps to `[0, 1]` (point-to-segment distance), so a large
   `delta_max` cannot step over a thin obstacle.
5. If the candidate is valid, **`_insert_node(...)`** adds it: it stores the
   position, records the parent, and adds the connecting edge with its
   Euclidean cost.
6. **Goal check** — if the new node is within `delta_max` of the goal and
   the segment to the goal is collision-free, the goal is inserted as a
   final node, `goal_reached` is set, and **`reconstruct_path(goal_id)`**
   walks parent pointers back to the root and reverses them to get
   `start → … → goal`.

The loop stops on success or after `MAX_ITERATIONS` (10000). Whatever the
outcome, the edges, nodes and path are exported before returning.

### Tuning constants (top of `RRT.py`)

| Constant | Default | Meaning |
| --- | --- | --- |
| `DELTA_MAX` | `0.05` | Maximum step size per extension. |
| `MAX_ITERATIONS` | `10000` | Iteration cap before giving up. |
| `GOAL_TENDENCY` | `0.1` | Probability of sampling the goal directly. |

The robot radius (`radius`, default `0.03`) and the frame corners
(`frame_lower_left` / `frame_upper_right`, default `[-0.5, -0.5]` …
`[0.5, 0.5]`) are constructor arguments.

### `RRT` class

**Key attributes**

- `nodes` — list of `[id, x, y, radius]` rows (1-indexed ids).
- `edges` — list of `(id1, id2, cost)` tuples.
- `parent_of` — `{node_id: parent_id}`; the root points at itself.
- `_positions` — `N x 2` array of node positions, kept in sync for fast
  nearest-neighbour and collision queries.
- `path` — list of node ids from start to goal after a successful run.
- `goal_reached` — bool flag.

**Methods**

- **`__init__(start, goal, obstacles_file, edges_file, nodes_file,
  path_file, delta_max, radius, frame_upper_right, frame_lower_left)`** —
  loads the obstacles, sets up the frame, and inserts the root node
  (id `1`) at `start`.
- **`sample_free()`**, **`nearest(position)`**, **`steer(x_near, x_rand)`** —
  the sample / nearest / steer primitives described above.
- **`check_collision(x_from, x_to)`** — `True` if the segment comes closer
  to any obstacle than `obstacle_radius + robot_radius`.
- **`check_out_of_bounds(position)`** — `True` if the point leaves the frame.
- **`get_distance(a, b)`** — Euclidean distance.
- **`add_edge(start_node, end_node, cost)`**, **`add_path(node)`** —
  low-level list appends.
- **`reconstruct_path(goal_id)`** — rebuilds `self.path` from parent
  pointers.
- **`export_edges()` / `export_nodes()` / `export_path()`** — write the
  respective CSVs.
- **`run()`** — the main loop; prints progress every 500 iterations and
  exports all three CSVs on exit.

---

## PRM (`PRM.py`)

Batch roadmap construction followed by graph search. `run(num_points, k_neighbors)`
loops up to `MAX_ITERATIONS` (100) times, and on each attempt:

1. **`_generate_nodes(num_points)`** — fills `self.nodes` with up to
   `num_points` nodes *in total* (the start and goal, inserted in
   `__init__` as ids `1` and `2`, count towards the cap). Two stages, each
   stopping the moment the cap is reached:
   - **obstacle-pair mid points** — the midpoint of every pair of obstacle
     centres (`np.triu_indices`), a random subset if there are more pairs
     than room left. These tend to land in the gaps between obstacles.
   - **uniform random points** — `np.random.rand(2)` mapped into the frame.
   Every candidate is kept only if `check_collision(point, point)` is
   `False` (the point itself is outside every inflated obstacle).
2. **`build_roadmap(k_neighbors)`** — for each node, connect it to its
   `k_neighbors` nearest neighbours (`np.argsort` on Euclidean distance)
   with an edge, provided the connecting **segment** is collision-free.
   Edges are stored as `(id_i, id_j, distance)`.
3. **`export_nodes()` / `export_edges()`** — write `nodes.csv` / `edges.csv`.
4. **A*** — construct `a_star(nodes.csv, edges.csv, path.csv, start=1,
   goal=2)` and call `run()`. It writes `path.csv` and returns
   `(path_ids, cost)`.
5. If `cost < inf` the roadmap connected start to goal — stop. Otherwise
   **fully reset** (`nodes`, `edges`, `_positions`, `parent_of` all back to
   the two-node `__init__` state), bump `iterations`, and try again with a
   fresh random roadmap.

### `PRM` class

**Key attributes**

- `nodes` — list of `[id, x, y, heuristic_cost]` rows (1-indexed ids), where
  `heuristic_cost` is the straight-line distance to the goal (the A*
  optimistic cost-to-go).
- `edges` — list of `(id1, id2, cost)` tuples, `cost` = Euclidean edge length.
- `_positions` — `N x 2` array of node positions, kept in sync with `nodes`
  for fast neighbour / collision queries. **Must** be reset alongside
  `nodes` between retries or it desyncs.
- `parent_of` — `{node_id: parent_id}` (all point at the root; kept for
  parity with `RRT`).

**Methods**

- **`__init__(start, goal, obstacles_file, edges_file, nodes_file,
  path_file, radius, frame_upper_right, frame_lower_left)`** — loads the
  obstacles, sets up the frame, inserts start (id `1`) and goal (id `2`).
- **`_insert_node(node_id, position, parent_id)`** — appends to `nodes`,
  `_positions` and `parent_of` together.
- **`_generate_nodes(num_points)`** — the two-stage sampler above.
- **`build_roadmap(k_neighbors=5)`** — k-nearest-neighbour edge wiring with
  segment collision checks.
- **`check_collision(x_from, x_to)`** — `True` if the segment `x_from → x_to`
  comes closer to any obstacle than `obstacle_radius + robot_radius`
  (point-to-segment distance; handles the degenerate `x_from == x_to` case
  for testing a single point).
- **`export_edges()` / `export_nodes()`** — write the respective CSVs.
- **`run(num_points=100, k_neighbors=5)`** — the sample → wire → search
  retry loop described above.

### Tuning knobs

| Parameter | Where | Meaning |
| --- | --- | --- |
| `num_points` | `run()` arg | Hard cap on total roadmap nodes (incl. start & goal). |
| `k_neighbors` | `run()` arg | Neighbours each node tries to connect to. Higher → denser, better-connected roadmap, more collision checks. |
| `MAX_ITERATIONS` | top of `PRM.py` | Number of full resample retries before giving up. |
| `radius` | `__init__` arg | Robot radius, inflates every obstacle. |

Sparse settings (small `num_points`, `k_neighbors = 2`) frequently produce a
**disconnected** roadmap: A* then prints `No path found: goal is disconnected
from start`, writes an empty `path.csv`, and `run()` retries. Increase
`num_points` (e.g. 100+) and `k_neighbors` (e.g. 5–10) for reliable scenes.

---

## A* (`a_star.py`)

Graph search over the roadmap CSVs, independent of how they were produced.

- **`__init__(nodes, edges, path, start, goal)`** — `start` / `goal` are
  **node IDs** as they appear in the CSV (1-indexed here), *not* row
  indices. `load_graph` reads both CSVs, builds an `id → row-index` map
  (`self.id_to_index`), an `N x N` cost matrix (`inf` where there is no
  edge, `0` on the diagonal) and the `optimistic_cost` vector from the
  nodes' 4th column.
- **`run()`** — textbook A* on the dense cost matrix:
  - translate `start` / `goal` IDs to row indices,
  - repeatedly expand the open node with the smallest
    `past_cost + optimistic_cost`,
  - relax neighbours via the cost-matrix row,
  - if the cheapest open node is `inf`, the goal is unreachable → print a
    message, write an empty `path.csv`, return `([], inf)`,
  - otherwise walk `parent` pointers back from the goal, map the indices
    back to node IDs, write `path.csv`, return `(path_ids, total_cost)`.

Running `python a_star.py` directly searches the CSVs already on disk (its
`__main__` uses `start=1, goal=12`).

---

## File formats

### Input

- **`obstacles.csv`** — one circular obstacle per row: `x, y, diameter`.
  Both planners and `draw_scene.py` use `diameter / 2` as the obstacle radius.

### Output (overwritten on each run)

- **`nodes.csv`** — one row per node: `id, x, y, w`.
  - RRT: `w` is the robot radius.
  - PRM: `w` is the A* optimistic cost-to-go (distance to goal).
- **`edges.csv`** — one row per edge: `id1, id2, cost` (Euclidean length).
- **`path.csv`** — the solution path as node ids. RRT writes one id per row;
  PRM/A* write the ids on a single comma-separated row. Empty if no path was
  found.

Lines starting with `#` are treated as comments by the CSV parser.


## Notes

- Both planners are probabilistically complete but **not** optimal on their
  own. PRM's path *is* the shortest path *through the sampled roadmap* (A*
  is optimal on that graph), but the roadmap only approximates the free
  space, so denser sampling gives shorter paths.
- Sampling is not seeded, so node counts, roadmap connectivity and the
  returned path vary between runs.
- If a drawn path appears to cut through an obstacle, the usual cause is a
  stale `path.csv` / `edges.csv` from an earlier run, or an ID-vs-index
  mismatch feeding A* — every edge that A* can use has already passed the
  segment collision check in `build_roadmap`.

## Requirements

- Python 3.8+
- `numpy`, `pandas`, `matplotlib`
