# Course 4 — Motion Planning with A*

This folder contains the Modern Robotics Course 4 motion-planning exercise:
finding the shortest collision-free path between two nodes of a pre-built
graph (the graph, nodes and obstacles come from the V-REP kilobot scene
`Scene5_motion_planning.ttt`).

- **`a_star.py`** — a from-scratch A* search driven by CSV files in
  `results/`. It reads `nodes.csv` / `edges.csv` and produces the shortest
  path for the sample scene: `1, 3, 4, 7, 10, 12`.

## Input files (`results/`)

- **`nodes.csv`** — one row per node: `ID, x, y, heuristic-cost-to-go`.
  `ID` is a 1-indexed integer, `(x, y)` is the node's position, and
  `heuristic-cost-to-go` is an optimistic (admissible) estimate of the
  remaining cost to the goal node, used as the A* heuristic.
- **`edges.csv`** — one row per undirected edge: `ID1, ID2, cost`.
- **`obstacles.csv`** — cylindrical obstacles as `x, y, diameter` (used to
  build the graph in the V-REP scene; not read by `a_star.py`).
- Lines starting with `#` are comments and are ignored by the CSV parser.

## `a_star.py`

### Functions

- **`load_graph(nodes_file, edges_file)`** — reads `nodes.csv` and
  `edges.csv` with pandas and returns:
  - `optimistic_cost` — an N-length array with each node's heuristic
    cost-to-go (`h`).
  - `cost` — an `N x N` matrix of edge costs, `np.inf` where no edge
    exists and `0` on the diagonal.
  - `ids` — an N-length array mapping array index → node ID as used in
    the CSVs.

- **`a_star(cost, optimistic_cost, start, goal)`** — standard A* search
  using an open/closed set:
  - `past_cost` (`g`) tracks the best known cost from `start` to each node,
    initialized to `np.inf` except `past_cost[start] = 0`.
  - Each iteration computes `f = g + h` for every open node in one
    vectorized step, expands the open node with the lowest `f`
    (`min_cost_node`), and closes it.
  - If the lowest-`f` open node has `f = inf`, no path exists (the closed
    region never reached `goal`) and the function returns `([], np.inf)`.
  - If the lowest-`f` node is `goal`, the search stops.
  - Otherwise, `min_cost_node`'s neighbors are relaxed: any neighbor that
    is still open and gets a cheaper cost through `min_cost_node` has its
    `past_cost` and `parent` updated.
  - The path is reconstructed by walking `parent` pointers back from
    `goal` to `start`, then reversing them.
  - Returns `(path, total_cost)` — a list of node indices from `start` to
    `goal` (empty if unreachable) and the cost of that path.

### Running it

Install libraries first

using uv
```bash
uv init
uv add numpy
uv add pandas
```
using pip
```bash
pip install numpy
pip install pandas
```
Start/goal node IDs are hardcoded as `1` and `12` in `__main__`:

```bash
python3 a_star.py
```

using uv:
```bash
uv run python s_star.py
```

This prints the path found and its cost, and writes the path as a single
CSV row of node IDs to `results/path.csv`.

## Output

- `results/path.csv` — the resulting path as node IDs (e.g. `1,3,4,7,10,12`).
- `path.png` — a plot of the resulting path over the scene, for visual
  reference.

## Requirements

- Python 3.8+
- `numpy`, `pandas`
