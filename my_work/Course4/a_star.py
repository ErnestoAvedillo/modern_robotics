from pathlib import Path

import numpy as np
import pandas as pd


def load_graph(nodes_file, edges_file):
    """Loads the graph nodes and edges from CSV files.
    Args:
        nodes_file: Path to the CSV file with ID,x,y,optimistic_cost-cost-to-go.
        edges_file: Path to the CSV file with ID1,ID2,cost.
    Returns:
        optimistic_cost: N-length array with the optimistic_cost-cost-to-go of
                         each node.
        cost: N x N matrix of edge costs, np.inf where no edge exists.
        ids: N-length array mapping array index -> node ID as used in the CSVs.
    """
    node_cols = ["id", "x", "y", "optimistic_cost"]
    edge_cols = ["id1", "id2", "cost"]
    nodes = pd.read_csv(nodes_file, comment="#", header=None, names=node_cols)
    edges = pd.read_csv(edges_file, comment="#", header=None, names=edge_cols)
    # get the nodes id name list into an array
    ids = nodes["id"].to_numpy()
    id_to_index = {node_id: i for i, node_id in enumerate(ids)}
    n = len(ids)

    #save he optimistic cost
    optimistic_cost = nodes["optimistic_cost"].to_numpy()

    # save the cost for each node to go to next node
    # initialise with infinite
    cost = np.full((n, n), np.inf)
    # cost to go to the same node is zero
    np.fill_diagonal(cost, 0)
    # convert edges fike into an array of N X N
    for _, row in edges.iterrows():
        i = id_to_index[row["id1"]]
        j = id_to_index[row["id2"]]
        cost[i, j] = row["cost"]
        cost[j, i] = row["cost"]

    return optimistic_cost, cost, ids


def a_star(cost, optimistic_cost, start, goal):
    """Finds the lowest-cost path between two nodes using A* search.
    Args:
        cost: N x N matrix of edge costs (np.inf where no edge exists).
        optimistic_cost: N-length array with the optimistic cost-to-go to the goal.
        start: Index of the start node.
        goal: Index of the goal node.
    Returns:
        path: List of node indices from start to goal (empty if unreachable).
        total_cost: The cost of the returned path.
    """
    # get the mumber of nodes
    nr_nodes = cost.shape[0]
    # define the past cost for each node
    past_cost = np.full(nr_nodes, np.inf)
    # the starting node has cost zero 
    past_cost[start] = 0
    # vector to define wich nodes are closed
    closed = np.zeros(nr_nodes, dtype=bool)
    # array to define which parent has every node -1 means no parent
    parent = np.full(nr_nodes, -1, dtype=int)

    while True:
        # get the costs only to the open nodes
        # if the node is open add estimated cost + current cost
        current_node_costs = np.where(closed, np.inf, past_cost + optimistic_cost)

        # get the node mumber with the minimum cost
        min_cost_node = int(np.argmin(current_node_costs))

        # if f(u) is inf then goal node is disconnected from start
        if not np.isfinite(current_node_costs[min_cost_node]):
            return [], np.inf

        # finalize if min_cost_node is the goal
        if min_cost_node == goal:
            break

        # close the node that has been calculated
        closed[min_cost_node] = True

        # Save total cost for child nodes
        total_cost = past_cost[min_cost_node] + cost[min_cost_node]
        # search for the child nodes of the current node node to be calculated
        is_open = ~closed
        is_cheaper = total_cost < past_cost
        child_nodes = is_cheaper & is_open
        # save the parent node for the childs
        parent[child_nodes] = min_cost_node
        # actualise the cost for the current childs.
        past_cost[child_nodes] = total_cost[child_nodes]

    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    path.reverse()

    return path, past_cost[goal]


if __name__ == "__main__":
    scene_dir = Path(__file__).parent
    optimistic_cost, cost, ids = load_graph(scene_dir / "results/nodes.csv",
                                            scene_dir / "results/edges.csv")

    # define start and goal node numbers
    start_node_nr = 1
    goal_node_nr = 12

    # look for the index number that has start and goal into the arrays
    start = int(np.where(ids == start_node_nr)[0][0])
    goal = int(np.where(ids == goal_node_nr)[0][0])

    path_idx, total_cost = a_star(cost, optimistic_cost, start, goal)
    path_ids = ids[path_idx]

    print(f"[INFO] Path found: {[int(node_id) for node_id in path_ids]}")
    print(f"[INFO] Total cost: {total_cost:.4f}")

    result_file = scene_dir / "results/path.csv"
    pd.DataFrame([path_ids]).to_csv(result_file, index=False, header=False)
    print(f"[INFO] Saved to {result_file}")
