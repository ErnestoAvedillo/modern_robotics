from pathlib import Path

import numpy as np
import pandas as pd

class a_star:
    def __init__(self, nodes: str, edges: str, path: str, start: int, goal: int):
        """Finds the lowest-cost path between two nodes using A* search.
        Args:
            nodes: File path to the CSV file with ID,x,y,optimistic_cost-cost-to-go.            
            edges: File path to the CSV file with ID1,ID2,cost.
            path: File path to the CSV file with the optimal path.
            optimistic_cost: N-length array with the optimistic cost-to-go
                to the goal.
            start: Index of the start node.
            goal: Index of the goal node.
        Returns:
        """
        self.start = start
        self.goal = goal
        self.path = path
        self.optimistic_cost, self.cost, self.ids = self.load_graph(nodes,
                                                                    edges)

    def load_graph(self, nodes_file, edges_file):
        """Loads the graph from CSV files and returns the cost matrix and
        node IDs.
        """
        node_cols = ["id", "x", "y", "optimistic_cost"]
        edge_cols = ["id1", "id2", "cost"]
        self.nodes = pd.read_csv(nodes_file,
                                 comment="#",
                                 header=None,
                                 names=node_cols)
        self.edges = pd.read_csv(edges_file,
                                 comment="#",
                                 header=None,
                                 names=edge_cols)
        # get the nodes id name list into an array
        self.ids = self.nodes["id"].to_numpy()
        # map node ID (as stored in the CSV, e.g. 1, 2, ...) -> row index (0, 1, ...)
        self.id_to_index = {float(node_id): i for i, node_id in enumerate(self.ids)}
        id_to_index = self.id_to_index
        n = len(self.ids)

        # save he optimistic cost
        self.optimistic_cost = self.nodes["optimistic_cost"].to_numpy()

        # save the cost for each node to go to next node
        # initialise with infinite
        self.cost = np.full((n, n), np.inf)
        # cost to go to the same node is zero
        np.fill_diagonal(self.cost, 0)
        # convert edges fike into an array of N X N
        for _, row in self.edges.iterrows():
            i = id_to_index[row["id1"]]
            j = id_to_index[row["id2"]]
            self.cost[i, j] = row["cost"]
            self.cost[j, i] = row["cost"]

        return self.optimistic_cost, self.cost, self.ids

    def run(self):
        """Finds the lowest-cost path between two nodes using A* search.
        Returns:
            path: List of node indices from start to goal (empty if unreachable).
            total_cost: The cost of the returned path.
        """
        # get the mumber of nodes
        nr_nodes = self.cost.shape[0]
        # translate the start/goal node IDs into 0-based row indices
        start_idx = self.id_to_index[float(self.start)]
        goal_idx = self.id_to_index[float(self.goal)]
        # define the past cost for each node
        past_cost = np.full(nr_nodes, np.inf)
        # the starting node has cost zero
        past_cost[start_idx] = 0
        # vector to define wich nodes are closed
        closed = np.zeros(nr_nodes, dtype=bool)
        # array to define which parent has every node -1 means no parent
        parent = np.full(nr_nodes, -1, dtype=int)

        while True:
            # get the costs only to the open nodes
            # if the node is open add estimated cost + current cost
            current_node_costs = np.where(closed, np.inf, past_cost + self.optimistic_cost)

            # get the node mumber with the minimum cost
            min_cost_node = int(np.argmin(current_node_costs))

            # if f(u) is inf then goal node is disconnected from start
            if not np.isfinite(current_node_costs[min_cost_node]):
                print("[INFO] No path found: goal is disconnected from start")
                pd.DataFrame([[]]).to_csv(self.path, index=False, header=False)
                return [], np.inf

            # finalize if min_cost_node is the goal
            if min_cost_node == goal_idx:
                break

            # close the node that has been calculated
            closed[min_cost_node] = True

            # Save total cost for child nodes
            total_cost = past_cost[min_cost_node] + self.cost[min_cost_node]
            # search for the child nodes of the current node node to be calculated
            is_open = ~closed
            is_cheaper = total_cost < past_cost
            child_nodes = is_cheaper & is_open
            # save the parent node for the childs
            parent[child_nodes] = min_cost_node
            # actualise the cost for the current childs.
            past_cost[child_nodes] = total_cost[child_nodes]

        # walk the parent pointers back to the start (all in index space)
        path_idx = [goal_idx]
        while path_idx[-1] != start_idx:
            path_idx.append(int(parent[path_idx[-1]]))
        path_idx.reverse()
        # map row indices back to the node IDs expected downstream
        path_ids = [int(self.ids[i]) for i in path_idx]
        print(f"[INFO] Path found: {path_ids}")
        print(f"[INFO] Total cost: {past_cost[goal_idx]:.4f}")
        pd.DataFrame([path_ids]).to_csv(self.path, index=False, header=False)
        print(f"[INFO] Saved to {self.path}")
        return path_ids, past_cost[goal_idx]


if __name__ == "__main__":
    from draw_scene import DrawScene

    scene_dir = Path(__file__).parent
    a_star_instance = a_star(nodes=scene_dir / "nodes.csv",
                             edges=scene_dir / "edges.csv",
                             path=scene_dir / "path.csv",
                             start=1,
                             goal=12)
    a_star_instance.run()
    frame_upper_right = np.array([-0.5, -0.5])
    frame_lower_left = np.array([0.5, 0.5])
    scene = DrawScene(edges_file=scene_dir / "edges.csv",
                      nodes_file=scene_dir / "nodes.csv",
                      path_file=scene_dir / "path.csv",
                      obstacles_file=scene_dir / "obstacles.csv",
                      left_lower_point=frame_lower_left,
                      right_upper_point=frame_upper_right)
    scene.draw()
    scene.show()
