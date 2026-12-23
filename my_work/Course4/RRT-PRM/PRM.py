import numpy as np
from import_export_csv import import_csv, export_csv
from a_star import a_star
from pathlib import Path
from draw_scene import DrawScene

MAX_ITERATIONS = 100


class PRM:
    def __init__(self,
                 start: np.ndarray,
                 goal: np.ndarray,
                 obstacles_file: str,
                 edges_file: str,
                 nodes_file: str,
                 path_file: str,
                 radius: float = 0.03,
                 frame_upper_right: np.ndarray = np.array([0.5, 0.5]),
                 frame_lower_left: np.ndarray = np.array([-0.5, -0.5])):
        """
        Initializes the RRT class with start and goal positions, obstacles, and maximum step size.
        Parameters:
        start (np.ndarray): The starting position.
        goal (np.ndarray): The goal position.
        obstacles_file (str): The path to the obstacles CSV file.
        edges_file (str): The path to the edges CSV file.
        nodes_file (str): The path to the nodes CSV file.
        path_file (str): The path to the path CSV file.
        radius (float): The radius of the robot.
        """
        self.start = start
        self.goal = goal
        self.obstacles = import_csv(obstacles_file) 
        self.edges_file = edges_file
        self.nodes_file = nodes_file
        self.path_file = path_file
        self.radius = radius
        self.frame_upper_right = frame_upper_right  # Set the upper right corner of the frame
        self.frame_lower_left = frame_lower_left  # Set the lower left corner of the frame
        self.frame_size = self.frame_upper_right - self.frame_lower_left  # Calculate the size of the frame
        self.edges = []  # Initialize the edges as an empty list
        self.nodes = []  # Initialize the nodes as an empty list
        self.parent_of = {}  # Initialize the parent nodes as an empty dictionary
        self._positions = np.empty((0, 2))  # Initialize the positions as an empty array
        self.goal_reached = False  # Initialize the goal reached flag as False
        self._insert_node(node_id=1, position=self.start, parent_id=1)
        self._insert_node(node_id=2, position=self.goal, parent_id=1)

    def _insert_node(self, node_id: int, position: np.ndarray, parent_id: int):
        """
        Inserts a new node into the roadmap.
        Parameters:
        node_id (int): The ID of the new node.
        position (np.ndarray): The position of the new node.
        parent_id (int): The ID of the parent node.
        """
        heuristic_cost = np.linalg.norm(position - self.goal)
        node = np.array((int(node_id), position[0], position[1], heuristic_cost))
        self.nodes.append(node)
        self._positions = np.vstack([self._positions, position])
        self.parent_of[node_id] = parent_id

    def _generate_nodes(self, num_points: int):
        """
        Populates the roadmap with up to ``num_points`` nodes in total.

        ``num_points`` is the hard cap on ``len(self.nodes)``, counting the
        start and goal nodes already inserted in ``__init__``. Nodes are added
        in two stages, and every stage stops as soon as the cap is reached:
          1. mid points between pairs of obstacles (helps threading narrow gaps),
          2. uniformly random points within the frame (the core PRM sampling).
        Every candidate is kept only if it is collision free.

        Parameters:
        num_points (int): Maximum number of nodes the roadmap may contain.
        """
        # Get the number of obstacles
        n = self.obstacles.shape[0]
        # Create all possible pairs of points from the obstacles.
        idx_i, idx_j = np.triu_indices(n, k=1)
        # We can add at most this many more nodes before hitting the cap.
        remaining = num_points - len(self.nodes)
        if remaining < len(idx_i):
            # Randomly select a subset of pairs so we never exceed the cap
            selected_indices = np.random.choice(len(idx_i), size=max(remaining, 0), replace=False)
            idx_i = idx_i[selected_indices]
            idx_j = idx_j[selected_indices]
        # Stage 1: mid points between obstacle pairs
        for index1, index2 in zip(idx_i, idx_j):
            if len(self.nodes) >= num_points:
                break
            circle1 = self.obstacles[index1]
            circle2 = self.obstacles[index2]
            point = (circle1[0:2] + circle2[0:2]) / 2
            if not self.check_collision(x_from=point, x_to=point):
                self._insert_node(node_id=len(self.nodes)+1, position=point, parent_id=1)
        # Stage 2: uniformly random points until the cap is reached
        while len(self.nodes) < num_points:
            point = np.random.rand(2) * self.frame_size + self.frame_lower_left
            if not self.check_collision(x_from=point, x_to=point):
                self._insert_node(node_id=len(self.nodes)+1, position=point, parent_id=1)

    def build_roadmap(self, k_neighbors: int=5):
        """
        Generates edges between nodes based on the k nearest neighbors.
        Parameters:
        k_neighbors (int): The number of nearest neighbors to connect each node to.
        """
        num_nodes = len(self.nodes)
        for i in range(num_nodes):
            distances = np.linalg.norm(self._positions - self._positions[i], axis=1)
            neighbor_indices = np.argsort(distances)[1:k_neighbors + 1]
            for j in neighbor_indices:
                if not self.check_collision(x_from=self._positions[i], x_to=self._positions[j]):
                    self.edges.append((self.nodes[i][0], self.nodes[j][0], distances[j]))

    def check_collision(self, x_from: np.ndarray, x_to: np.ndarray) -> bool:
        """
        Checks whether the segment from x_from to x_to collides with any obstacle.

        For each circular obstacle, finds the closest point on the segment to the
        obstacle's center (by projecting the center onto the segment and clamping
        to [0, 1], i.e. point-to-segment distance) and compares that distance to
        the obstacle's radius plus the robot's radius. Checking the whole segment
        (not just x_to) avoids stepping over a thin obstacle when delta_max is large.

        Parameters:
        x_from (np.ndarray): The segment's starting point (an existing tree node).
        x_to (np.ndarray): The segment's ending point (the newly steered point).

        Returns:
        bool: True if the segment comes closer to any obstacle than its radius
              plus the robot radius, False otherwise.
        """
        centers = self.obstacles[:, 0:2]
        radii = self.obstacles[:, 2] / 2
        segment = x_to - x_from
        # if the segment is 0.0 x_to == x_from, 
        # then the closest point is just x_from,
        # and we can skip the projection math
        seg_len_sq = np.dot(segment, segment)
        if seg_len_sq == 0:
            # create a 2D array of the same shape as centers,
            # filled with x_from
            closest_points = np.tile(x_from, (len(centers), 1))
        else:
            # project the centers onto the segment, clamp to [0, 1],
            # and compute the closest points
            t = np.clip(np.dot(centers - x_from, segment) / seg_len_sq, 0.0, 1.0)
            closest_points = x_from + t[:, None] * segment
        # compute the distances from the closest points to the centers of the obstacles
        distances = np.linalg.norm(centers - closest_points, axis=1)
        return bool(np.any(distances < radii + self.radius))

    def export_edges(self):
        """
        Exports the edges to a CSV file.
        """
        export_csv(np.array(self.edges), self.edges_file)

    def export_nodes(self):
        """
        Exports the nodes to a CSV file.
        """
        export_csv(np.array(self.nodes), self.nodes_file)

    def run(self, num_points= 100, k_neighbors= 5):
        """
        Run the PRM algorithm to find a path from start to goal.
        """
        print("Running PRM algorithm...")
        # Generate nodes
        iterations = 0
        while iterations < MAX_ITERATIONS:
            self._generate_nodes(num_points=num_points)
            # Build the roadmap
            self.build_roadmap(k_neighbors=k_neighbors)
            # Export the nodes and edges to CSV files
            self.export_nodes()
            self.export_edges()
            a_star_instance = a_star(nodes=self.nodes_file,
                                     edges=self.edges_file,
                                     path=self.path_file,
                                     start=1,
                                     goal=2)
            _ , cost = a_star_instance.run()
            if cost < np.inf:
                break
            # full reset before retrying: nodes, edges AND the parallel
            # _positions array / parent_of map must all go back to __init__ state,
            # otherwise _positions keeps growing and desyncs from self.nodes
            iterations += 1
            self.nodes.clear()
            self.edges.clear()
            self._positions = np.empty((0, 2))
            self.parent_of = {}
            self._insert_node(node_id=1, position=self.start, parent_id=1)
            self._insert_node(node_id=2, position=self.goal, parent_id=1)

        print(f"File succesfully saved in {self.path_file}")


if __name__ == "__main__":
    start = np.array([-0.5, -0.5])
    goal = np.array([0.5, 0.5])
    scene_dir = Path(__file__).parent
    print(f"Current path is {scene_dir}")
    nodes = scene_dir / "PRM_result/nodes.csv"
    edges = scene_dir / "PRM_result/edges.csv"
    path = scene_dir / "PRM_result/path.csv"
    obstacles = scene_dir / "PRM_result/obstacles.csv"
    frame_lower_left = start
    frame_upper_right = goal
    prm_instance = PRM(start=start,
                       goal=goal,
                       obstacles_file=obstacles,
                       nodes_file=nodes,
                       edges_file=edges,
                       path_file=path,
                       radius=0.03,
                       frame_lower_left=frame_lower_left,
                       frame_upper_right=frame_upper_right)
    prm_instance.run(num_points=50, k_neighbors=4)
    scene = DrawScene(edges_file=edges,
                      nodes_file=nodes,
                      path_file=path,
                      obstacles_file=obstacles,
                      left_lower_point=frame_lower_left,
                      right_upper_point=frame_upper_right)
    scene.draw()
    scene.show()
