import numpy as np
import random
from import_export_csv import import_csv, export_csv
from draw_scene import DrawScene
import os


DELTA_MAX = 0.1  # Maximum step size for the next step
MAX_ITERATIONS = 10000  # Maximum number of iterations for the RRT algorithm
GOAL_TENDENCY = 0.1  # Probability of moving towards the goal instead of a random point


class RRT:
    def __init__(self,
                 start: np.ndarray,
                 goal: np.ndarray,
                 obstacles_file: str,
                 edges_file: str,
                 nodes_file: str,
                 path_file: str,
                 delta_max: float = DELTA_MAX,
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
        delta_max (float): The maximum step size for the next step.
        radius (float): The radius of the robot.
        """
        self.start = start
        self.goal = goal
        self.obstacles = import_csv(obstacles_file) 
        self.edges_file = edges_file
        self.nodes_file = nodes_file
        self.path_file = path_file
        self.delta_max = delta_max
        self.radius = radius
        self.frame_upper_right = frame_upper_right  # Set the upper right corner of the frame
        self.frame_lower_left = frame_lower_left  # Set the lower left corner of the frame
        self.frame_size = self.frame_upper_right - self.frame_lower_left  # Calculate the size of the frame
        self.path = []  # Initialize the path with the starting position
        self.edges = []  # Initialize the edges as an empty list
        self.nodes = []  # Initialize the nodes as an empty list
        self.parent_of = {}  # Initialize the parent nodes as an empty dictionary
        self._positions = np.empty((0, 2))  # Initialize the positions as an empty array
        self.goal_reached = False  # Initialize the goal reached flag as False
        self._insert_node(node_id=1, position=self.start, parent_id=1)

    def _insert_node(self, node_id: int, position: np.ndarray, parent_id: int) -> int:
        """
        Inserts a node into the tree: records its position, registers its parent,
        and (unless it is the root) adds the edge that connects it to its parent.

        Parameters:
        node_id (int): The id to assign to the new node.
        position (np.ndarray): The (x, y) position of the new node.
        parent_id (int): The id of the node it branches off from (itself for the root).

        Returns:
        int: The id of the inserted node (same as node_id, returned for convenience).
        """
        heuristic_cost = np.linalg.norm(position - self.goal)
        node = np.array((int(node_id), position[0], position[1], heuristic_cost))
        self.nodes.append(node)
        self._positions = np.vstack([self._positions, position])
        self.parent_of[node_id] = parent_id
        if node_id != parent_id:
            parent_position = self._positions[parent_id - 1]
            cost = float(np.linalg.norm(position - parent_position))
            self.add_edge(parent_id, node_id, cost)
        return node_id

    def sample_free(self) -> np.ndarray:
        """
        Samples a point to steer the tree towards on this iteration.

        With probability GOAL_TENDENCY it returns the goal directly (goal biasing,
        so the tree is eventually pulled towards it); otherwise it returns a point
        drawn uniformly at random from within the frame.

        Returns:
        np.ndarray: The sampled (x, y) point.
        """
        if random.random() < GOAL_TENDENCY:
            return self.goal
        return self.frame_lower_left + np.random.rand(2) * self.frame_size

    def nearest(self, position: np.ndarray) -> int:
        """
        Finds the nearest node in the tree to a given position.

        Parameters:
        position (np.ndarray): The (x, y) position to find the nearest node to.

        Returns:
        int: The id of the nearest node.
        """
        distances = np.linalg.norm(self._positions - position, axis=1)
        return int(np.argmin(distances)) + 1  # +1 because node ids are 1-indexed

    def steer(self, x_near: np.ndarray, x_rand: np.ndarray) -> np.ndarray:
        """
        Computes the point to actually add to the tree when extending from
        x_near towards x_rand, capping the step at delta_max.

        Parameters:
        x_near (np.ndarray): The existing tree node being extended from.
        x_rand (np.ndarray): The point being steered towards.

        Returns:
        np.ndarray: x_rand itself if it is already within delta_max of x_near,
                    otherwise the point delta_max away from x_near in that direction.
        """
        direction = x_rand - x_near
        dist = np.linalg.norm(direction)
        if dist <= self.delta_max:
            return x_rand
        return x_near + direction / dist * self.delta_max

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

    def check_out_of_bounds(self, position: np.ndarray):
        """
        Checks if a point is out of bounds of the defined frame.

        Parameters:
        position (np.ndarray): The point to check for out-of-bounds.

        Returns:
        bool: True if the point is out of bounds, False otherwise.
        """
        if np.any(position < self.frame_lower_left) or np.any(position > self.frame_upper_right):
            return True
        return False

    def get_distance(self, position_a: np.ndarray, position_b: np.ndarray) -> float:
        """
        Calculates the Euclidean distance between two positions.

        Parameters:
        position_a (np.ndarray): The first position.
        position_b (np.ndarray): The second position.

        Returns:
        float: The Euclidean distance between the two positions.
        """
        return np.linalg.norm(position_a - position_b)

    def add_edge(self, start_node: int, end_node: int, cost: float):
        """
        Adds an edge between two nodes.

        Parameters:
        start_node (int): The starting node index.
        end_node (int): The ending node index.
        cost (float): The cost of the edge.
        """
        self.edges.append((int(start_node), int(end_node), cost))

    def add_path(self, node: int):
        """
        Adds a node to the path.

        Parameters:
        node (int): The node index to add to the path.
        """
        self.path.append(node)

    def reconstruct_path(self, goal_id: int):
        """
        Rebuilds self.path by walking parent pointers from goal_id back to the
        root, then reversing the result so it reads start -> ... -> goal_id.

        Parameters:
        goal_id (int): The id of the node at which the goal was reached.
        """
        path = [goal_id]
        while self.parent_of[path[-1]] != path[-1]:
            path.append(self.parent_of[path[-1]])
        path.reverse()
        self.path = path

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

    def export_path(self):
        """
        Exports the path to a CSV file.
        """
        # map row indices back to the node IDs expected downstream
        path_ids = [i for i in self.path]
        print(f"[INFO] Path found: {path_ids}")
        # pd.DataFrame([path_ids]).to_csv(self.path_file, index=False, header=False)
        export_csv(np.array([path_ids]), self.path_file)

    def run(self):
        """
        Runs the RRT algorithm until the goal is reached.

        Standard RRT loop: sample a point, steer from its nearest tree node
        towards it by at most delta_max, and if the resulting segment is
        free of collisions and in bounds, add it to the tree. Once a new
        node is close enough to the goal (and the segment to it is clear),
        connect to the goal and reconstruct the path from the parent chain.
        """
        iteration = 0
        print(f"Starting RRT algorithm from {self.start} to {self.goal}")
        while not self.goal_reached and iteration < MAX_ITERATIONS:
            x_rand = self.sample_free()
            near_id = self.nearest(x_rand)
            x_near = self._positions[near_id - 1]
            x_new = self.steer(x_near, x_rand)

            if (not self.check_out_of_bounds(x_new) and not self.check_collision(x_near, x_new)):
                new_id = self._insert_node(node_id=len(self.nodes) + 1,
                                           position=x_new,
                                           parent_id=near_id)

                if (self.get_distance(x_new, self.goal) < self.delta_max and
                        not self.check_collision(x_new, self.goal)):
                    goal_id = self._insert_node(node_id=len(self.nodes) + 1,
                                                position=self.goal,
                                                parent_id=new_id)
                    self.goal_reached = True
                    self.reconstruct_path(goal_id)
                    print("Goal reached!")
                    break

            iteration += 1
            if iteration % 500 == 0:
                print(f"Iteration: {iteration}, tree size: {len(self.nodes)}")

        if not self.goal_reached:
            print("Maximum iterations reached. Goal not reached.")

        # Export the edges, nodes, and path to CSV files
        self.export_edges()
        self.export_nodes()
        self.export_path()


if __name__ == "__main__":
    # Example usage of the RRT class
    start = np.array([-0.5, -0.5])
    goal = np.array([0.5, 0.5])
    curr_path = os.getcwd()
    obstacles_file = f"{curr_path}/RRT_result/obstacles.csv"
    edges_file = f"{curr_path}/RRT_result/edges.csv"
    nodes_file = f"{curr_path}/RRT_result/nodes.csv"
    path_file = f"{curr_path}/RRT_result/path.csv"
    frame_upper_right = goal
    frame_lower_left = start

    rrt = RRT(start=start,
              goal=goal,
              obstacles_file=obstacles_file,
              edges_file=edges_file,
              nodes_file=nodes_file,
              path_file=path_file,
              delta_max=DELTA_MAX,
              frame_upper_right=frame_upper_right,
              frame_lower_left=frame_lower_left)
    rrt.run()
    scene = DrawScene(edges_file=edges_file, nodes_file=nodes_file, path_file=path_file, obstacles_file=obstacles_file, left_lower_point=frame_lower_left, right_upper_point=frame_upper_right)
    scene.draw()
    scene.show()
