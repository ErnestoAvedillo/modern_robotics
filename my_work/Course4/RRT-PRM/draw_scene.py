import matplotlib.pyplot as plt
import os
from import_export_csv import import_csv


class DrawScene:
    """
    A class to handle the drawing of the RRT (Rapidly-exploring Random Tree) scene.

    Attributes:
        rrt (RRT): An instance of the RRT class containing nodes, edges, and obstacles.
    """

    def __init__(self,
                 edges_file: str,
                 nodes_file: str,
                 path_file: str,
                 obstacles_file: str,
                 left_lower_point: tuple,
                 right_upper_point: tuple):
        """
        Initializes the DrawScene with an RRT instance.

        Parameters:
            rrt (RRT): An instance of the RRT class.
        """
        self.edges = import_csv(edges_file)
        self.nodes = import_csv(nodes_file)
        self.path = import_csv(path_file).flatten()
        self.obstacles = import_csv(obstacles_file)
        self.ax = plt.gca()  # Get the current axis for plotting
        self.left_lower_point = left_lower_point
        self.right_upper_point = right_upper_point

    def __draw_circle(self, center, radius, color='r'):
        """
        Draws a circle on a given matplotlib axis.

        Parameters:
        ax (matplotlib.axes.Axes): The axis to draw the circle on.
        center (tuple): The (x, y) coordinates of the circle's center.
        radius (float): The radius of the circle.
        color (str): The color of the circle.
        """
        circle = plt.Circle(center, radius, color=color, fill=False)
        self.ax.add_artist(circle)

    def draw_obstacles(self):
        """
        Draws obstacles on a given matplotlib axis.

        """
        for obstacle in self.obstacles:
            center = (obstacle[0], obstacle[1])
            radius = obstacle[2] / 2  # Assuming the third column is the diameter
            self.__draw_circle(center, radius, color='k')

    def draw_path(self):
        """
        Draws a path on a given matplotlib axis.

        """
        for i in range(len(self.path) - 1):
            start_node = self.nodes[self.path[i] - 1]
            end_node = self.nodes[self.path[i + 1] - 1]
            self.ax.plot([start_node[1], end_node[1]], [start_node[2], end_node[2]], 'r')

    def draw_edges(self):
        """
        Draws edges on a given matplotlib axis.

        """
        for edge in self.edges:
            start_node = self.nodes[int(edge[0]) - 1]
            end_node = self.nodes[int(edge[1]) - 1]
            self.ax.plot([start_node[1], end_node[1]], [start_node[2], end_node[2]], 'b-')

    def draw_frame(self):
        """
        Draws the frame of the scene on a given matplotlib axis.

        """
        self.ax.set_xlim(self.left_lower_point[0], self.right_upper_point[0])
        self.ax.set_ylim(self.left_lower_point[1], self.right_upper_point[1])
        self.ax.set_aspect('equal', adjustable='box')

    def draw(self):
        """
        Draws the RRT (Rapidly-exploring Random Tree) on a given matplotlib axis.

        Parameters:
        ax (matplotlib.axes.Axes): The axis to draw the RRT on.
        rrt (RRT): An instance of the RRT class containing nodes, edges, and obstacles.
        """
        self.draw_obstacles()
        self.draw_edges()
        self.draw_path()

    def show(self):
        plt.axis('equal')
        plt.show()


if __name__ == "__main__":
    try:
        curr_path = os.getcwd()
        edges_file = f"{curr_path}/edges.csv"
        nodes_file = f"{curr_path}/nodes.csv"
        path_file = f"{curr_path}/path.csv"
        obstacles_file = f"{curr_path}/obstacles.csv"
    except Exception as e:
        print(f"Error occurred: {e}")

    draw_scene = DrawScene(edges_file,
                           nodes_file,
                           path_file,
                           obstacles_file,
                           left_lower_point=(-0.5, -0.5),
                           right_upper_point=(0.5, 0.5))
    draw_scene.draw()
