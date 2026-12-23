""" This code is done to calculate the shortest path using A* logic"""

import pandas as pd
import numpy as np
# set the file path of nodes and edges
NODES = "./results/nodes.csv"
EDGES = "./results/edges.csv"
PATH = "./results/path.csv"

def import_nodes(filename: str):
    """This function opens the nodes filename and set 
    parameters:str, path to the csv file
    returns:np array with the information of the nodes
            int with the length of the nodes"""
    df = pd.read_csv(filepath_or_buffer=filename, header=None, comment="#")
    nodes = df.to_numpy()
    nr_nodes = len(df)
    if len(df.columns) != 4:
        raise RuntimeError("The format of the file is not correct. Should have at least 4 columns")
    return nodes, nr_nodes


def import_edges(filename: str, nodes: int):
    """This function opens the edges filename and set 
    parameters:str, path to the csv file
    returns:np array with the information of the edges"""
    df = pd.read_csv(filepath_or_buffer=filename, header=None, comment="#")
    # edges = np.full((nodes,nodes), np.inf)
    edges = df.to_numpy()
    if len(df.columns) != 3:
        raise RuntimeError("The format of the file is not correct. Should have at least 4 columns")
    return edges


def A_star(nodes: np.array, edges: np.array):
    """develop teh A* routine
    parameters: np nodes array
                np edges array
    """
    if nodes.shape[1] != 4 or edges.shape[1] != 3:
        raise RuntimeError("Either the format of the nodes or edges is not correct. ")
    # Row layout of the `cost` matrix, one column per node.
    NODE = 0
    PAST_COST = 1
    OPTIMISTIC_COST = 2
    EST_TOT_COST = 3
    PARENT_NODE = 4
    # initialise the cost array
    cost = np.zeros((5, nodes.shape[0]))
    cost[NODE, :] = nodes[:, 0]
    cost[PAST_COST, :] = np.inf
    cost[PAST_COST, 0] = 0  # start node has zero past cost
    cost[OPTIMISTIC_COST, :] = nodes[:, 3]  # heuristic cost-to-go from the nodes file
    cost[EST_TOT_COST, :] = np.inf
    cost[EST_TOT_COST, 0] = nodes[0, 3]
    cost[PARENT_NODE, :] = None

    # NOTE: this relaxes every edge exactly once, in a single pass sorted by
    # target node, rather than using an open/closed priority queue as in
    # classic A*. It only produces the correct shortest path if the edges
    # are already ordered so that a node's best parent is relaxed before
    # the node itself is used as a parent.
    sorted_edges = edges[edges[:, 1].argsort()]
    for edge in sorted_edges:
        cur = int(edge[0] - 1)
        parent = int(edge[1] - 1)
        edge_cost = edge[2]
        print(f"analizando el edge {parent + 1}-{cur + 1}")
        print(f"costes:{cost[PAST_COST, cur]} > {cost[PAST_COST, parent]} + {edge_cost}")
        if (cost[PAST_COST, cur] > cost[PAST_COST, parent] + edge_cost):
            cost[PARENT_NODE, cur] = parent + 1
            cost[PAST_COST, cur] = cost[PAST_COST, parent] + edge_cost
            cost[EST_TOT_COST, cur] = cost[PAST_COST:OPTIMISTIC_COST + 1, cur].sum()

    # Walk parent pointers back from the goal (last node) to the start to
    # recover the path; node ids in `cost` are 1-indexed while array
    # positions are 0-indexed, hence the "- 1" offsets throughout.
    current = nodes.shape[0] - 1
    parent = int(cost[PARENT_NODE, current])
    list = [current + 1]
    while parent is not None:
        list.append(parent)
        current = parent
        if not np.isnan(cost[PARENT_NODE, current - 1]):
            parent = int(cost[PARENT_NODE, current - 1])
        else:
            parent = None  # reached the start node (no parent recorded)
    return cost, sorted(list)


if __name__ == "__main__":
    nodes, nr_nodes = import_nodes(NODES)
    print(f"Number of nodes {nr_nodes}")
    print("Array is:")
    print(nodes)
    edges = import_edges(EDGES, nr_nodes)
    print("Edges is:")
    print(edges)
    cost, list = A_star(nodes, edges)
    print("cost matrix is")
    print ("matriz de costes")
    print(cost)
    print ("lista final")
    print (list)
    df = pd.DataFrame([list])
    df.to_csv(PATH, index=False,header=False)
