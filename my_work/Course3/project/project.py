import modern_robotics as mr
import numpy as np
import pandas as pd
# tqdm provides a progress bar for loops, which is useful for long-running simulations
from tqdm import tqdm

def save_to_csv(filename, data):
    """Saves the given data to a CSV file with the specified filename.
    Args:
        filename: The name of the file to save the data to.
        data: The data to be saved, which should be a list of lists or a 2D array.
    """
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False, header=False)
    print(f"\n[INFO] File saved successfully in file: {filename}")


def Range_Kutta4Step(theta, dtheta, tau, g, Ftip, Mlist, Glist, Slist):
    """This function determines the next state using the 4th-order Runge-Kutta method
    Args:
        theta: The current joint angles.
        dtheta: The current joint velocities.
        tau: The current joint torques.
        g: The gravity vector.
        Ftip: The end-effector wrench.
        Mlist: The list of link frames.
        Glist: The list of link inertias.
        Slist: The list of screw axes.
    Returns:
        theta_next: The next joint angles.
        dtheta_next: The next joint velocities.
        ddtheta_next: The next joint accelerations.
    """
    ddtheta1 = mr.ForwardDynamics(theta, dtheta, tau, g, Ftip, Mlist, Glist, Slist)
    theta1, dtheta1 = mr.EulerStep(theta, dtheta, ddtheta1, 0.5 * dt)
    ddtheta2 = mr.ForwardDynamics(theta1, dtheta1, tau, g, Ftip, Mlist, Glist, Slist)
    theta2, dtheta2 = mr.EulerStep(theta1, dtheta1, ddtheta2, 0.5 * dt)
    ddtheta3 = mr.ForwardDynamics(theta2, dtheta2, tau, g, Ftip, Mlist, Glist, Slist)
    theta3, dtheta3 = mr.EulerStep(theta2, dtheta2, ddtheta3, 0.5 * dt)
    ddtheta4 = mr.ForwardDynamics(theta3, dtheta3, tau, g, Ftip, Mlist, Glist, Slist)
    theta4, dtheta4 = mr.EulerStep(theta3, dtheta3, ddtheta4, 0.5 * dt)
    ddtheta4 = mr.ForwardDynamics(theta4, dtheta4, tau, g, Ftip, Mlist, Glist, Slist)
    theta_next = theta + (dt / 6) * (dtheta + 2 * dtheta1 + 2 * dtheta2 + dtheta3)
    dtheta_next = (dtheta1 + 2 * dtheta2 + 2 * dtheta3 + dtheta4) / 6
    ddtheta_next = (ddtheta1 + 2 * ddtheta2 + 2 * ddtheta3 + ddtheta4) / 6

    return [theta_next, dtheta_next, ddtheta_next]


def simulate(thetalist, dthetalist, tau, g, Ftip, Mlist, Glist, Slist, dt, max_iterations):
    """Simulates the robot's motion over a specified number of iterations.
    Args:
        thetalist: The initial joint angles.
        dthetalist: The initial joint velocities.
        tau: The current joint torques.
        g: The gravity vector.
        Ftip: The end-effector wrench.
        Mlist: The list of link frames.
        Glist: The list of link inertias.
        Slist: The list of screw axes.
        dt: The time step.
        max_iterations: The maximum number of iterations to simulate.
    Returns:
        theta_positions: A list of the joint angles at each time step.
    """
    theta_positions = []

    for i in tqdm(range(max_iterations)):
        [thetalistNext, dthetalistNext, _] = Range_Kutta4Step(thetalist, dthetalist, tau, g, Ftip, Mlist, Glist, Slist)
        thetalist = thetalistNext
        dthetalist = dthetalistNext
        theta_positions.append(thetalist)

    return theta_positions


# Define the robot's parameters given in the problem statement.
# These include the transformation matrices between links (Mlist),
# the link inertias (Glist), and the screw axes (Slist).
# The initial joint angles, velocities, and torques are also defined,
# along with the gravity vector and end-effector wrench.


M01 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.089159], [0, 0, 0, 1]]
M12 = [[0, 0, 1, 0.28], [0, 1, 0, 0.13585], [-1, 0, 0, 0], [0, 0, 0, 1]]
M23 = [[1, 0, 0, 0], [0, 1, 0, -0.1197], [0, 0, 1, 0.395], [0, 0, 0, 1]]
M34 = [[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0.14225], [0, 0, 0, 1]]
M45 = [[1, 0, 0, 0], [0, 1, 0, 0.093], [0, 0, 1, 0], [0, 0, 0, 1]]
M56 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.09465], [0, 0, 0, 1]]
M67 = [[1, 0, 0, 0], [0, 0, 1, 0.0823], [0, -1, 0, 0], [0, 0, 0, 1]]
G1 = np.diag([0.010267495893, 0.010267495893,  0.00666, 3.7, 3.7, 3.7])
G2 = np.diag([0.22689067591, 0.22689067591, 0.0151074, 8.393, 8.393, 8.393])
G3 = np.diag([0.049443313556, 0.049443313556, 0.004095, 2.275, 2.275, 2.275])
G4 = np.diag([0.111172755531, 0.111172755531, 0.21942, 1.219, 1.219, 1.219])
G5 = np.diag([0.111172755531, 0.111172755531, 0.21942, 1.219, 1.219, 1.219])
G6 = np.diag([0.0171364731454, 0.0171364731454, 0.033822, 0.1879, 0.1879, 0.1879])
Glist = [G1, G2, G3, G4, G5, G6]
Mlist = [M01, M12, M23, M34, M45, M56, M67] 
Slist = [[0,         0,         0,         0,        0,        0],
         [0,         1,         1,         1,        0,        1],
         [1,         0,         0,         0,       -1,        0],
         [0, -0.089159, -0.089159, -0.089159, -0.10915, 0.005491],
         [0,         0,         0,         0,  0.81725,        0],
         [0,         0,     0.425,   0.81725,        0,  0.81725]]

thetalist = np.array([0, 0, 0, 0, 0, 0])
dthetalist = np.array([0, 0, 0, 0, 0, 0])
ddthetalist = np.array([0, 0, 0, 0, 0, 0])
g = np.array([0, 0, -9.81])
Ftip = np.array([0, 0, 0, 0, 0, 0])
tau = np.array([0, 0, 0, 0, 0, 0])
dt = 0.01

print("\n[INFO] Starting simulation 1...")
max_iterations = 300
theta_positions = []
theta_positions = simulate(thetalist, dthetalist, tau, g, Ftip, Mlist, Glist, Slist, dt, max_iterations)

save_to_csv("simulation1.csv", theta_positions)

print("\n[INFO] Starting simulation 2...")
thetalist = np.array([0, -1, 0, 0, 0, 0])
max_iterations = 500
theta_positions = []
theta_positions = simulate(thetalist, dthetalist, tau, g, Ftip, Mlist, Glist, Slist, dt, max_iterations)

save_to_csv("simulation2.csv", theta_positions)