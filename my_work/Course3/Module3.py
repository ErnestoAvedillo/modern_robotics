import modern_robotics as mr
import numpy as np

T = 5
t = 3

s = mr.QuinticTimeScaling(T, t)

print(f"Quintic Time Scaling at time {t} with total time {T}: {s}")

X1 = np.eye(4)
print(f"Initial configuration: \n{X1}")
X2 = np.array([[0, 0, 1, 1],
               [1, 0, 0, 2],
               [0, 1, 0, 3],
               [0, 0, 0, 1]])

print(f"Final configuration: \n{X2}")
T = 10
method = 3
N = 10
traj = mr.ScrewTrajectory(X1, X2, T, N, method)
for i in range(N):
    print(f"Trajectory {i} at time {i * T / (N - 1)}: \n{traj[i]}")

method = 5
traj5 = mr.CartesianTrajectory(X1, X2, T, N, method)
for i in range(N):
    print(f"Cartesian Trajectory {i} at time {i * T / (N - 1)}: \n{traj5[i]}")
