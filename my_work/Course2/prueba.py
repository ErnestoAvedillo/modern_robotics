import modern_robotics as mr
import numpy as np


M = np.array([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
print("M = ")
print(M)
Slist = np.array([[0, 0, 1, 0, 0, 0]]).T
thetalist = np.array(([np.pi/2]))
Ts = mr.FKinSpace(M, Slist, thetalist)
print("Slist = ")
print(Slist)
print("Ts = ")
print(Ts)
Blist = np.array([[0, 0, 1, 0, 1, 0]]).T
print("Blist = ")
print(Blist)
Tb = mr.FKinBody(M,Blist,thetalist)
print("Tb = ")
print(Tb)