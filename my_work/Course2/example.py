import modern_robotics as mr
import numpy as np

M= np.array([[1,0,0,2],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
print("M = ")
print(M)
Blist = np.array([[0, 0, 1, 0, 2, 0], [0, 0, 1, 0, 1, 0]]).T
thetalist_new = np.array((0, 0))
thetalist = np.array((0, np.pi/6))
wb = 100
vb = 100
while wb > 0.01 or vb > 0.01:
    print("Blist = ")
    print(Blist)
    Tb = mr.FKinBody(M, Blist, thetalist)
    print("Tb = ")
    print(Tb)
    Td = np.array([[-0.5, -0.866, 0, 0.366], [0.866, -0.5, 0, 1.366], [0, 0, 1, 0], [0, 0, 0, 1]])
    Tbd = mr.TransInv(Tb) @ Td
    print("Tbd = ")
    print(Tbd)
    Vb = mr.se3ToVec(mr.MatrixLog6(Tbd))
    print("Vb = ")
    print(Vb)
    wb = Vb[2]
    vb = np.linalg.norm(Vb[3:5])
    JBody = mr.JacobianBody(Blist, thetalist)
    print("JBody = ")
    print(JBody)
    thetalist_new = thetalist + np.linalg.pinv(JBody) @ Vb
    print("thetalist_new = ")
    print(thetalist_new * 180/np.pi)
    print("wb = ")
    print(wb)
    print("vb = ")
    print(vb)
    thetalist = thetalist_new
    input("Press Enter to continue...")