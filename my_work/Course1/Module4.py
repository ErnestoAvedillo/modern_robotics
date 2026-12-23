import modern_robotics as mr
import numpy as np
from math import sin, cos
from math import pi

def test_1():
    Slist = [[0, 0, 1, 0, 2, 0], [0, 1, 0, -2, 0, 0], [0, 1, 0, -2, 0, 1]]
    M = [[1, 0, 0, 3], [0, 1, 0, 2], [0, 0, 1, 1], [0, 0, 0, 1]]
    thetalist = [pi/6, pi/3, pi/4]
    print("Slist = ", Slist)
    print("M = ", M)
    print("thetalist = ", thetalist)
    T = mr.FKinSpace(M, Slist, thetalist)
    print("End-effector configuration T = ", T)


if __name__ == "__main__":
    #test_1()
    a = np.array([1, 2, 0])
    a = a.T
    module = np.linalg.norm(a)
    print("module = ", module)
    a = a/module
    identity = np.eye(3)
    mat_exp = identity + sin(module) * mr.VecToso3(a) + (1 - cos(module)) * np.dot(mr.VecToso3(a), mr.VecToso3(a))
    print("mat_exp = ", mat_exp)
    a = np.array([1, 2, 0])
    B = a.T
    c = mr.VecToso3(B)
    d = mr.MatrixExp3(c)
    print("B = ", B)
    print("c = ", c)
    print("d = ", d)

    a= np.array([[0, 0.5, -1], [-0.5, 0, 2], [1, -2, 0]])
    print("ejercicio 11;\n a = ", a)
    d = mr.MatrixExp3(a)
    print("d = ", d)

    a= np.array([1, 2, 0.5]).T
    print("ejercicio 10;\n a = ", a)
    b= mr.VecToso3(a)
    print("VecToso3 = ", b)
"""

    e=  np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    f = mr.MatrixLog3(e)
    print("f = ", f)
    a= np.array([1,2,3])
    b= mr.VecToso3(a)
    print("b = ", b)
    c = mr.MatrixExp3(b)
    print("c = ", c)
    a= np.array([[0,0,1],[1,0,0],[0,-1,0]])
    b = mr.MatrixLog3(a)
    print("b = ", b)"""