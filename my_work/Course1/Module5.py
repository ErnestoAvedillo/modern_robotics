import modern_robotics as mr
import numpy as np
from math import sin, cos
from math import pi

# Ejercicio 1 Modulo5
Xa1 = np.array([0, 0, 1])
print("Xa1 = ", Xa1)
ya2 = np.array([-1, 0, 0])
print("ya2 = ", ya2)
za3 = np.cross(Xa1, ya2)
print("z3 = ", za3 )
pa= np.array([0,0,1])
print("pa = ", pa)
# Concatenate xa1, ya2, za3, and pa into transformation matrix
Rsa = np.vstack([Xa1, ya2, za3]).T
print("Rsa = \n", Rsa)
Tsa = np.column_stack([Rsa, pa])
Tsa = np.vstack([Tsa, [0, 0, 0, 1]])
print("Tsa = \n", Tsa)
Tas = np.column_stack([Rsa.T, -Rsa.T @ pa])
Tas = np.vstack([Tas, [0, 0, 0, 1]])
print("Tas = \n", Tas)

# Ejercicio 2 Modulo5
xb1 = np.array([1, 0, 0])
print("xb1 = ", xb1)
yb2 = np.array([0, 0, -1])
print("yb2 = ", yb2)
zb3 = np.cross(xb1, yb2)
print("zb3 = ", zb3)
Rsb = np.vstack([xb1, yb2, zb3]).T
print("Rsb = \n", Rsb)
pb= np.array([0,2,0])
print("pb = ", pb)
# Concatenate xb1, yb2, zb3, and pb into transformation matrix
Tsb = np.column_stack([Rsb, pb])
Tsb = np.vstack([Tsb, [0, 0, 0, 1]])
print("Tsb = \n", Tsb)
Tbs = np.column_stack([Rsb.T, -Rsb.T @ pb])
Tbs = np.vstack([Tbs, [0, 0, 0, 1]])
print("Tbs = \n", Tbs)

#Ejercicio 4 Modulo5
Tab = Tas @ Tsb
print("Tab = \n", Tab)
#Ejercicio 5 Modulo5
point_p_b = np.array([1,2,3,1])
point_p_s =  Tsb @point_p_b
print("pbb = ", point_p_s)


#Ejercicio 7 Modulo5
AdTas = mr.Adjoint(Tas)
print("AdTbas = \n", AdTas)
Vs = np.array([3,2,1,-1,-2,-3])
Va = AdTas @ Vs
print("Va = ", Va)

#Ejercicio 8 Modulo5
theta = np.arccos((np.trace(Rsa) - 1)  / 2)
print("theta = ", theta)
AxisAng6, theta_a = mr.AxisAng6(Tsa)
print("theta = ", theta_a)

#Ejercicio 9 Modulo5
V= np.array([0,1,2,3,0,0])
Vse3 = mr.VecTose3(V)
matrix_exp = mr.MatrixExp6(Vse3)
print("MatrixExp6 = \n", matrix_exp)
print("Vse3 = \n", Vse3)
module = np.linalg.norm(V[0:3])
print("module = ", module)
unit_rotation = V[0:3]/module
print("unit_rotation = ", unit_rotation)
rotation_matrix = np.eye(3) + sin(module) * mr.VecToso3(unit_rotation) + (1 - cos(module)) * np.dot(mr.VecToso3(unit_rotation), mr.VecToso3(unit_rotation))
print("rotation_matrix = \n", rotation_matrix)
print("V[3:6] = ", V[3:6])
module_velocity = V[3:6] / module
# module_velocity = np.linalg.norm(V[3:6])
print("module_velocity = ", module_velocity)
unit_velocity = V[3:6]/module
print("unit_velocity = ", unit_velocity)
traslation_matrix = np.eye(3) * module + (1 - cos(module)) * mr.VecToso3(unit_rotation) + (module - sin(module)) * np.dot(mr.VecToso3(unit_rotation), mr.VecToso3(unit_rotation))
print("traslation_matrix = \n", traslation_matrix)
transpation_vector = np.dot(traslation_matrix, unit_velocity)
matrix_exp_manual = np.eye(4)
matrix_exp_manual[0:3, 0:3] = rotation_matrix
matrix_exp_manual[0:3, 3] = transpation_vector[0:3]
print("matrix_exp_manual = \n", matrix_exp_manual)

#Ejercicio 10 Modulo5
Fb= np.array([1,0,0,2,1,0])
AdTbs = mr.Adjoint(Tbs)
Fs= Fb @ AdTbs
print("Fs = ", Fs)

#Ejercicio 11 Modulo5
T= np.array([[0, -1, 0, 3], [1, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]])
T_inv = mr.TransInv(T)
print("T_inv = \n", T_inv)
#Ejercicio 12 Modulo5
Vs = np.array([1,0,0,0,2,3])
se_matrix = mr.VecTose3(Vs)
print("se_matrix = \n", se_matrix)
#Ejercicio 13 Modulo5
s= np.array([1, 0, 0])
p= np.array([0, 0, 2])
h = 1
Screw_to_axis = mr.ScrewToAxis(p, s, h)
print("Screw_to_axis = ", Screw_to_axis)
#Ejercicio 14 Modulo5
S_theta = np.array([[0,-1.5708,0,2.3562], [1.5708,0,0,-2.3562], [0,0,0,1], [0,0,0,0]])
print("Screw_exp = \n", T)
#Ejercicio 15 Modulo5
S_theta = mr.MatrixLog6(T)
print("S_theta = \n", S_theta)