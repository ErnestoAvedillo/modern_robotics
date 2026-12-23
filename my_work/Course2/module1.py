import modern_robotics as mr
import numpy as np

M= np.array([[1,0,0,3.73],[0,1,0,0],[0,0,1,2.73],[0,0,0,1]])
Slist = np.array([[0,0,1,0,-1,0],[0,1,0,0,0,1],[0,1,0,1,0,2.73],[0,1,0,-0.73,0,3.73],[0,0,0,0,0,1],[0,0,1,0,-3.73,0]]).T
thetalist = np.array((-np.pi/2,np.pi/2,np.pi/3,-np.pi/4,1,np.pi/6))
Ts = mr.FKinSpace(M,Slist,thetalist)
print("Slist = ")
print(Slist)
print("Ts = ")
print(Ts)
Blist = np.array([[0,0,1,0,2.73,0],[0,1,0,2.73,0,-2.73],[0,1,0,3.73,0,-1],[0,1,0,2,0,0],[0,0,0,0,0,1],[0,0,1,0,0,0]]).T
print("Blist = ")
print(Blist)
Tb = mr.FKinBody(M,Blist,thetalist)
print("Tb = ")
print(Tb)