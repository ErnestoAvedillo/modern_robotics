import modern_robotics as mr
import numpy as np
import pandas

def print_iteration(iter, thetalist, Td, Vb):
    print(f"Iteration {iter}\n")
    print("joint vector:", thetalist)
    print("SE(3) end-effector config:\n", Td)
    print("error twist V_b:", Vb)
    print(f"angular error magnitude ||omega_b||: {np.linalg.norm(Vb[0:3])}")
    print(f"linear error magnitude ||v_b||: {np.linalg.norm(Vb[3:6])}")
    input("Press Enter to continue...")

def IKinBodyIterates(Blist, M, T, thetalist0, eomg, ev):
    """Computes inverse kinematics in the body frame for an open chain robot

    :param Blist: The joint screw axes in the end-effector frame when the
                  manipulator is at the home position, in the format of a
                  matrix with axes as the columns
    :param M: The home configuration of the end-effector
    :param T: The desired end-effector configuration Tsd
    :param thetalist0: An initial guess of joint angles that are close to
                       satisfying Tsd
    :param eomg: A small positive tolerance on the end-effector orientation
                 error. The returned joint angles must give an end-effector
                 orientation error less than eomg
    :param ev: A small positive tolerance on the end-effector linear position
               error. The returned joint angles must give an end-effector
               position error less than ev
    :return thetalist: Joint angles that achieve T within the specified
                       tolerances,
    :return success: A logical value where TRUE means that the function found
                     a solution and FALSE means that it ran through the set
                     number of maximum iterations without finding a solution
                     within the tolerances eomg and ev.
    Uses an iterative Newton-Raphson root-finding method.
    The maximum number of iterations before the algorithm is terminated has
    been hardcoded in as a variable called maxiterations. It is set to 20 at
    the start of the function, but can be changed if needed.

    Example Input:
        Blist = np.array([[0, 0, -1, 2, 0,   0],
                          [0, 0,  0, 0, 1,   0],
                          [0, 0,  1, 0, 0, 0.1]]).T
        M = np.array([[-1, 0,  0, 0],
                      [ 0, 1,  0, 6],
                      [ 0, 0, -1, 2],
                      [ 0, 0,  0, 1]])
        T = np.array([[0, 1,  0,     -5],
                      [1, 0,  0,      4],
                      [0, 0, -1, 1.6858],
                      [0, 0,  0,      1]])
        thetalist0 = np.array([1.5, 2.5, 3])
        eomg = 0.01
        ev = 0.001
    Output:
        (np.array([1.57073819, 2.999667, 3.14153913]), True)
    """
    # initialize thetalist to thetalist0, and rest of variables to default values
    thetalist = np.array(thetalist0).copy()
    i = 0
    maxiterations = 20
    # define a variable to save data for CSV output
    data = []
    success = False
    log_text = ""

    while i < maxiterations:
        i += 1
        # Use FKinBody to compute Tsb for the current thetalist
        Tb = mr.FKinBody(M, Blist, thetalist)
        
        # Compute Tbd = TransInv(Tsb) · Tsd
        Tbd = mr.TransInv(Tb) @ T
        
        # Use se3ToVec and MatrixLog6 to compute Vb from Tbd
        Vb = mr.se3ToVec(mr.MatrixLog6(Tbd))
        
        # Save data for CSV output
        data.append([i] + list(thetalist))

        err_omega_satisfied = np.linalg.norm([Vb[0], Vb[1], Vb[2]]) > eomg
        err_v_satisfied = np.linalg.norm([Vb[3], Vb[4], Vb[5]]) > ev
        if not err_omega_satisfied and not err_v_satisfied:
            success = True
            break
        # Use JacobianBody to compute the body Jacobian Jb for the current
        # thetalist
        Jb = mr.JacobianBody(Blist, thetalist)
        
        # Compute the change in joint angles thetalist = thetalist +
        # pinv(Jb) * Vb where pinv(Jb) is the pseudoinverse of Jb
        Jb_inv = np.linalg.pinv(Jb)
        # Update thetalist
        thetalist = thetalist + np.dot(Jb_inv, Vb)

    return (thetalist, success)



M= np.array([[1, 0, 0, 3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
print("M = ")
print(M)
Blist = np.array([[0, 0, 1, 0, 3, 0], [0, 0, 1, 0, 2, 0], [0, 0, 1, 0, 1, 0]]).T
print("Blist = ")
print(Blist)
thetalist = np.array((np.pi/4, np.pi/4, np.pi/4))
Td = np.array([[-0.585, -0.811, 0, 0.076], [0.811, -0.585, 0, 2.608], [0, 0, 1, 0], [0, 0, 0, 1]])
error = 100
iter = 0
while error > 0.01:
    Tb = mr.FKinBody(M, Blist, thetalist)
    print("Tb = ")
    print(Tb)
    Tbd = mr.TransInv(Tb) @ Td
    print("Tbd = ")
    print(Tbd)
    Vb = mr.se3ToVec(mr.MatrixLog6(Tbd))
    print("Vb = ")
    print(Vb)
    JBlist = mr.JacobianBody(Blist, thetalist)
    print(f"Iteration {iter}\n")
    print("joint vector:", thetalist)
    print("SE(3) end-effector config:\n", Td)
    print("error twist V_b:", Vb)
    print(f"angular error magnitude ||w_b||: {np.linalg.norm(Vb[0:3])}")
    print(f"linear error magnitude ||v_b||: {np.linalg.norm(Vb[3:6])}")
    input("Press Enter to continue...")
    thetalist = thetalist + np.linalg.pinv(JBlist) @ Vb
    error = np.linalg.norm(Vb)
    iter += 1
print("1- thetalist KING = ")
print(thetalist)
M= np.array([[1, 0, 0, 3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
print("M = ")
print(M)
Blist = np.array([[0, 0, 1, 0, 3, 0], [0, 0, 1, 0, 2, 0], [0, 0, 1, 0, 1, 0]]).T
print("Blist = ")
print(Blist)
thetalist = np.array((np.pi/4, np.pi/4, np.pi/4))
Td = np.array([[-0.585, -0.811, 0, 0.076], [0.811, -0.585, 0, 2.608], [0, 0, 1, 0], [0, 0, 0, 1]])
thetalist =IKinBodyIterates(Blist, M, Td, thetalist, 0.01, 0.001)
print("2- thetalist KING = ")
print(thetalist)