import modern_robotics as mr
import numpy as np
import pandas as pd

def init_thetalist(Tsd, M, L1, L2, W1, W2, H1, H2):
    # 1. Extracter the desired orientation R_sd and position 
    # p_sd of the end-effector from Tsd
    R_sd = Tsd[0:3, 0:3]
    p_sd = Tsd[0:3, 3]

    # 2. Calculate the position of the Wrist Center
    # Back off the distance of the last link in the 
    # direction of the end-effector's approach vector 
    # (which is the third column of R_sd)
    z_offset_muñeca = L2
    p_w = p_sd - R_sd @ np.array([0, 0, z_offset_muñeca])

    x_w, y_w, z_w = p_w[0], p_w[1], p_w[2]

    # 3. Calculate theta 1 taking into account the wrist position
    # and the lateral offset of the robot
    R_muñeca = np.hypot(x_w, y_w)
    offset_lateral = W1 + W2

    if R_muñeca < offset_lateral:
        # In case is a mathematically impossible zone, we use direct approximation
        theta1 = np.arctan2(y_w, x_w)
    else:
        theta1 = np.arctan2(y_w, x_w) - np.arcsin(offset_lateral / R_muñeca)

    # 4.Project over the plane of the arm to find Theta 2 and Theta 3
    # We subtract the effect of the base rotation and the heights H1, H2
    r_planar = np.sqrt(x_w**2 + y_w**2 - offset_lateral**2)
    z_planar = z_w - (H1 - H2)

    d_muñeca = np.sqrt(r_planar**2 + z_planar**2)
    a1 = L1 # Length of the first union  (Hombro-Codo)
    a2 = L2 # Length of the second union  (Codo-Muñeca)

    # Cosinus law (Theta 3)
    cos_theta3 = np.clip((d_muñeca**2 - a1**2 - a2**2) / (2 * a1 * a2), -1.0, 1.0)
    theta3 = np.arccos(cos_theta3)

    # Cosine law for the shoulder (Theta 2)
    k1 = a1 + a2 * np.cos(theta3)
    k2 = a2 * np.sin(theta3)
    theta2 = np.arctan2(z_planar, r_planar) - np.arctan2(k2, k1)

    # Return 3 first joint angles as the initial guess for thetalist0,
    # and set the rest to 0
    return theta1, theta2, theta3


def save_to_csv(filename, data):
    """Saves the given data to a CSV file with the specified filename."""
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False, header=False)
    print(f"\n[INFO] File saved successfully in file: {filename}")


def save_log_file(filename, log_text):
    with open(filename, 'w') as f:
        f.write(log_text)
    print(f"\n[INFO] Log file saved successfully in file: {filename}")


def print_iteration(iter, thetalist, Td, Vb, success=False):
    log_text = f"Iteration {iter}\n"
    log_text += f"joint vector: {thetalist}\n"
    log_text += f"SE(3) end-effector config:\n{Td}\n"
    log_text += f"error twist V_b: {Vb}\n"
    log_text += f"angular error magnitude ||omega_b||: {np.linalg.norm(Vb[0:3])}\n"
    log_text += f"linear error magnitude ||v_b||: {np.linalg.norm(Vb[3:6])}\n"
    log_text += f"success: {success}\n"
    log_text += "-----------------------------\n"
    print(log_text)
    # input("Press Enter to continue...")
    return log_text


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
        data.append(list(thetalist))

        log_text += print_iteration(i, thetalist, T, Vb)

        err_omega_satisfied = np.linalg.norm([Vb[0], Vb[1], Vb[2]]) < eomg
        err_v_satisfied = np.linalg.norm([Vb[3], Vb[4], Vb[5]]) < ev
        if err_omega_satisfied and err_v_satisfied:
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
    # Save data for CSV output
    save_to_csv("iterates.csv", data)
    # Save log data to a text file
    save_log_file("log.txt", log_text)
    return (thetalist, success)


if __name__ == "__main__":
    # Define robot parameters
    W1 = 109
    W2 = 82
    L1 = 425
    L2 = 392
    H1 = 89
    H2 = 95
    # Define the home configuration M, the screw axes Blist,
    # the desired end-effector configuration Tsd, and the initial
    # guess thetalist0
    M= np.array([[-1, 0, 0, L1 + L2],
                 [0, 0, 1, W1 + W2],
                 [0, 1, 0, H1 - H2],
                 [0, 0, 0, 1]])

    # Define the desired end-effector configuration Tsd
    Tsd = np.array([[0, 1, 0, -500],
                    [0, 0, -1, 100],
                    [-1, 0, 0, 100],
                    [0, 0, 0, 1]])

    # Find an initial guess for thetalist0 using the wrist 
    # position and the cosine law
    theta1, theta2, theta3 = init_thetalist(Tsd, M, L1, L2, W1, W2, H1, H2)
    thetalist0 = np.array((theta1, theta2, theta3, 0, 0, 0))
    Blist = np.array([[0, 1, 0, W1 + W2, 0, L1 + L2],
                      [0, 0, 1, H2, -L1 - L2, 0],
                      [0, 0, 1, H2, -L2, 0],
                      [0, 0, 1, H2, 0, 0],
                      [0, -1, 0, -W2, 0, 0],
                      [0, 0, 1, 0, 0, 0]]).T

    max_iterations = 200
    eomg = 0.001
    ev = 0.0001
    thetalist_new, success = IKinBodyIterates(Blist, M, Tsd, thetalist0, eomg, ev)

    print("Final joint angles:", thetalist_new)
    print("Success:", success)
