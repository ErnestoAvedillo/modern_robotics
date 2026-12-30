"""Spatial inertia matrices: change of frame and simple shapes."""
import modern_robotics as mr
import numpy as np


def transform_G(G, T):
    """Returns the spatial inertia G of a piece, seen from another frame.

    parameters:
        G: spatial inertia in the frame of the piece {p}, 6x6
        T: pose of {p} in the new frame {a}, 4x4 (T_ap)
    returns:
        spatial inertia of the same piece in {a}, 6x6
    """
    A = mr.Adjoint(mr.TransInv(T))
    return A.T @ G @ A


def make_G(mass, com, inertia):
    """Constructs the spatial inertia matrix of a rigid body given its mass,
    center of mass, and 3x3 inertia matrix about the COM in the body frame.

    parameters:
        mass: mass of the body
        com: 3x1 vector of the center of mass in the body frame
        inertia: 3x3 inertia matrix about the COM in the body frame
    returns:
        6x6 spatial inertia matrix
    """
    G = np.zeros((6, 6))
    G[:3, :3] = inertia + mass * mr.VecToso3(com) @ mr.VecToso3(com).T
    G[:3, 3:] = mass * mr.VecToso3(com)
    G[3:, :3] = -mass * mr.VecToso3(com)
    G[3:, 3:] = mass * np.eye(3)
    return G


def split_G(G):
    """Splits a spatial inertia matrix into its mass, center of mass,
    and 3x3 inertia matrix about the COM.

    parameters:
        G: 6x6 spatial inertia matrix
    returns:
        mass: mass of the body
        com: 3x1 vector of the center of mass in the body frame
        inertia: 3x3 inertia matrix about the COM in the body frame
    """
    if np.isclose(np.trace(G[3:, 3:]), 0.0):
        return 0.0, np.zeros(3), G[:3, :3]
    mass = np.trace(G[3:, 3:]) / 3
    com_skew = G[:3, 3:] / mass
    com = np.array([com_skew[2, 1], com_skew[0, 2], com_skew[1, 0]])
    inertia = G[:3, :3] - mass * mr.VecToso3(com) @ mr.VecToso3(com).T
    return mass, com, inertia


def cube_inertia(mass, side_length):
    """Returns the inertia matrix of a cube about its center of
    mass in the body frame.

    parameters:
        mass: mass of the cube
        side_length: length of the cube's side
    returns:
        3x3 inertia matrix about the COM in the body frame
    """
    Inertia = (1/6) * mass * side_length**2 * np.eye(3)
    return Inertia
