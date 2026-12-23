"""
Module for defining and working with robotic arm using screw theory and
modern robotics.
"""

from pydantic import BaseModel
import numpy as np
from segment import Segment, Vector, Rotation
import modern_robotics as mr


class Arm(BaseModel):
    """
    Represents a robotic arm composed of multiple segments.
    Provides methods to calculate transformations, screw axes,
    and joint angles.
    """
    list_segments: list[Segment]
    frame_origin: Vector
    frame_rotation: Rotation

    def get_T_0i_list(self):
        """Returns (T_list, M): T_list[i] is T_0i,
        the frame of joint i in home (n elements);
        M is the end-effector frame M_0e."""
        T_list = []
        T = np.eye(4)
        for segment in self.list_segments:
            T_list.append(T)
            T = T @ segment.get_T_next()
        Tlist = np.array(T_list)
        M = T
        return Tlist, M

    def get_T_b0(self):
        """Calculates the transformation matrix from the chassis frame {b}
        to the arm base frame {0}"""
        R = self.frame_rotation.as_matrix()
        p = self.frame_origin.as_vector()
        return mr.RpToTrans(R, p)

    def get_M(self):
        """Calculates the home configuration of the arm (end-effector frame
        relative to the arm base frame {0})"""
        _, M = self.get_T_0i_list()
        return M

    def get_Blist(self):
        """Calculates the list of screw axes in the body frame for the arm.
        It returns (Blist, M), where Blist is the list of screw axes in the
        body frame, and M is the home configuration of the end-effector."""
        Blist = []
        T_list, M = self.get_T_0i_list()
        M_inv = mr.TransInv(M)
        for i, segment in enumerate(self.list_segments):
            Ad_T = mr.Adjoint(M_inv @ T_list[i])
            Blist.append(Ad_T @ segment.get_screw_array())
        Blist = np.array(Blist).T
        return Blist, M

    def get_T_0e(self):
        """Calculates the transformation matrix from the base to the
        end-effector frame"""
        B, M = self.get_Blist()
        thetalist = self.get_thetalist()
        return mr.FKinBody(M, B, thetalist)

    def get_thetalist(self):
        """Returns the list of joint angles for the arm"""
        return [segment.theta for segment in self.list_segments]

    def get_Jacobian(self):
        """Calculates the body Jacobian for the arm"""
        B, _ = self.get_Blist()
        thetalist = self.get_thetalist()
        return mr.JacobianBody(B, thetalist)

    def update_thetas(self, segment_speeds):
        """Updates the joint angles for all segments based on the new
        velocities"""
        if len(segment_speeds) != len(self.list_segments):
            raise ValueError("Number of segment speeds must match"
                             " number of segments")
        for segment, speed in zip(self.list_segments, segment_speeds):
            segment.set_theta_dot(speed)
            # Check if the new speed would violate joint limits
            # If the joint would exceed its limits, stop its motion
            if segment.check_theta_limits(speed):
                speed = 0
                segment.set_theta_dot(speed)
            segment.update_theta()

    def step(self, segment_speeds):
        """Updates the joint angles for all segments based on their new
        velocities"""
        self.update_thetas(segment_speeds)

    def check_theta_limits(self, speeds):
        """Checks if any joint angles are outside their specified limits"""
        joints_exceeded = []
        for i, segment in enumerate(self.list_segments):
            if segment.check_theta_limits(speeds[i]):
                joints_exceeded.append(i)
        return joints_exceeded
