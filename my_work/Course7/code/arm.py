"""
Module for defining and working with robotic arm using screw theory and
modern robotics.
"""

from pydantic import (BaseModel,
                      field_validator,
                      model_validator,
                      ConfigDict
                      )
import numpy as np
from segment import Segment, Vector, Rotation
import modern_robotics as mr
from constants import BRAKING_TIME, GRAVITY
from inertia import transform_G


class Arm(BaseModel):
    """
    Represents a robotic arm composed of multiple segments.
    Provides methods to calculate transformations, screw axes,
    joint angles and the matrices needed for the dynamics.

    Input formats (they cannot be mixed):
        - Matrix format (URDF): T_b0.
        - Configuration format (JSON): frame_origin (metres) and
          frame_rotation (degrees), which convert_input turns into T_b0.

    Attributes:
        list_segments: Segments of the arm, from the base to the gripper.
        T_b0: Pose of the arm base frame {0} in the chassis frame {b}, 4x4.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)
    list_segments: list[Segment]
    T_b0: np.ndarray

    @model_validator(mode="before")
    @classmethod
    def convert_input(cls, data):
        """Accepts T_b0, or frame_origin and frame_rotation"""
        old_keys = {"frame_origin", "frame_rotation"}
        has_new = "T_b0" in data
        has_old = any(key in data for key in old_keys)
        if has_new == has_old:
            raise ValueError("Give either T_b0, or frame_origin and"
                             " frame_rotation")
        if has_new:
            return data
        missing = old_keys - data.keys()
        if missing:
            raise ValueError(f"Missing {sorted(missing)}")

        data = dict(data)
        p = Vector.model_validate(data.pop("frame_origin"))
        r = Rotation.model_validate(data.pop("frame_rotation"))
        data["T_b0"] = mr.RpToTrans(r.as_matrix(), p.as_vector())
        return data

    @field_validator("T_b0")
    def validate_T_b0(cls, v):
        if v.shape != (4, 4):
            raise ValueError("T_b0 must be a 4x4 matrix")
        return v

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
        """Returns the pose of the arm base frame {0} in the chassis
        frame {b}"""
        return self.T_b0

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
        """Returns the current joint angles (n values, rad; m if
        prismatic)"""
        theta_list = [segment.theta for segment in self.list_segments]
        return np.array(theta_list)

    def get_theta_dots(self):
        """Returns the current joint velocities (n values, rad/s; m/s if
        prismatic)"""
        theta_dot_list = [segment.theta_dot for segment in self.list_segments]
        return np.array(theta_dot_list)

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

    def get_max_thetas(self):
        """Returns the maximum joint angles for all segments
        (n values, rad; m if prismatic)"""
        max_thetas = [segment.max_theta for segment in self.list_segments]
        return np.array(max_thetas)

    def get_min_thetas(self):
        """Returns the minimum joint angles for all segments
        (n values, rad; m if prismatic)"""
        min_thetas = [segment.min_theta for segment in self.list_segments]
        return np.array(min_thetas)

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

    def get_G_list(self, payload_G=None):
        """Returns the spatial inertia matrix of each segment (n matrices,
        6x6). Each one is about the origin of its frame {i}, so it already
        includes the centre of mass. Use it only with get_M_list.

        parameters:
            payload_G: spatial inertia of the load in the end-effector frame
                {e}, 6x6. It is added to the last segment. None: no load
        """
        G_list = [segment.get_G() for segment in self.list_segments]
        if payload_G is not None:
            T_5e = self.list_segments[-1].T_next
            G_list[-1] += transform_G(payload_G, T_5e)
        return np.array(G_list)

    def get_M_list(self):
        """Returns the pose of each frame in the previous one, at home
        (n + 1 matrices, 4x4): {1} in {b}, {2} in {1}, ..., {e} in {n}.
        The first one is T_b0, because {0} and {1} coincide at home."""
        Mlist = [self.T_b0]
        for segment in self.list_segments:
            Mlist.append(segment.get_T_next())
        return np.array(Mlist)

    def get_S_list(self):
        """Returns the screw axes of the joints at home, seen from the chassis
        frame {b} (6xn, one column per joint). Together with get_M_list and
        get_G_list, it is the input of the dynamics functions of
        modern_robotics."""
        Slist = []
        T_list, _ = self.get_T_0i_list()
        for i, segment in enumerate(self.list_segments):
            Ad_T = mr.Adjoint(self.T_b0 @ T_list[i])
            Slist.append(Ad_T @ segment.get_screw_array())
        return np.array(Slist).T

    def get_gravity_torques(self, payload_G=None):
        """Calculates the torques that hold the arm still in its current
        position. The chassis is assumed to be horizontal.

        parameters:
            payload_G: spatial inertia of the load in the end-effector frame
                {e}, 6x6. None: no load
        returns:
            one value per joint, in N m (N if prismatic)
        """
        G_list = self.get_G_list(payload_G=payload_G)
        M_list = self.get_M_list()
        S_list = self.get_S_list()
        thetalist = self.get_thetalist()
        return mr.GravityForces(thetalist, GRAVITY, M_list, G_list, S_list)

    def get_inverse_dynamics(self,
                             thetalist,
                             theta_dots,
                             theta_ddots,
                             payload_G=None,
                             chassis_acceleration=None):
        """Calculates the torques the motors need for a given motion. It uses
        the angles it receives, not the current ones of the segments. The
        chassis is assumed to be horizontal and not turning.

        parameters:
            thetalist: joint angles, n values in rad (m if prismatic)
            theta_dots: joint velocities, n values
            theta_ddots: joint accelerations, n values
            payload_G: spatial inertia of the load in the end-effector frame
                {e}, 6x6. None: no load
            chassis_acceleration: linear acceleration of the chassis seen
                from {b}, 3 values in m/s^2. None: not accelerating. The arm
                feels it as a gravity that points the opposite way
        returns:
            one value per joint, in N m (N if prismatic)
        """
        gravity = GRAVITY
        if chassis_acceleration is not None:
            gravity = GRAVITY - chassis_acceleration
        torques = mr.InverseDynamics(thetalist,
                                     theta_dots,
                                     theta_ddots,
                                     gravity,
                                     np.zeros(6),
                                     self.get_M_list(),
                                     self.get_G_list(payload_G=payload_G),
                                     self.get_S_list())
        return torques

    def get_max_torques(self):
        """
        Returns the maximum torques the motors can apply.
        One value per joint, in N m (N if prismatic)
        """
        max_torques = [segment.max_torque for segment in self.list_segments]
        return np.array(max_torques)

    def get_theta_dot_limits(self):
        """Returns the minimum and maximum speed allowed for each joint, so
        that it slows down as it gets close to its limits"""
        thetalist = self.get_thetalist()
        max_theta_dots = [(segment.max_theta - theta) / BRAKING_TIME
                          for segment, theta in zip(self.list_segments,
                                                    thetalist)]
        min_theta_dots = [(segment.min_theta - theta) / BRAKING_TIME
                          for segment, theta in zip(self.list_segments,
                                                    thetalist)]
        return min_theta_dots, max_theta_dots

    def get_forward_dynamics(self,
                             thetalist,
                             theta_dots,
                             tau,
                             payload_G=None):
        """Calculates the joint accelerations for a given motion under
        applied torques.
        It uses the angles and velocities it receives, not the current
        ones of the segments.
        The chassis is assumed to be horizontal and not accelerating.

        parameters:
            thetalist: joint angles, n values in rad (m if prismatic)
            theta_dots: joint velocities, n values
            tau: applied torques, n values
            payload_G: spatial inertia of the load in the end-effector frame
                {e}, 6x6. None: no load
        returns:
            joint accelerations, n values
        """
        theta_ddots = mr.ForwardDynamics(thetalist,
                                         theta_dots,
                                         tau,
                                         GRAVITY,
                                         np.zeros(6),
                                         self.get_M_list(),
                                         self.get_G_list(payload_G=payload_G),
                                         self.get_S_list())
        return theta_ddots
