"""
Module for defining and working with robotic bots composed of a platform and
arm.
"""
from pydantic import BaseModel, ConfigDict
from base_platform import BasePlatform, Position
from arm import Arm
import numpy as np
import modern_robotics as mr
from enum import Enum


class GripperState(Enum):
    """Represents the state of a gripper"""
    OPEN = 0
    CLOSED = 1

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, str) and value.upper() in cls.__members__:
            return cls.__members__.get(value.upper())
        raise ValueError(f"{value} is not a valid {cls.__name__}")


class Bot(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    platform: BasePlatform
    arm: Arm
    gripper: GripperState = GripperState.OPEN
    payload_G: np.ndarray | None = None

    def get_T_se(self, position: Position):
        """Calculates the transformation matrix from the spatial frame {s}
        to the end-effector frame {e}"""
        T_sb = self.platform.get_Tsb(position)
        T_b0 = self.arm.get_T_b0()
        T_0e = self.arm.get_T_0e()
        return T_sb @ T_b0 @ T_0e

    def get_Jacobian(self):
        """Calculates the Jacobian for the bot"""
        J_arm = self.arm.get_Jacobian()
        J_platform = self.platform.get_F6()
        T_b0 = self.arm.get_T_b0()
        T_0e = self.arm.get_T_0e()
        T_be_inv = mr.TransInv(T_b0 @ T_0e)
        J_platform = mr.Adjoint(T_be_inv) @ J_platform
        return np.hstack((J_platform, J_arm))

    def step(self, speeds):
        """Updates the bot's state based on the speeds vector
        4 values for the wheel platform and 5 for the arm segment speeds
        """
        num_wheels = len(self.platform.wheel_velocity)
        num_joints = len(self.arm.list_segments)
        if len(speeds) != num_wheels + num_joints:
            raise ValueError("Speeds vector has incorrect length")
        self.platform.step(speeds[:num_wheels])
        self.arm.step(speeds[num_wheels:])

    def get_config_bot(self):
        """Returns the current configuration of the bot"""
        platform_position = self.platform.position.as_vector()
        platform_wheels_angle = self.platform.wheel_angle
        arm_config = self.arm.get_thetalist()
        gripper_config = self.gripper.value
        return np.hstack((platform_position,
                          arm_config,
                          platform_wheels_angle,
                          [gripper_config]))

    def check_theta_limits(self, speeds):
        """Checks if any arm joint angles are outside their specified limits"""
        num_wheels = len(self.platform.wheels)
        return self.arm.check_theta_limits(speeds[num_wheels:])

    def get_gravity_torques(self):
        """Calculates the gravity torques for the arm, optionally including
        a payload"""
        closed = self.gripper == GripperState.CLOSED
        payload_G = self.payload_G if closed else None
        return self.arm.get_gravity_torques(payload_G=payload_G)

    def get_S_list(self):
        """Joint axes of the whole robot at home, 6x(3+n). The chassis is
        described with three extra joints in front of those of the arm: it
        slides along x, slides along y and turns about z"""
        S_chassis = np.zeros((6, 3))
        S_chassis[3, 0] = 1     # slide along x
        S_chassis[4, 1] = 1     # slide along y
        S_chassis[2, 2] = 1     # turn about z
        return np.hstack((S_chassis, self.arm.get_S_list()))

    def get_M_list(self):
        """Pose of each frame seen from the previous one at home, 3+n+1
        matrices. The frames of the three joints of the chassis are all at
        its origin {b}, so there is no distance between them"""
        M_list = [np.eye(4), np.eye(4), np.eye(4)]
        M_list.extend(self.arm.get_M_list())
        return M_list

    def get_G_list(self, payload_G=None):
        """Spatial inertia moved by each joint, 3+n matrices. The first two
        joints of the chassis are imaginary and have no mass: all the
        platform goes in the third one.

        parameters:
            payload_G: spatial inertia of the load in {e}, 6x6. None: no load
        """
        G_list = [np.zeros((6, 6)), np.zeros((6, 6)), self.platform.G]
        G_list.extend(self.arm.get_G_list(payload_G=payload_G))
        return G_list

    def get_inverse_dynamics(self, q, q_dots, q_ddots, payload_G=None):
        """Calculates the forces needed for a motion of the whole robot.

        parameters:
            q: x, y and angle of the chassis, then the joint angles, 3+n values
            q_dots: their speeds
            q_ddots: their accelerations
            payload_G: spatial inertia of the load in {e}, 6x6. None: no load
        returns:
            force in x and y (N) and torque about z (N m) on the chassis, in
            the world frame, then the torques of the arm (N m)
        """
        S_list = self.get_S_list()
        M_list = self.get_M_list()
        G_list = self.get_G_list(payload_G=payload_G)
        return mr.InverseDynamics(q, q_dots,
                                  q_ddots,
                                  g=np.array([0, 0, -9.81]),
                                  Ftip=np.zeros(6),
                                  Mlist=M_list,
                                  Glist=G_list,
                                  Slist=S_list)
