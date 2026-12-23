"""
Module for defining and working with robotic bots composed of a platform and
arm.
"""
from pydantic import BaseModel
from base_platform import NUM_WHEELS, BasePlatform, Position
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
    platform: BasePlatform
    arm: Arm
    gripper: GripperState = GripperState.OPEN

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
        return self.arm.check_theta_limits(speeds[NUM_WHEELS:])
