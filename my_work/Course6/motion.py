from bot import Bot
from trajectory_generator import (PickAndPlace,
                                  Pose,
                                  TrajectoryGenerator as TG)
import numpy as np
from constants import DELTA_TIME
import modern_robotics as mr
from base_platform import NUM_WHEELS


class Motion:
    def __init__(self, config_data):
        self.bot = Bot(**config_data.get("bot", {}))
        trajectory = config_data.get("trajectory", None)
        if trajectory is None:
            raise ValueError("Trajectory configuration is missing.")
        initial_reference = trajectory.get("initial_reference", None)
        moves = PickAndPlace(**trajectory["pick_and_place"]).create_moves()
        if initial_reference is None:
            self.origin = self.bot.get_T_se(self.bot.platform.position)
        else:
            self.origin = Pose(**initial_reference).get_T()
        self.trajectory_generator = TG(origin=self.origin,
                                       moves=moves)
        self.Kp = config_data.get("Kp", 1.)
        self.Ki = config_data.get("Ki", 0.1)
        self.error_integral = np.zeros(6)
        self.delta_time = DELTA_TIME

    def generate_trajectory(self):
        """Generates the trajectory using the trajectory generator."""
        self.trajectory = self.trajectory_generator.generate_trajectory()
        return self.trajectory

    def feedback_control(self,
                         current_pose: np.ndarray,
                         desired_pose: np.ndarray,
                         next_desired_pose: np.ndarray):
        """Calculates the current state of the bot based on the given poses."""
        X_diff = mr.TransInv(current_pose) @ desired_pose
        error = mr.se3ToVec(mr.MatrixLog6(X_diff))
        delta_next = (mr.TransInv(desired_pose) @ next_desired_pose)
        V_d = mr.se3ToVec(mr.MatrixLog6(delta_next)) / self.delta_time
        self.error_integral += error * self.delta_time
        V = (mr.Adjoint(X_diff) @ V_d +
             self.Kp * error + self.Ki * self.error_integral)
        return V, error

    def run(self):
        """Runs the motion control for the entire trajectory."""
        errors = []
        configs = [self.bot.get_config_bot()]
        real_poses = []
        desired_poses = []
        self.generate_trajectory()
        for current in range(len(self.trajectory) - 1):
            desired_pose = self.trajectory[current][0]
            next_desired_pose = self.trajectory[current + 1][0]
            current_pose = self.bot.get_T_se(self.bot.platform.position)
            V, error = self.feedback_control(current_pose,
                                             desired_pose,
                                             next_desired_pose)
            J = self.bot.get_Jacobian()
            speeds = np.linalg.pinv(J) @ V
            joints_exceeded = self.bot.check_theta_limits(speeds)
            while joints_exceeded:
                for i in joints_exceeded:
                    J[:, NUM_WHEELS + i] = 0
                speeds = np.linalg.pinv(J, 1e-3) @ V
                joints_exceeded = self.bot.check_theta_limits(speeds)
            self.bot.gripper = self.trajectory[current][1]
            self.bot.step(speeds)
            configs.append(self.bot.get_config_bot())
            errors.append(error)
            real_poses.append(current_pose[:3, 3])
            desired_poses.append(desired_pose[:3, 3])
        return errors, configs, real_poses, desired_poses
