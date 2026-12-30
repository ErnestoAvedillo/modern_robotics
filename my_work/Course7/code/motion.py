from trajectory_generator import (PickAndPlace,
                                  Pose,
                                  TrajectoryGenerator as TG)
import numpy as np
from constants import DELTA_TIME
import modern_robotics as mr


class Motion:
    def __init__(self, bot, config_data):
        self.bot = bot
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

    def get_torques(self, configs):
        """Calculates the torques of the arm motors along the trajectory. Call
        it after run. They include the linear acceleration of the chassis, but
        not its rotation.

        parameters:
            configs: configurations returned by run, one row per instant
        returns:
            torques in N m, one row per step and one column per joint
        """
        configs = np.array(configs)
        n = self.theta_dots.shape[1]
        torques = []
        arm = self.bot.arm
        accelerations = self.get_chassis_accelerations(configs)
        for k in range(len(self.theta_dots)):
            thetalist = configs[k, 3:3 + n]
            closed = configs[k + 1, -1] == 1
            payload_G = self.bot.payload_G if closed else None
            torques.append(arm.get_inverse_dynamics(thetalist,
                                                    self.theta_dots[k],
                                                    self.theta_ddots[k],
                                                    payload_G,
                                                    accelerations[k]))
        return np.array(torques)

    def get_chassis_accelerations(self, configs):
        """Calculates the linear acceleration of the chassis at every step,
        seen from the chassis frame {b}

        parameters:
            configs: configurations returned by run, one row per instant
        returns:
            accelerations in m/s^2, one row (x, y, z) per step
        """
        configs = np.array(configs)
        # diferencia de las columnas x, y / tiempo
        velocities = (configs[1:, 1:3] - configs[:-1, 1:3]) / self.delta_time
        # diferencia de velocities / tiempo
        accelerations = np.diff(velocities, axis=0,
                                prepend=np.zeros((1, 2))) / self.delta_time
        result = []
        for k in range(len(accelerations)):
            phi = configs[k, 0]
            # (ax, ay, 0), visto desde el mundo
            a = np.array([accelerations[k, 0], accelerations[k, 1], 0])
            # giro del chasis, 3x3
            R_sb = np.array([[np.cos(phi), -np.sin(phi), 0],
                             [np.sin(phi),  np.cos(phi), 0],
                             [0,            0,           1]])
            # a, visto desde el chasis
            result.append(R_sb.T @ a)
        return np.array(result)

    def get_wheel_torques(self, configs):
        """Calculates the torques of the wheel motors along the trajectory.
        Call it after run. Friction is not included.

        parameters:
            configs: configurations returned by run, one row per instant
        returns:
            torques in N m, one row per step and one column per wheel
        """
        configs = np.array(configs)
        n = self.theta_dots.shape[1]
        columns = [1, 2, 0] + list(range(3, 3 + n))     # x, y, phi, brazo
        q = configs[:, columns]
        q_dots = np.diff(q, axis=0) / self.delta_time
        q_ddots = np.diff(q_dots, axis=0,
                          prepend=np.zeros((1, 3 + n))) / self.delta_time
        torques = []
        for k in range(len(q_dots)):
            closed = configs[k + 1, -1] == 1
            payload_G = self.bot.payload_G if closed else None
            forces = self.bot.get_inverse_dynamics(q[k],
                                                   q_dots[k],
                                                   q_ddots[k],
                                                   payload_G=payload_G)
            force_x, force_y, torque_z = forces[:3]
            phi = q[k, 2]
            R_sb = np.array([[np.cos(phi), -np.sin(phi)],
                             [np.sin(phi),  np.cos(phi)]])
            force_b = R_sb.T @ np.array([force_x, force_y])
            wheel_force = [torque_z, force_b[0], force_b[1]]
            torques.append(self.bot.platform.get_wheel_torques(wheel_force))
        return np.array(torques)

    def run(self):
        """Runs the motion control for the entire trajectory."""
        errors = []
        theta_dots = []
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
            num_wheels = len(self.bot.platform.wheels)
            min_dots, max_dots = self.bot.arm.get_theta_dot_limits()
            # columnas que aún se pueden usar
            J_free = J.copy()
            # velocidades ya decididas
            fixed = np.zeros_like(speeds)
            while True:
                allowed = speeds.copy()
                # speeds del brazo, recortadas a sus límites
                allowed[num_wheels:] = np.clip(speeds[num_wheels:], min_dots,
                                               max_dots)
                exceeded = ~np.isclose(speeds, allowed)
                if not exceeded.any():
                    break
                # ¿a qué velocidad se quedan?
                fixed[exceeded] = allowed[exceeded]
                # ya no están disponibles
                J_free[:, exceeded] = 0
                speeds = np.linalg.pinv(J_free, 1e-3) @ (V - J @ fixed) + fixed
            self.bot.gripper = self.trajectory[current][1]
            self.bot.step(speeds)
            theta_dots.append(self.bot.arm.get_theta_dots())
            configs.append(self.bot.get_config_bot())
            errors.append(error)
            real_poses.append(current_pose[:3, 3])
            desired_poses.append(desired_pose[:3, 3])
        self.theta_dots = np.array(theta_dots)
        shape_theta_dots = self.theta_dots.shape[1]
        self.theta_ddots = (np.diff(self.theta_dots,
                                    axis=0,
                                    prepend=np.zeros((1, shape_theta_dots))) /
                            self.delta_time)
        return errors, configs, real_poses, desired_poses
