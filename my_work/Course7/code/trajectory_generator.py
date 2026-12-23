"""
Trajectory generator module for the Course6 robotic bot.
"""
from pydantic import BaseModel, ConfigDict
from segment import Vector, Rotation
from bot import GripperState
import modern_robotics as mr
from constants import DELTA_TIME
import numpy as np


class Pose(BaseModel):
    position: Vector
    orientation: Rotation

    def get_T(self):
        """Returns the homogeneous transformation matrix for the pose."""
        return mr.RpToTrans(self.orientation.as_matrix(),
                            self.position.as_vector())


class PickAndPlace(BaseModel):
    """
    Generates the sequence of moves for a pick and place operation.
    """
    cube_initial: Pose
    cube_final: Pose
    T_ce_grasp: Pose
    T_ce_stand_off: Pose
    approach_duration: float = 5
    transfer_duration: float = 8
    vertical_duration: float = 1.5
    gripper_duration: float = 0.63

    def create_moves(self):
        """Creates the sequence of moves for the trajectory."""
        moves = []
        T_sc_cube_initial = self.cube_initial.get_T()
        T_sc_cube_final = self.cube_final.get_T()
        T_ce_stand_off_cube_relat = self.T_ce_stand_off.get_T()
        T_ce_grasp_cube_relative = self.T_ce_grasp.get_T()
        moves.append(Move(target=T_sc_cube_initial @ T_ce_stand_off_cube_relat,
                          duration=self.approach_duration,
                          gripper=GripperState.OPEN))
        moves.append(Move(target=T_sc_cube_initial @ T_ce_grasp_cube_relative,
                          duration=self.vertical_duration,
                          gripper=GripperState.OPEN))
        moves.append(Move(target=T_sc_cube_initial @ T_ce_grasp_cube_relative,
                          duration=self.gripper_duration,
                          gripper=GripperState.CLOSED))
        moves.append(Move(target=T_sc_cube_initial @ T_ce_stand_off_cube_relat,
                          duration=self.vertical_duration,
                          gripper=GripperState.CLOSED))
        moves.append(Move(target=T_sc_cube_final @ T_ce_stand_off_cube_relat,
                          duration=self.transfer_duration,
                          gripper=GripperState.CLOSED))
        moves.append(Move(target=T_sc_cube_final @ T_ce_grasp_cube_relative,
                          duration=self.vertical_duration,
                          gripper=GripperState.CLOSED))
        moves.append(Move(target=T_sc_cube_final @ T_ce_grasp_cube_relative,
                          duration=self.gripper_duration,
                          gripper=GripperState.OPEN))
        moves.append(Move(target=T_sc_cube_final @ T_ce_stand_off_cube_relat,
                          duration=self.vertical_duration,
                          gripper=GripperState.OPEN))
        return moves


class Move(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    target: np.ndarray
    duration: float
    gripper: GripperState

    def generate_trajectory(self, origin: np.ndarray):
        """Generates the Cartesian trajectory for the move."""
        num_steps = int(round(self.duration / DELTA_TIME)) + 1
        if num_steps <= 1:
            raise ValueError("Duration is too short to generate a trajectory.")
        trajectory = mr.CartesianTrajectory(origin,
                                            self.target,
                                            self.duration,
                                            num_steps,
                                            5)
        trajectory_poses = []
        for step in trajectory:
            trajectory_poses.append((step, self.gripper))
        return trajectory_poses


class TrajectoryGenerator(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    moves: list[Move]
    origin: np.ndarray

    def generate_trajectory(self):
        """Generates the full trajectory for all moves."""
        if not self.moves:
            raise ValueError("No moves to generate trajectory from.")
        trajectory = self.moves[0].generate_trajectory(self.origin)
        for move in self.moves[1:]:
            next_traj = move.generate_trajectory(trajectory[-1][0])
            trajectory.extend(next_traj[1:])
        return trajectory
