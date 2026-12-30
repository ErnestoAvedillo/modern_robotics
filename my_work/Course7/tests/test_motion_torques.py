"""Tests for the motion data of the arm along the whole trajectory: speeds,
accelerations and motor torques. The simulation runs only once."""
import json
from pathlib import Path

import numpy as np
import pytest

from bot import GripperState
from build_bot import build_bot
from constants import DELTA_TIME
from motion import Motion

CODE = Path(__file__).resolve().parent.parent / "code"


@pytest.fixture(scope="module")
def result():
    """(motion, configs, torques) after running the simulation"""
    config = json.loads((CODE / "youBot.json").read_text())
    motion = Motion(build_bot(config, CODE), config)
    _, configs, _, _ = motion.run()
    return motion, np.array(configs), motion.get_torques(configs)


def test_one_row_per_step(result):
    motion, configs, torques = result
    steps = len(configs) - 1            # configs also has the initial state
    assert motion.theta_dots.shape == (steps, 5)
    assert motion.theta_ddots.shape == (steps, 5)
    assert torques.shape == (steps, 5)


def test_speeds_are_the_change_of_the_angles(result):
    motion, configs, _ = result
    np.testing.assert_allclose(motion.theta_dots,
                               np.diff(configs[:, 3:8], axis=0) / DELTA_TIME,
                               atol=1e-8)


def test_the_robot_starts_from_rest(result):
    """Adding up the accelerations from zero gives back the speeds"""
    motion, _, _ = result
    speeds = np.cumsum(motion.theta_ddots, axis=0) * DELTA_TIME
    np.testing.assert_allclose(speeds, motion.theta_dots, atol=1e-8)


def test_torques_of_every_step(result):
    """Angles at the start of the step, the acceleration of the chassis, and
    the cube only if the trajectory asks for a closed gripper in that same
    step"""
    motion, configs, torques = result
    accelerations = motion.get_chassis_accelerations(configs)
    for k, torque in enumerate(torques):
        closed = motion.trajectory[k][1] == GripperState.CLOSED
        expected = motion.bot.arm.get_inverse_dynamics(
            configs[k, 3:8], motion.theta_dots[k], motion.theta_ddots[k],
            motion.bot.payload_G if closed else None, accelerations[k])
        np.testing.assert_allclose(torque, expected, atol=1e-9,
                                   err_msg=f"step {k}")


def test_torques_do_not_depend_on_the_final_state(result):
    """The gripper and the angles come from configs, not from the robot"""
    motion, configs, torques = result
    before = motion.bot.gripper
    motion.bot.gripper = GripperState.CLOSED
    try:
        np.testing.assert_array_equal(motion.get_torques(configs), torques)
    finally:
        motion.bot.gripper = before


def test_chassis_does_not_jerk_when_a_joint_reaches_its_limit(result):
    """Without gradual braking the peak was 10.7 m/s^2"""
    _, configs, _ = result
    accelerations = np.diff(np.array(configs)[:, 1:3], n=2, axis=0)
    accelerations = np.linalg.norm(accelerations, axis=1) / DELTA_TIME**2
    assert accelerations.max() < 1.5


def test_chassis_accelerations_have_one_row_per_step(result):
    motion, configs, _ = result
    accelerations = motion.get_chassis_accelerations(configs)
    assert accelerations.shape == (len(configs) - 1, 3)


def test_chassis_accelerations_add_up_to_the_speed(result):
    """The robot starts from rest: turned back to the world frame, the
    accelerations up to step k give the speed of step k"""
    motion, configs, _ = result
    accelerations = motion.get_chassis_accelerations(configs)
    phi = configs[:-1, 0]
    x, y = accelerations[:, 0], accelerations[:, 1]
    world = np.column_stack((np.cos(phi) * x - np.sin(phi) * y,
                             np.sin(phi) * x + np.cos(phi) * y))
    np.testing.assert_allclose(np.cumsum(world, axis=0) * DELTA_TIME,
                               np.diff(configs[:, 1:3], axis=0) / DELTA_TIME,
                               atol=1e-8)


def test_chassis_accelerations_are_seen_from_the_chassis(result):
    """A robot that looks towards +y and accelerates towards +y accelerates
    forwards"""
    motion, _, _ = result
    configs = np.zeros((6, 13))
    configs[:, 0] = np.pi / 2
    # Speed 1, 2, 3... times DELTA_TIME: constant acceleration of 1 m/s^2
    configs[:, 2] = np.cumsum(np.arange(6)) * DELTA_TIME**2
    np.testing.assert_allclose(motion.get_chassis_accelerations(configs),
                               np.tile([1, 0, 0], (5, 1)), atol=1e-9)


def test_wheel_torques_give_the_power_that_moves_the_robot(result):
    """The power of the wheel motors is the power the chassis receives"""
    motion, configs, _ = result
    wheel_torques = motion.get_wheel_torques(configs)
    assert wheel_torques.shape == (len(configs) - 1, 4)
    q = configs[:, [1, 2, 0, 3, 4, 5, 6, 7]]
    q_dots = np.diff(q, axis=0) / DELTA_TIME
    q_ddots = np.diff(q_dots, axis=0,
                      prepend=np.zeros((1, 8))) / DELTA_TIME
    wheel_speeds = np.diff(configs[:, 8:12], axis=0) / DELTA_TIME
    for k in range(0, len(q_dots), 50):
        closed = configs[k + 1, -1] == 1
        forces = motion.bot.get_inverse_dynamics(
            q[k], q_dots[k], q_ddots[k],
            motion.bot.payload_G if closed else None)
        # The chassis moves along an arc in each step: small difference
        assert wheel_torques[k] @ wheel_speeds[k] == pytest.approx(
            forces[:3] @ q_dots[k, :3], abs=5e-3)


def test_wheel_torques_are_small_and_peak_when_the_robot_sets_off(result):
    motion, configs, _ = result
    wheel_torques = np.abs(motion.get_wheel_torques(configs))
    np.testing.assert_allclose(wheel_torques.max(axis=0),
                               [0.249, 0.318, 0.264, 0.303], atol=2e-3)
    assert set(wheel_torques.argmax(axis=0)) == {141}
