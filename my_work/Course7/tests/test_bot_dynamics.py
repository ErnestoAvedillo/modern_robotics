"""Tests for the dynamics of the whole robot: the chassis is described with
three extra joints (x, y and turn) in front of those of the arm."""
import json
from pathlib import Path

import modern_robotics as mr
import numpy as np
import pytest

from build_bot import build_bot
from constants import GRAVITY

CODE = Path(__file__).resolve().parent.parent / "code"
BENT = np.radians([170, 110, -120, 150, 167.5])


@pytest.fixture(scope="module")
def bot():
    config = json.loads((CODE / "youBot.json").read_text())
    return build_bot(config, CODE)


def dynamics(bot, pose, ddq, payload_G=None):
    """Forces (x, y, turn) and arm torques, starting from rest"""
    return mr.InverseDynamics(np.append(pose, BENT), np.zeros(8),
                              np.array(ddq, dtype=float), GRAVITY,
                              np.zeros(6), bot.get_M_list(),
                              bot.get_G_list(payload_G), bot.get_S_list())


def total_mass(bot):
    return (bot.platform.G[3, 3]
            + sum(segment.mass for segment in bot.arm.list_segments))


def test_sizes_of_the_lists(bot):
    assert np.shape(bot.get_S_list()) == (6, 8)
    assert np.shape(bot.get_M_list()) == (9, 4, 4)
    assert np.shape(bot.get_G_list()) == (8, 6, 6)


@pytest.mark.parametrize("joint", [0, 1, 2])
def test_chassis_joints_move_the_robot_as_expected(bot, joint):
    """Only that joint, at 0.3: the end effector moves like the chassis"""
    q = np.zeros(8)
    q[joint] = 0.3
    M = np.eye(4)
    for T in bot.get_M_list():
        M = M @ T
    c, s = np.cos(q[2]), np.sin(q[2])
    T_sb = np.array([[c, -s, 0, q[0]], [s, c, 0, q[1]],
                     [0, 0, 1, 0], [0, 0, 0, 1]])
    np.testing.assert_allclose(mr.FKinSpace(M, bot.get_S_list(), q),
                               T_sb @ M, atol=1e-12)


def test_still_robot_needs_no_force_and_the_usual_arm_torques(bot):
    forces = dynamics(bot, [0.4, -0.2, 0.7], np.zeros(8))
    np.testing.assert_allclose(forces[:3], 0, atol=1e-9)
    np.testing.assert_allclose(
        forces[3:], bot.arm.get_inverse_dynamics(BENT, np.zeros(5),
                                                 np.zeros(5)), atol=1e-9)


@pytest.mark.parametrize("axis", [0, 1])
def test_force_is_the_total_mass_times_the_acceleration(bot, axis):
    ddq = np.zeros(8)
    ddq[axis] = 0.5
    forces = dynamics(bot, [0, 0, 0], ddq)
    assert forces[axis] == pytest.approx(0.5 * total_mass(bot))
    assert forces[1 - axis] == pytest.approx(0, abs=1e-9)


def test_cube_adds_its_mass(bot):
    ddq = np.zeros(8)
    ddq[0] = 1
    extra = (dynamics(bot, [0, 0, 0], ddq, bot.payload_G)
             - dynamics(bot, [0, 0, 0], ddq))
    assert extra[0] == pytest.approx(0.125)


def test_lists_of_the_arm_are_not_modified(bot):
    before = np.array(bot.arm.get_S_list()), np.array(bot.arm.get_M_list())
    bot.get_S_list(), bot.get_M_list(), bot.get_G_list()
    np.testing.assert_array_equal(bot.arm.get_S_list(), before[0])
    np.testing.assert_array_equal(bot.arm.get_M_list(), before[1])


def test_inverse_dynamics_uses_the_lists_of_the_whole_robot(bot):
    q = np.append([0.4, -0.2, 0.7], BENT)
    q_dots = np.array([0.3, -0.1, 0.2, 0.1, -0.4, 0.5, 0.3, 0])
    q_ddots = np.array([0.5, 0.2, -0.3, 0.2, 1, -2, 1, 0])
    for payload_G in (None, bot.payload_G):
        expected = mr.InverseDynamics(q, q_dots, q_ddots, GRAVITY,
                                      np.zeros(6), bot.get_M_list(),
                                      bot.get_G_list(payload_G),
                                      bot.get_S_list())
        forces = bot.get_inverse_dynamics(q, q_dots, q_ddots, payload_G)
        np.testing.assert_allclose(forces, expected, atol=1e-9)


def test_arm_torques_agree_with_those_of_an_accelerating_chassis(bot):
    """Two ways of calculating the same: the chassis as part of the robot, or
    the arm alone with an apparent gravity"""
    phi = 0.7
    world = np.array([0.8, 0.3, 0])
    c, s = np.cos(phi), np.sin(phi)
    seen_from_b = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ world
    theta_dots = np.array([0.1, -0.4, 0.5, 0.3, 0])
    theta_ddots = np.array([0.2, 1, -2, 1, 0])
    forces = bot.get_inverse_dynamics(np.append([0, 0, phi], BENT),
                                      np.append([0.2, 0.1, 0], theta_dots),
                                      np.append(world, theta_ddots))
    torques = bot.arm.get_inverse_dynamics(BENT, theta_dots, theta_ddots,
                                           chassis_acceleration=seen_from_b)
    np.testing.assert_allclose(forces[3:], torques, atol=1e-9)
