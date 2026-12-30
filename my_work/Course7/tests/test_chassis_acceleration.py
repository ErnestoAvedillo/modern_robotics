"""Tests for the effect of the chassis acceleration on the arm torques."""
import json
from pathlib import Path

import modern_robotics as mr
import numpy as np
import pytest

from build_bot import build_bot
from constants import GRAVITY

CODE = Path(__file__).resolve().parent.parent / "code"
BENT = np.radians([170, 110, -120, 150, 167.5])
STILL = np.zeros(5)


@pytest.fixture(scope="module")
def arm():
    config = json.loads((CODE / "youBot.json").read_text())
    return build_bot(config, CODE).arm


def test_chassis_without_acceleration_changes_nothing(arm):
    speeds = np.array([0.1, -0.2, 0.3, 0.1, 0])
    expected = arm.get_inverse_dynamics(BENT, speeds, speeds)
    torques = arm.get_inverse_dynamics(BENT, speeds, speeds,
                                       chassis_acceleration=np.zeros(3))
    np.testing.assert_allclose(torques, expected, atol=1e-12)


def test_no_torque_is_needed_in_free_fall(arm):
    """If the chassis falls with the acceleration of gravity, the arm
    floats"""
    torques = arm.get_inverse_dynamics(BENT, STILL, STILL,
                                       chassis_acceleration=GRAVITY)
    np.testing.assert_allclose(torques, 0, atol=1e-9)


def test_forward_acceleration_pushes_the_arm_backwards(arm):
    """Power balance with the arm still: each motor adds the torque that
    accelerates the mass it moves, m a (dx/dtheta)"""
    acceleration = np.array([0.82, 0, 0])
    extra = (arm.get_inverse_dynamics(BENT, STILL, STILL,
                                      chassis_acceleration=acceleration)
             - arm.get_inverse_dynamics(BENT, STILL, STILL))

    def mass_times_x(thetalist):
        """Sum of m x of all the segments, seen from {b}"""
        total = 0
        T = arm.get_T_b0()
        T_list, _ = arm.get_T_0i_list()
        S = arm.get_S_list()
        T_bi = np.eye(4)
        for i, segment in enumerate(arm.list_segments):
            T_bi = T_bi @ mr.MatrixExp6(mr.VecTose3(S[:, i] * thetalist[i]))
            position = T_bi @ T @ T_list[i] @ np.append(segment.com, 1)
            total += segment.mass * position[0]
        return total

    step = 1e-6
    for i in range(5):
        change = np.zeros(5)
        change[i] = step
        slope = (mass_times_x(BENT + change)
                 - mass_times_x(BENT - change)) / (2 * step)
        assert extra[i] == pytest.approx(0.82 * slope, abs=1e-6)
    assert np.abs(extra).max() > 0.1


def test_gravity_constant_is_not_modified(arm):
    arm.get_inverse_dynamics(BENT, STILL, STILL,
                             chassis_acceleration=np.array([1.0, 2.0, 0]))
    np.testing.assert_array_equal(GRAVITY, [0, 0, -9.81])
