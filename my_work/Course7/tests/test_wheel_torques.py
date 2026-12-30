"""Tests for the torques the wheels need to push the chassis."""
import json
from pathlib import Path

import numpy as np
import pytest

from build_bot import build_bot

CODE = Path(__file__).resolve().parent.parent / "code"


@pytest.fixture(scope="module")
def platform():
    config = json.loads((CODE / "youBot.json").read_text())
    return build_bot(config, CODE).platform


def test_pushing_forwards_is_shared_equally(platform):
    """20 N with wheels of 5 cm: 5 N x 0.05 m each"""
    np.testing.assert_allclose(platform.get_wheel_torques([0, 20, 0]),
                               [0.25] * 4, atol=1e-9)


def test_pushing_sideways_uses_the_wheels_in_diagonal_pairs(platform):
    torques = platform.get_wheel_torques([0, 0, 20])
    np.testing.assert_allclose(np.abs(torques), 0.25, atol=1e-9)
    assert torques[0] == pytest.approx(torques[2])
    assert torques[1] == pytest.approx(torques[3])
    assert torques[0] == pytest.approx(-torques[1])


def test_turning_uses_left_and_right_wheels_in_opposite_directions(platform):
    """Turning left: the wheels on the right push forwards"""
    front_left, front_right, rear_right, rear_left = (
        platform.get_wheel_torques([1, 0, 0]))
    assert front_right == pytest.approx(rear_right)
    assert front_left == pytest.approx(rear_left)
    assert front_right > 0 > front_left


def test_motors_give_the_power_that_the_chassis_receives(platform):
    force = np.array([0.3, 15, -4])
    wheel_speeds = np.array([3.0, -1.0, 2.0, 5.0])
    motors = platform.get_wheel_torques(force) @ wheel_speeds
    chassis = force @ (platform.get_F() @ wheel_speeds)
    assert motors == pytest.approx(chassis)
