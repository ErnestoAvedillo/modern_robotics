"""Tests for Bot.step and Bot.get_config_bot (NextState, capstone milestone 1).

step(speeds): speeds = (u_1..u_4 wheel speeds, thetadot_1..thetadot_5)
get_config_bot(): 13-value CSV row
    [phi, x, y, J1..J5, W1..W4, gripper]
"""
import numpy as np
import pytest

from bot import Bot, GripperState
from constants import DELTA_TIME
from test_bot import make_bot

N_STEPS = 100            # 1 second
N_WHEELS = 4
N_JOINTS = 5

# slices of the CSV row
CHASSIS = slice(0, 3)
ARM = slice(3, 8)
WHEELS = slice(8, 12)
GRIPPER = 12

ARM_STILL = (0, 0, 0, 0, 0)
WHEELS_STILL = (0, 0, 0, 0)


def run(bot: Bot, u, thetadot, steps=N_STEPS) -> np.ndarray:
    for _ in range(steps):
        bot.step(np.concatenate([u, thetadot]))
    return bot.get_config_bot()


# ----------------------------------------------------------- get_config_bot

def test_config_row_has_13_values():
    assert make_bot().get_config_bot().shape == (13,)


def test_config_row_at_home_is_all_zeros():
    assert np.allclose(make_bot().get_config_bot(), np.zeros(13))


def test_config_row_order_chassis_arm_wheels_gripper():
    thetas = (0.1, 0.2, 0.3, 0.4, 0.5)
    bot = make_bot(thetas=thetas)
    bot.platform.position.theta = 1.0
    bot.platform.position.x = 2.0
    bot.platform.position.y = 3.0
    for wheel, angle in zip(bot.platform.wheels, [6.0, 7.0, 8.0, 9.0]):
        wheel.angle = angle
    bot.gripper = GripperState.CLOSED

    row = bot.get_config_bot()
    assert np.allclose(row[CHASSIS], [1.0, 2.0, 3.0])
    assert np.allclose(row[ARM], thetas)
    assert np.allclose(row[WHEELS], [6.0, 7.0, 8.0, 9.0])
    assert row[GRIPPER] == 1


@pytest.mark.parametrize("state, value",
                         [(GripperState.OPEN, 0), (GripperState.CLOSED, 1)])
def test_config_row_gripper(state, value):
    bot = make_bot()
    bot.gripper = state
    assert bot.get_config_bot()[GRIPPER] == value


def test_gripper_is_open_by_default():
    assert make_bot().gripper == GripperState.OPEN


# --------------------------------------------------------------------- step

@pytest.mark.parametrize(
    "u, expected_chassis",
    [
        ((10, 10, 10, 10), (0.0, 0.475, 0.0)),      # forward along x
        ((-10, 10, -10, 10), (0.0, 0.0, 0.475)),    # sideways along y
        ((-10, 10, 10, -10), (1.234, 0.0, 0.0)),    # spin counterclockwise
    ],
)
def test_wheels_only_moves_chassis_and_wheels(u, expected_chassis):
    row = run(make_bot(), u, ARM_STILL)
    assert np.allclose(row[CHASSIS], expected_chassis, atol=1e-3)
    assert np.allclose(row[WHEELS], np.array(u) * N_STEPS * DELTA_TIME)
    assert np.allclose(row[ARM], 0)


def test_one_step_forward():
    row = run(make_bot(), (10, 10, 10, 10), ARM_STILL, steps=1)
    assert np.allclose(row[CHASSIS], [0.0, 0.00475, 0.0])
    assert np.allclose(row[WHEELS], 0.1)


def test_arm_only_moves_joints():
    row = run(make_bot(), WHEELS_STILL, (1.0, 0, 0, 0, 0))
    assert np.allclose(row[ARM], [1.0, 0, 0, 0, 0])
    assert np.allclose(row[CHASSIS], 0)
    assert np.allclose(row[WHEELS], 0)


def test_wheels_and_arm_together_equal_each_alone():
    u = (1.0, -2.0, 0.5, 3.0)
    thetadot = (0.3, -0.5, 0.2, 0.7, -0.4)
    together = run(make_bot(), u, thetadot)
    wheels_alone = run(make_bot(), u, ARM_STILL)
    arm_alone = run(make_bot(), WHEELS_STILL, thetadot)

    assert np.allclose(together[CHASSIS], wheels_alone[CHASSIS])
    assert np.allclose(together[WHEELS], wheels_alone[WHEELS])
    assert np.allclose(together[ARM], arm_alone[ARM])


def test_step_does_not_change_gripper():
    bot = make_bot()
    bot.gripper = GripperState.CLOSED
    row = run(bot, (10, 10, 10, 10), (1.0, 0, 0, 0, 0))
    assert row[GRIPPER] == 1


def test_speeds_are_clipped_on_both_parts():
    bot = make_bot()
    max_wheel = bot.platform.wheels[0].max_speed
    max_joint = bot.arm.list_segments[0].max_theta_dot
    row = run(bot, (100 * max_wheel,) * 4, (100 * max_joint, 0, 0, 0, 0),
              steps=1)
    assert np.allclose(row[WHEELS], max_wheel * DELTA_TIME)
    assert np.isclose(row[ARM][0], max_joint * DELTA_TIME)


@pytest.mark.parametrize("length", [0, 4, 5, 8, 10])
def test_wrong_number_of_speeds_raises(length):
    with pytest.raises(ValueError):
        make_bot().step(np.ones(length))


@pytest.mark.parametrize("length", [8, 10])
def test_wrong_number_of_speeds_moves_nothing(length):
    bot = make_bot()
    with pytest.raises(ValueError):
        bot.step(np.ones(length))
    assert np.allclose(bot.get_config_bot(), np.zeros(13))


def test_T_se_follows_step():
    """After stepping, get_T_se reflects the new chassis and arm state."""
    bot = make_bot()
    run(bot, (10, 10, 10, 10), (np.pi / 2, 0, 0, 0, 0))
    p = bot.get_T_se(bot.platform.position)[:3, 3]
    # chassis 0.475 m forward; J1 +90 deg puts the gripper 0.033 m along +y
    # from the arm base, which sits 0.1662 m ahead of the chassis centre
    assert np.allclose(p, [0.475 + 0.1662, 0.033, 0.7535])
