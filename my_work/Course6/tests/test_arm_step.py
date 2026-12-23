"""Tests for Arm.step (arm part of NextState, capstone milestone 1).

One step applies the given joint speeds for DELTA_TIME:
    theta_i <- theta_i + clip(thetadot_i, -max_i, max_i) * dt
The end-effector pose is not stored: it follows from the new thetas.
"""
import numpy as np
import pytest

from constants import DELTA_TIME
from test_arm import M_0E_REF, make_youbot

N_STEPS = 100            # 1 second


def max_speed(arm, i=0):
    return arm.list_segments[i].max_theta_dot


def test_one_step_integrates_every_joint():
    arm = make_youbot()
    speeds = np.array([0.5, -0.3, 0.2, 0.1, -0.4])
    arm.step(speeds)
    assert np.allclose(arm.get_thetalist(), speeds * DELTA_TIME)


def test_one_second_at_one_rad_per_second_moves_J1_one_radian():
    arm = make_youbot()
    for _ in range(N_STEPS):
        arm.step([1.0, 0, 0, 0, 0])
    assert np.allclose(arm.get_thetalist(), [1.0, 0, 0, 0, 0])


def test_step_starts_from_current_thetas():
    start = (0.2, -0.3, 0.5, -0.8, 0.4)
    arm = make_youbot(start)
    arm.step([1.0, 1.0, 1.0, 1.0, 1.0])
    assert np.allclose(arm.get_thetalist(), np.array(start) + DELTA_TIME)


def test_zero_speed_keeps_thetas():
    start = (0.2, -0.3, 0.5, -0.8, 0.4)
    arm = make_youbot(start)
    for _ in range(N_STEPS):
        arm.step([0, 0, 0, 0, 0])
    assert np.allclose(arm.get_thetalist(), start)


@pytest.mark.parametrize("sign", [1, -1])
def test_speed_above_limit_is_clipped(sign):
    arm = make_youbot()
    limit = max_speed(arm)
    arm.step([sign * 10 * limit, 0, 0, 0, 0])
    assert np.isclose(arm.get_thetalist()[0], sign * limit * DELTA_TIME)
    assert np.isclose(arm.list_segments[0].theta_dot, sign * limit)


def test_speed_within_limit_is_not_clipped():
    arm = make_youbot()
    speed = 0.5 * max_speed(arm)
    arm.step([speed, 0, 0, 0, 0])
    assert np.isclose(arm.list_segments[0].theta_dot, speed)


def test_each_joint_uses_its_own_limit():
    arm = make_youbot()
    arm.list_segments[1].max_theta_dot = 0.5
    arm.step([100, 100, 0, 0, 0])
    thetas = arm.get_thetalist()
    assert np.isclose(thetas[0], max_speed(arm, 0) * DELTA_TIME)
    assert np.isclose(thetas[1], 0.5 * DELTA_TIME)


@pytest.mark.parametrize("speeds", [[1, 0, 0, 0], [1, 0, 0, 0, 0, 0], []])
def test_wrong_number_of_speeds_raises(speeds):
    arm = make_youbot()
    with pytest.raises(ValueError):
        arm.step(speeds)


def test_wrong_number_of_speeds_does_not_move_the_arm():
    arm = make_youbot()
    with pytest.raises(ValueError):
        arm.step([1, 1, 1, 1])
    assert np.allclose(arm.get_thetalist(), [0, 0, 0, 0, 0])


def test_end_effector_pose_follows_the_new_thetas():
    """No stored EF pose: get_T_0e must reflect the thetas after step."""
    arm = make_youbot()
    assert np.allclose(arm.get_T_0e(), M_0E_REF)
    for _ in range(N_STEPS):
        arm.step([np.pi / 2, 0, 0, 0, 0])      # J1 +90 deg in 1 s
    assert np.allclose(arm.get_T_0e()[:3, 3], [0, 0.033, 0.6546])


def test_step_does_not_change_home_geometry():
    """step moves thetas only: M and Blist stay the same."""
    arm = make_youbot()
    Blist_before, M_before = arm.get_Blist()
    arm.step([0.5, -0.3, 0.2, 0.1, -0.4])
    Blist_after, M_after = arm.get_Blist()
    assert np.allclose(M_before, M_after)
    assert np.allclose(Blist_before, Blist_after)
