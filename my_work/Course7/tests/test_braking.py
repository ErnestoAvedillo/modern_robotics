"""Tests for the gradual braking of the arm near its joint limits."""
import numpy as np

from arm import Arm
from constants import BRAKING_TIME, DELTA_TIME
from segment import Segment


def make_arm(theta, min_theta=-1.0, max_theta=2.0):
    """Arm with one revolute joint, in rad"""
    segment = Segment(segment_type="REVOLUTE", axis=np.array([0, 0, 1]),
                      T_next=np.eye(4), theta=theta, min_theta=min_theta,
                      max_theta=max_theta)
    return Arm(list_segments=[segment], T_b0=np.eye(4))


def test_allowed_speed_is_the_distance_over_the_braking_time():
    slowest, fastest = make_arm(0.5).get_theta_dot_limits()
    np.testing.assert_allclose(slowest, [-1.5 / BRAKING_TIME])
    np.testing.assert_allclose(fastest, [1.5 / BRAKING_TIME])


def test_at_the_limit_the_joint_can_only_move_away():
    slowest, fastest = make_arm(2.0).get_theta_dot_limits()
    np.testing.assert_allclose(fastest, [0])
    assert slowest[0] < 0
    slowest, fastest = make_arm(-1.0).get_theta_dot_limits()
    np.testing.assert_allclose(slowest, [0])
    assert fastest[0] > 0


def test_joint_without_limits_is_not_slowed_down():
    arm = make_arm(0.5, min_theta=-np.inf, max_theta=np.inf)
    slowest, fastest = arm.get_theta_dot_limits()
    assert slowest[0] == -np.inf and fastest[0] == np.inf


def test_joint_at_the_allowed_speed_stops_gradually_before_the_limit():
    arm = make_arm(1.9)
    speeds = []
    for _ in range(round(2 / DELTA_TIME)):
        speeds.append(arm.get_theta_dot_limits()[1][0])
        arm.step([speeds[-1]])
    assert np.all(np.diff(speeds) < 0)
    assert 1.999 < arm.get_thetalist()[0] <= 2.0
