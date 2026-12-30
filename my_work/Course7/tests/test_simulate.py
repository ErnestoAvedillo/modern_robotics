"""Tests for simulate_arm: the arm moves with the torques it is given."""
import json
from pathlib import Path

import numpy as np
import pytest

from arm import Arm
from build_bot import build_bot
from constants import DELTA_TIME
from segment import Segment
from simulate import make_controller, make_tracker, simulate_arm

CODE = Path(__file__).resolve().parent.parent / "code"
g = 9.81
HORIZONTAL = np.radians([170, 155, -146, 102.5, 167.5])


def no_torque(thetalist, theta_dots, k):
    return np.zeros(len(thetalist))


@pytest.fixture(scope="module")
def youbot():
    config = json.loads((CODE / "youBot.json").read_text())
    return build_bot(config, CODE).arm


@pytest.fixture
def pendulum():
    """2 kg at 0.5 m from the joint. At 0 rad it is horizontal, and it hangs
    straight down at 90 degrees"""
    return Arm(T_b0=np.eye(4), list_segments=[
        Segment(segment_type="REVOLUTE", T_next=np.eye(4),
                axis=np.array([0.0, 1.0, 0.0]),
                mass=2.0, com=np.array([0.5, 0, 0]))])


def test_one_row_per_instant_starting_at_the_initial_angles(pendulum):
    history = simulate_arm(pendulum, np.array([0.3]), no_torque, 0.05)
    assert history.shape == (6, 1)
    assert history[0, 0] == 0.3


def test_gravity_torques_hold_the_arm(youbot):
    def hold(thetalist, theta_dots, k):
        rest = np.zeros(len(thetalist))
        return youbot.get_inverse_dynamics(thetalist, rest, rest)

    history = simulate_arm(youbot, HORIZONTAL, hold, 0.5)
    np.testing.assert_allclose(history[-1], HORIZONTAL, atol=1e-6)


def test_arm_falls_without_torque(youbot):
    """Joint 2 goes down from 140 degrees until its limit, 155"""
    history = np.degrees(simulate_arm(youbot, TARGET, no_torque, 0.1))
    assert np.all(np.diff(history[:, 1]) >= 0)
    assert history[-1, 1] == pytest.approx(155)


def test_pendulum_released_near_the_bottom_swings_back(pendulum):
    """Small swings: half a period, pi sqrt(d / g), takes it to the other
    side"""
    bottom, swing = np.pi / 2, 0.05
    half_period = np.pi * np.sqrt(0.5 / g)
    history = simulate_arm(pendulum, np.array([bottom + swing]), no_torque,
                           half_period, dt=0.0005)
    assert history[-1, 0] == pytest.approx(bottom - swing, abs=0.001)


def test_constant_acceleration_gives_the_expected_angle(pendulum):
    """Torques chosen for 2 rad/s^2: after 1 s the angle is 2 t^2 / 2 = 1"""
    def push(thetalist, theta_dots, k):
        return pendulum.get_inverse_dynamics(thetalist, theta_dots,
                                             np.array([2.0]))

    history = simulate_arm(pendulum, np.zeros(1), push, 1.0, dt=0.001)
    assert history[-1, 0] == pytest.approx(1.0, abs=0.002)


# --- Control --------------------------------------------------------------

TARGET = np.radians([170, 140, -146, 102.5, 167.5])


def test_controller_at_the_target_only_holds_the_weight(youbot):
    rest = np.zeros(5)
    tau = make_controller(youbot, TARGET, 100, 20)(TARGET, rest, 0)
    np.testing.assert_allclose(
        tau, youbot.get_inverse_dynamics(TARGET, rest, rest), atol=1e-9)


def test_controller_takes_the_arm_to_the_target(youbot):
    start = TARGET + np.radians([3, 5, -4, 2, 6])
    history = simulate_arm(youbot, start,
                           make_controller(youbot, TARGET, 100, 20), 1.0)
    np.testing.assert_allclose(history[-1], TARGET, atol=np.radians(0.05))


def test_critical_damping_does_not_overshoot(youbot):
    """Kd = 2 sqrt(Kp): it arrives without going past the target. Without
    Kd it does go past"""
    start = TARGET + np.radians([0, 5, 0, 0, 0])

    def lowest_error(Kd):
        history = simulate_arm(youbot, start,
                               make_controller(youbot, TARGET, 100, Kd), 0.5)
        return np.degrees(history[:, 1] - TARGET[1]).min()

    assert lowest_error(20) > -0.01
    assert lowest_error(0) < -3


# --- Limits of the motors -------------------------------------------------

def test_max_torques_of_the_youbot(youbot):
    np.testing.assert_allclose(youbot.get_max_torques(), [9.5, 9.5, 6, 2, 1])


@pytest.mark.parametrize("sign", [1, -1])
def test_motor_gives_its_maximum_when_asked_for_more(sign):
    """Without weight: 0.5 kg m^2 and at most 1 N m give 2 rad/s^2, so the
    angle after 1 s is 1 rad, however much torque is asked for"""
    arm = Arm(T_b0=np.eye(4), list_segments=[
        Segment(segment_type="REVOLUTE", T_next=np.eye(4),
                axis=np.array([0.0, 0.0, 1.0]), mass=2.0,
                com=np.array([0.5, 0, 0]), max_torque=1.0)])
    history = simulate_arm(arm, np.zeros(1),
                           lambda q, dq, k: np.array([sign * 50.0]), 1.0,
                           dt=0.001)
    assert history[-1, 0] == pytest.approx(sign, abs=0.002)


def test_weak_motor_lets_the_arm_drop_before_recovering(youbot):
    """10 degrees low: the control asks for more than the 9.5 N m of the
    motor of joint 2, so the arm falls first and gets there later"""
    start = TARGET + np.radians([0, 10, 0, 0, 0])
    history = simulate_arm(youbot, start,
                           make_controller(youbot, TARGET, 100, 20), 1.0)
    error = np.degrees(history[:, 1] - TARGET[1])
    assert error.max() > 10.5
    assert abs(error[-1]) < 0.1


# --- Limits of the joints -------------------------------------------------

def test_joints_stay_inside_their_limits(youbot):
    """Each joint has its own minimum: for joint 3 it is -297 degrees, and
    its maximum is 0"""
    history = np.degrees(simulate_arm(youbot, TARGET, no_torque, 0.6))
    assert np.all(history >= np.array([0, 0, -297, 0, 0]) - 1e-9)
    assert np.all(history <= np.array([338, 155, 0, 205, 335]) + 1e-9)
    assert history[1, 2] == pytest.approx(-146, abs=2)      # it does not jump


@pytest.mark.parametrize("sign, stop", [(1, 0.5), (-1, -0.2)])
def test_joint_stops_at_its_limit_and_can_leave_it(sign, stop):
    """Pushed against a limit it does not gain speed, so it leaves as soon
    as the torque changes direction"""
    arm = Arm(T_b0=np.eye(4), list_segments=[
        Segment(segment_type="REVOLUTE", T_next=np.eye(4),
                axis=np.array([0.0, 0.0, 1.0]), mass=2.0,
                com=np.array([0.5, 0, 0]), min_theta=-0.2, max_theta=0.5)])
    calls = []

    def push_and_return(thetalist, theta_dots, k):
        calls.append(theta_dots[0])
        return np.array([sign * (5.0 if len(calls) <= 100 else -5.0)])

    history = simulate_arm(arm, np.zeros(1), push_and_return, 1.05)
    assert history[100, 0] == pytest.approx(stop)
    # 5 N m / 0.5 kg m^2 during one step: the speed does not build up
    assert abs(calls[100]) <= 10 * 0.01 + 1e-9
    assert abs(history[105, 0]) < abs(stop)


# --- Following a trajectory -----------------------------------------------

@pytest.fixture
def swing():
    """(angles, speeds, accelerations) of a smooth movement of the pendulum,
    1 s in steps of 0.01 s. Row k of the accelerations leads to the speed of
    row k + 1"""
    dt = 0.01
    speeds = np.sin(np.arange(101) * dt * 2 * np.pi)[:, np.newaxis]
    angles = 0.3 + np.vstack((np.zeros((1, 1)),
                              np.cumsum(speeds[:-1], axis=0) * dt))
    accelerations = np.vstack((np.diff(speeds, axis=0) / dt,
                               np.zeros((1, 1))))
    return angles, speeds, accelerations


def test_tracker_follows_the_trajectory(pendulum, swing):
    angles = swing[0]
    history = simulate_arm(pendulum, angles[0],
                           make_tracker(pendulum, *swing, 100, 20), 1.0)
    np.testing.assert_allclose(history, angles, atol=1e-6)


def test_tracker_corrects_an_initial_error(pendulum, swing):
    angles = swing[0]
    history = simulate_arm(pendulum, angles[0] + 0.1,
                           make_tracker(pendulum, *swing, 100, 20), 1.0)
    error = np.abs(history - angles)[:, 0]
    assert error[0] == pytest.approx(0.1)
    assert error[-1] < 0.002


# --- Load that appears and disappears -------------------------------------

@pytest.fixture
def cube():
    """(payloads, G): 0.5 kg at the end-effector frame, only from step 20 to
    step 59 of 100"""
    G = np.zeros((6, 6))
    G[3:, 3:] = 0.5 * np.eye(3)
    return [G if 20 <= k < 60 else None for k in range(100)]


@pytest.fixture
def long_pendulum():
    """The end-effector is 1 m from the joint, so the load is noticeable"""
    T_next = np.eye(4)
    T_next[0, 3] = 1.0
    return Arm(T_b0=np.eye(4), list_segments=[
        Segment(segment_type="REVOLUTE", T_next=T_next,
                axis=np.array([0.0, 1.0, 0.0]),
                mass=2.0, com=np.array([0.5, 0, 0]))])


def test_control_that_knows_about_the_load_does_not_deviate(long_pendulum,
                                                            swing, cube):
    tracker = make_tracker(long_pendulum, *swing, 100, 20, payloads=cube)
    history = simulate_arm(long_pendulum, swing[0][0], tracker, 1.0,
                           payloads=cube)
    np.testing.assert_allclose(history, swing[0], atol=1e-6)


def test_unexpected_load_lowers_the_arm_while_it_is_there(long_pendulum,
                                                          swing, cube):
    """Positive angles are downwards"""
    tracker = make_tracker(long_pendulum, *swing, 100, 20)
    history = simulate_arm(long_pendulum, swing[0][0], tracker, 1.0,
                           payloads=cube)
    error = np.degrees(history - swing[0])[:, 0]
    np.testing.assert_allclose(error[:21], 0, atol=1e-6)
    assert error[60] > 1
    assert abs(error[-1]) < error[60] / 5


def test_integral_adds_up_the_error_over_time(long_pendulum):
    """After 1 s with an error of 0.1 rad, the integral is worth 0.1 rad s"""
    steps = round(1 / DELTA_TIME)
    desired = np.full((steps, 1), 0.1)
    still = np.zeros((steps, 1))
    tracker = make_tracker(long_pendulum, desired, still, still,
                           Kp=0, Kd=0, Ki=50)
    for k in range(steps):
        tau = tracker(np.zeros(1), np.zeros(1), k)
    acceleration = long_pendulum.get_forward_dynamics(np.zeros(1),
                                                      np.zeros(1), tau)
    np.testing.assert_allclose(acceleration, 50 * 0.1)


def test_integral_lifts_an_unknown_load(long_pendulum, cube):
    """The load is there from the beginning and is never released"""
    steps = round(4 / DELTA_TIME)
    load = next(G for G in cube if G is not None)
    still = np.zeros((steps, 1))
    errors = []
    for Ki in (0, 500):
        tracker = make_tracker(long_pendulum, still, still, still,
                               100, 20, Ki=Ki)
        history = simulate_arm(long_pendulum, np.zeros(1), tracker, 4.0,
                               payloads=[load] * steps)
        errors.append(abs(history[-1, 0]))
    assert np.degrees(errors[0]) > 1
    assert errors[1] < errors[0] / 50
