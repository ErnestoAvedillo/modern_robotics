"""Tests for the dynamics of the arm: mass properties of each segment, the
lists used by modern_robotics (Mlist, Glist, Slist), gravity torques and
inverse dynamics.

The gravity torques are compared with a calculation that uses none of those
lists: the change of potential energy when each joint moves a little. The
inverse dynamics is compared with the change of the total energy."""
import json
from pathlib import Path

import modern_robotics as mr
import numpy as np
import pytest

from arm import Arm
from build_bot import build_bot
from segment import Segment

CODE = Path(__file__).resolve().parent.parent / "code"
g = 9.81
VERTICAL = np.radians([170, 65, -146, 102.5, 167.5])
HORIZONTAL = np.radians([170, 155, -146, 102.5, 167.5])
BENT = np.radians([91, 19, -105, 48, 16])
INERTIA = np.array([[0.004, 0.0005, 0], [0.0005, 0.003, 0], [0, 0, 0.002]])


def make_segment(**data):
    return Segment(**{"segment_type": "REVOLUTE", "T_next": np.eye(4),
                      "axis": np.array([0.0, 1.0, 0.0]), **data})


def set_thetas(arm, thetas):
    for segment, theta in zip(arm.list_segments, thetas):
        segment.theta = float(theta)


def torques_from_energy(arm, thetas, step=1e-6):
    """Torques that hold the arm still, from its potential energy. Mass and
    centre of mass are read from the G of each segment."""
    G_list = arm.get_G_list()

    def energy(q):
        T, total = arm.get_T_b0(), 0.0
        for segment, G, theta in zip(arm.list_segments, G_list, q):
            screw = segment.get_screw_array() * theta
            T = T @ mr.MatrixExp6(mr.VecTose3(screw))
            mass = G[5, 5]
            com = np.array([G[2, 4], G[0, 5], G[1, 3]]) / mass
            total += mass * g * (T @ np.append(com, 1))[2]
            T = T @ segment.T_next
        return total

    return np.array([(energy(thetas + d) - energy(thetas - d)) / (2 * step)
                     for d in step * np.eye(len(thetas))])


def total_energy(arm, thetas, theta_dots, step=1e-5):
    """Kinetic plus potential energy. The twist of each segment comes from
    how its pose changes, not from the lists of the arm."""
    def poses(q):
        T, result = arm.get_T_b0(), []
        for segment, theta in zip(arm.list_segments, q):
            screw = segment.get_screw_array() * theta
            T = T @ mr.MatrixExp6(mr.VecTose3(screw))
            result.append(T)
            T = T @ segment.T_next
        return result

    energy = 0.0
    for segment, T, after, before in zip(arm.list_segments, poses(thetas),
                                         poses(thetas + step * theta_dots),
                                         poses(thetas - step * theta_dots)):
        T_dot = (after - before) / (2 * step)
        twist = mr.se3ToVec(mr.TransInv(T) @ T_dot)
        energy += twist @ segment.get_G() @ twist / 2
        energy += segment.mass * g * (T @ np.append(segment.com, 1))[2]
    return energy


@pytest.fixture
def youbot():
    """Arm of the youBot, built from youBot.json and the URDF"""
    config = json.loads((CODE / "youBot.json").read_text())
    return build_bot(config, CODE).arm


# --- Segment: mass, com and inertia ---------------------------------------

def test_mass_properties_are_zero_by_default():
    segment = make_segment()
    assert segment.mass == 0
    np.testing.assert_array_equal(segment.com, np.zeros(3))
    np.testing.assert_array_equal(segment.inertia, np.zeros((3, 3)))


def test_segments_do_not_share_their_default_arrays():
    first, second = make_segment(), make_segment()
    first.com[0] = 1
    first.inertia[0, 0] = 1
    assert second.com[0] == 0
    assert second.inertia[0, 0] == 0


@pytest.mark.parametrize("data", [
    {"mass": -1.0},
    {"com": np.zeros(2)},
    {"inertia": np.eye(2)},
    {"inertia": np.array([[1, 0.5, 0], [0, 1, 0], [0, 0, 1.0]])},
], ids=["negative mass", "com of 2", "2x2 inertia", "not symmetric"])
def test_wrong_mass_properties_are_rejected(data):
    with pytest.raises(ValueError):
        make_segment(**data)


# --- Segment: G -----------------------------------------------------------

def test_G_with_the_com_at_the_origin():
    G = make_segment(mass=2.0, inertia=INERTIA).get_G()
    expected = np.zeros((6, 6))
    expected[:3, :3] = INERTIA
    expected[3:, 3:] = 2.0 * np.eye(3)
    np.testing.assert_allclose(G, expected, atol=1e-12)


def test_G_of_a_point_mass_away_from_the_origin():
    """2 kg at 0.5 m along z: m d^2 = 0.5 around x and y, 0 around z"""
    G = make_segment(mass=2.0, com=np.array([0, 0, 0.5])).get_G()
    np.testing.assert_allclose(G[:3, :3], np.diag([0.5, 0.5, 0]), atol=1e-12)


def test_G_gives_the_kinetic_energy():
    """Energy = translation of the centre of mass + rotation about it"""
    mass, com = 1.5, np.array([0.1, -0.2, 0.3])
    G = make_segment(mass=mass, com=com, inertia=INERTIA).get_G()
    omega, v = np.array([0.3, -0.5, 0.7]), np.array([1.0, 0.2, -0.4])
    twist = np.concatenate((omega, v))
    v_com = v + np.cross(omega, com)
    expected = (mass * v_com @ v_com + omega @ INERTIA @ omega) / 2
    assert twist @ G @ twist / 2 == pytest.approx(expected)


# --- Arm: the three lists -------------------------------------------------

def test_shapes_of_the_lists(youbot):
    assert np.shape(youbot.get_M_list()) == (6, 4, 4)
    assert np.shape(youbot.get_G_list()) == (5, 6, 6)
    assert np.shape(youbot.get_S_list()) == (6, 5)


def test_M_list_goes_from_the_chassis_to_the_end_effector(youbot):
    T = np.eye(4)
    for M in youbot.get_M_list():
        T = T @ M
    np.testing.assert_allclose(T, youbot.get_T_b0() @ youbot.get_M(),
                               atol=1e-12)


def test_S_list_and_B_list_give_the_same_pose(youbot):
    set_thetas(youbot, BENT)
    home = youbot.get_T_b0() @ youbot.get_M()
    T_be = mr.FKinSpace(home, youbot.get_S_list(), BENT)
    np.testing.assert_allclose(T_be, youbot.get_T_b0() @ youbot.get_T_0e(),
                               atol=1e-9)


def test_mass_matrix_is_symmetric_and_positive(youbot):
    M = mr.MassMatrix(BENT, youbot.get_M_list(), youbot.get_G_list(),
                      youbot.get_S_list())
    np.testing.assert_allclose(M, M.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(M) > 0)


# --- Data from the URDF ---------------------------------------------------

def test_each_segment_has_the_mass_of_its_link(youbot):
    """Segment 5 is not checked here: it also carries the gripper"""
    masses = [segment.mass for segment in youbot.list_segments]
    np.testing.assert_allclose(masses[:4], [2.412, 1.155, 0.934, 0.877])


@pytest.mark.parametrize("number", [2, 3, 4])
def test_com_is_along_the_link(youbot, number):
    """Links 2, 3 and 4 are long in z. The original URDF had other axes"""
    com = youbot.list_segments[number - 1].com
    assert np.argmax(np.abs(com)) == 2
    assert com[2] > 0


@pytest.mark.parametrize("number", [2, 3])
def test_smallest_inertia_is_around_the_long_axis(youbot, number):
    inertia = youbot.list_segments[number - 1].inertia
    assert np.argmin(np.diag(inertia)) == 2


# --- Gravity torques ------------------------------------------------------

def test_gravity_torques_of_two_horizontal_bars():
    """Two bars of 1 m along x, with their mass in the middle. By hand:
    joint 2 holds 1 kg at 0.5 m; joint 1 holds 2 kg at 0.5 m and 1 kg at
    1.5 m. A positive turn around y lowers the bar, so the signs are
    negative."""
    T_next = mr.RpToTrans(np.eye(3), [1, 0, 0])
    com = np.array([0.5, 0, 0])
    arm = Arm(T_b0=np.eye(4),
              list_segments=[make_segment(T_next=T_next, com=com, mass=2.0),
                             make_segment(T_next=T_next, com=com, mass=1.0)])
    np.testing.assert_allclose(arm.get_gravity_torques(),
                               [-2.5 * g, -0.5 * g], atol=1e-9)


@pytest.mark.parametrize("thetas", [VERTICAL, HORIZONTAL, BENT],
                         ids=["vertical", "horizontal", "bent"])
def test_gravity_torques_match_the_potential_energy(youbot, thetas):
    set_thetas(youbot, thetas)
    np.testing.assert_allclose(youbot.get_gravity_torques(),
                               torques_from_energy(youbot, thetas), atol=1e-6)


def test_vertical_arm_needs_almost_no_torque(youbot):
    set_thetas(youbot, VERTICAL)
    assert np.all(np.abs(youbot.get_gravity_torques()) < 0.05)


def test_joint_1_never_works_against_gravity(youbot):
    """Its axis is vertical: turning it does not raise or lower anything"""
    set_thetas(youbot, BENT)
    assert youbot.get_gravity_torques()[0] == pytest.approx(0, abs=1e-9)


# --- Inverse dynamics -----------------------------------------------------

def test_inverse_dynamics_of_one_bar():
    """2 kg at 0.5 m on a horizontal bar. By hand: m d^2 = 0.5 times the
    acceleration, plus the gravity torque"""
    arm = Arm(T_b0=np.eye(4),
              list_segments=[make_segment(com=np.array([0.5, 0, 0]),
                                          mass=2.0)])
    torques = arm.get_inverse_dynamics(np.zeros(1), np.zeros(1),
                                       np.array([3.0]))
    np.testing.assert_allclose(torques, [0.5 * 3.0 - 2.0 * g * 0.5],
                               atol=1e-9)


@pytest.mark.parametrize("thetas", [VERTICAL, HORIZONTAL, BENT],
                         ids=["vertical", "horizontal", "bent"])
def test_arm_at_rest_only_needs_the_gravity_torques(youbot, thetas):
    set_thetas(youbot, thetas)
    torques = youbot.get_inverse_dynamics(thetas, np.zeros(5), np.zeros(5))
    np.testing.assert_allclose(torques, youbot.get_gravity_torques(),
                               atol=1e-9)


def test_inverse_dynamics_uses_the_given_angles(youbot):
    """Not the current angles of the segments"""
    set_thetas(youbot, HORIZONTAL)
    expected = youbot.get_gravity_torques()
    set_thetas(youbot, VERTICAL)
    torques = youbot.get_inverse_dynamics(HORIZONTAL, np.zeros(5),
                                          np.zeros(5))
    np.testing.assert_allclose(torques, expected, atol=1e-9)


def test_lifting_faster_needs_more_torque(youbot):
    """Joint 2 lifts the arm when it turns in the negative direction"""
    torques = [abs(youbot.get_inverse_dynamics(
        HORIZONTAL, np.zeros(5), np.array([0, acceleration, 0, 0, 0]))[1])
        for acceleration in (0.0, -1.0, -2.0)]
    assert torques[0] < torques[1] < torques[2]


@pytest.mark.parametrize("seed", range(5))
def test_power_of_the_motors_is_the_change_of_energy(youbot, seed):
    """Torque times speed, added over the joints, is how fast the energy of
    the arm grows. It covers angles, speeds and accelerations together"""
    q, dq, ddq = np.random.default_rng(seed).uniform(-1.5, 1.5, (3, 5))
    power = youbot.get_inverse_dynamics(q, dq, ddq) @ dq

    def energy(t):
        return total_energy(youbot, q + dq * t + ddq * t**2 / 2, dq + ddq * t)

    dt = 1e-4
    assert power == pytest.approx((energy(dt) - energy(-dt)) / (2 * dt),
                                  abs=1e-4)


# --- Forward dynamics -----------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_forward_dynamics_undoes_the_inverse_dynamics(youbot, seed):
    q, dq, ddq = np.random.default_rng(seed).uniform(-1.5, 1.5, (3, 5))
    tau = youbot.get_inverse_dynamics(q, dq, ddq)
    np.testing.assert_allclose(youbot.get_forward_dynamics(q, dq, tau), ddq,
                               atol=1e-9)


def test_gravity_torques_keep_the_arm_still(youbot):
    set_thetas(youbot, HORIZONTAL)
    ddq = youbot.get_forward_dynamics(HORIZONTAL, np.zeros(5),
                                      youbot.get_gravity_torques())
    np.testing.assert_allclose(ddq, np.zeros(5), atol=1e-9)


def test_free_fall_of_one_bar():
    """2 kg at 0.5 m, horizontal and without torque. By hand: the
    acceleration is g / 0.5, and the positive direction lowers the bar"""
    arm = Arm(T_b0=np.eye(4),
              list_segments=[make_segment(com=np.array([0.5, 0, 0]),
                                          mass=2.0)])
    ddq = arm.get_forward_dynamics(np.zeros(1), np.zeros(1), np.zeros(1))
    np.testing.assert_allclose(ddq, [g / 0.5], atol=1e-9)
