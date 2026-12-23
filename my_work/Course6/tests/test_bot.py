"""Tests for Bot: end-effector pose T_se and mobile-manipulator Jacobian J_e.

    T_se = T_sb(q) @ T_b0 @ T_0e(theta)
    J_e  = [ Ad(T_eb) F6  |  J_arm ]     (6x9, wheels first, then joints)

The Jacobian is checked against a finite-difference twist: moving wheels and
joints for a tiny dt must change T_se by exp([J_e @ (u, thetadot)] dt).
"""
import modern_robotics as mr
import numpy as np
import pytest

from base_platform import BasePlatform, Position
from bot import Bot
from test_arm import BLIST_REF, M_0E_REF, T_B0_OFFSET, make_youbot

# youBot chassis data (same as test_base_platform)
WHEEL_DIAMETER = 0.095
PLATFORM_LENGTH = 0.47
PLATFORM_WIDTH = 0.3
PLATFORM_HEIGHT = 0.0963

HOME_THETAS = (0, 0, 0, 0, 0)


def make_platform(position: Position) -> BasePlatform:
    return BasePlatform(wheel_diameter=WHEEL_DIAMETER,
                        platform_length=PLATFORM_LENGTH,
                        platform_width=PLATFORM_WIDTH,
                        platform_height=PLATFORM_HEIGHT,
                        position=position,
                        delta_position=Position(),
                        velocity=Position())


def chassis(phi=0.0, x=0.0, y=0.0) -> Position:
    """Chassis pose with phi in rad; Position takes degrees on input."""
    return Position(theta=np.degrees(phi), x=x, y=y)


def make_bot(position=None, thetas=HOME_THETAS) -> Bot:
    if position is None:
        position = Position()
    return Bot(platform=make_platform(position), arm=make_youbot(thetas))


# -------------------------------------------------------------------- T_se

def test_T_se_at_home():
    bot = make_bot()
    T_se = bot.get_T_se(bot.platform.position)
    expected_p = [T_B0_OFFSET[0] + M_0E_REF[0, 3],
                  0.0,
                  PLATFORM_HEIGHT + T_B0_OFFSET[2] + M_0E_REF[2, 3]]
    assert np.allclose(T_se[:3, :3], np.eye(3))
    assert np.allclose(T_se[:3, 3], expected_p)     # (0.1992, 0, 0.7535)


def test_T_se_follows_chassis_translation():
    home = make_bot()
    moved_pos = chassis(0.0, 1.0, -2.0)
    moved = make_bot(moved_pos)
    p_home = home.get_T_se(home.platform.position)[:3, 3]
    p_moved = moved.get_T_se(moved_pos)[:3, 3]
    shift = p_moved - p_home
    assert np.allclose(shift, [1.0, -2.0, 0.0])


def test_T_se_follows_chassis_rotation():
    """Chassis turned 90 deg: gripper (0.1992 m ahead) ends up along +y."""
    pos = chassis(np.pi / 2)
    bot = make_bot(pos)
    p = bot.get_T_se(pos)[:3, 3]
    assert np.allclose(p, [0.0, 0.1992, 0.7535])


def test_T_se_includes_arm_configuration():
    thetas = (0.2, -0.3, 0.5, -0.8, 0.4)
    pos = chassis(0.3, 0.5, -0.2)
    bot = make_bot(pos, thetas)
    expected = (bot.platform.get_Tsb(pos)
                @ mr.RpToTrans(np.eye(3), T_B0_OFFSET)
                @ mr.FKinBody(M_0E_REF, BLIST_REF, list(thetas)))
    assert np.allclose(bot.get_T_se(pos), expected)


# ---------------------------------------------------------------- Jacobian

def test_jacobian_shape():
    assert make_bot().get_Jacobian().shape == (6, 9)


def test_jacobian_arm_columns_at_home_are_Blist():
    J = make_bot().get_Jacobian()
    assert np.allclose(J[:, 4:], BLIST_REF)


def test_jacobian_base_columns_at_home():
    """At home T_eb is a pure translation of -(0.1992, 0, 0.6572): the wheel
    columns must be Ad(T_eb) @ F6, not F6 itself."""
    bot = make_bot()
    F6 = bot.platform.get_F6()
    T_be = mr.RpToTrans(np.eye(3), T_B0_OFFSET) @ M_0E_REF
    expected = mr.Adjoint(mr.TransInv(T_be)) @ F6
    J_base = bot.get_Jacobian()[:, :4]
    assert np.allclose(J_base, expected)
    assert not np.allclose(J_base, F6)


def test_jacobian_base_columns_do_not_depend_on_chassis_pose():
    """J_e is expressed in {e}: where the chassis sits in {s} is irrelevant."""
    thetas = (0.2, -0.3, 0.5, -0.8, 0.4)
    J_a = make_bot(Position(), thetas).get_Jacobian()
    J_b = make_bot(chassis(1.1, 3.0, -1.0), thetas).get_Jacobian()
    assert np.allclose(J_a, J_b)


def _T_se_after(position, thetas, u, thetadot, dt):
    """T_se after driving wheels at u and joints at thetadot for dt."""
    bot = make_bot(position, thetas)
    Vb3 = bot.platform.get_F() @ u
    Vb6 = np.array([0, 0, Vb3[0], Vb3[1], Vb3[2], 0])
    T_sb = bot.platform.get_Tsb(position) @ mr.MatrixExp6(
        mr.VecTose3(Vb6 * dt))
    moved = make_bot(position, tuple(np.array(thetas) + thetadot * dt))
    return T_sb @ moved.arm.get_T_b0() @ moved.arm.get_T_0e()


def _finite_difference_twist(position, thetas, u, thetadot, dt):
    """Body twist of {e} measured by actually moving wheels and joints.

    Central difference: [V_e] = T_se^-1 (T(+dt) - T(-dt)) / (2 dt).
    dt must not be tiny: mr.MatrixExp6 / MatrixLog6 treat rotation angles
    below 1e-6 as zero.
    """
    T_se = make_bot(position, thetas).get_T_se(position)
    T_fwd = _T_se_after(position, thetas, u, thetadot, dt)
    T_bwd = _T_se_after(position, thetas, u, thetadot, -dt)
    return mr.se3ToVec(mr.TransInv(T_se) @ (T_fwd - T_bwd) / (2 * dt))


@pytest.mark.parametrize(
    "position, thetas",
    [
        (Position(), HOME_THETAS),
        (chassis(0.3, 0.5, -0.2), (0.2, -0.3, 0.5, -0.8, 0.4)),
        (chassis(-2.0, -1.0, 0.7), (-1.0, 0.6, -1.2, 0.9, 2.5)),
    ],
)
@pytest.mark.parametrize(
    "u, thetadot",
    [
        ((1.0, 1.0, 1.0, 1.0), (0, 0, 0, 0, 0)),           # chassis forward
        ((-1.0, 1.0, 1.0, -1.0), (0, 0, 0, 0, 0)),         # chassis spin
        ((0, 0, 0, 0), (0.3, -0.5, 0.2, 0.7, -0.4)),       # arm only
        ((1.0, -2.0, 0.5, 3.0), (0.3, -0.5, 0.2, 0.7, -0.4)),  # all
    ],
)
def test_jacobian_matches_finite_difference(position, thetas, u, thetadot):
    u = np.array(u, dtype=float)
    thetadot = np.array(thetadot, dtype=float)
    J = make_bot(position, thetas).get_Jacobian()

    predicted = J @ np.concatenate([u, thetadot])
    measured = _finite_difference_twist(position, thetas, u, thetadot,
                                        dt=1e-4)

    assert np.allclose(predicted, measured, atol=1e-6)
