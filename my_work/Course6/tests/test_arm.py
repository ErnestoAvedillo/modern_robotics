"""Tests for Arm: home configuration M_0e, body screw axes Blist and
forward kinematics T_0e (capstone, youBot 5R arm).

Reference values (capstone statement):
    M_0e  = translation (0.033, 0, 0.6546), no rotation
    T_b0  = translation (0.1662, 0, 0.0026), no rotation
    Blist = columns B1..B5 below

All Arm results are referred to the arm base frame {0}; T_b0 is applied
outside Arm.
"""
import modern_robotics as mr
import numpy as np
import pytest

from arm import Arm
from segment import (Axis, MotionSign, Rotation, Segment, SegmentType,
                     Vector)

NO_ROTATION = Rotation(Rx=0, Ry=0, Rz=0)
P = MotionSign.POSITIVE
N = MotionSign.NEGATIVE

M_0E_REF = np.array([[1, 0, 0, 0.033],
                     [0, 1, 0, 0],
                     [0, 0, 1, 0.6546],
                     [0, 0, 0, 1]])

BLIST_REF = np.array([[0, 0, 1, 0, 0.033, 0],
                      [0, -1, 0, -0.5076, 0, 0],
                      [0, -1, 0, -0.3526, 0, 0],
                      [0, -1, 0, -0.2176, 0, 0],
                      [0, 0, 1, 0, 0, 0]]).T

T_B0_OFFSET = (0.1662, 0, 0.0026)


def revolute(p, axis, sign=P, theta=0.0) -> Segment:
    """theta is given in rad (as all expected values in these tests) and
    passed to Segment in degrees, its input unit."""
    return Segment(p_next=Vector(x=p[0], y=p[1], z=p[2]),
                   r_next=NO_ROTATION,
                   theta=np.degrees(theta),
                   segment_type=SegmentType.REVOLUTE,
                   axis_actuation=axis,
                   motion_sign=sign)


def make_arm(segments, origin=(0, 0, 0)) -> Arm:
    return Arm(list_segments=segments,
               frame_origin=Vector(x=origin[0], y=origin[1], z=origin[2]),
               frame_rotation=NO_ROTATION)


def make_youbot(thetas=(0, 0, 0, 0, 0)) -> Arm:
    """youBot arm. J5 is placed between J4 and {e} (not on {e}) so a bug that
    returns T_05 instead of M_0e is caught."""
    t1, t2, t3, t4, t5 = thetas
    segments = [
        revolute((0.033, 0, 0.147), Axis.Z, P, t1),   # J1 -> J2
        revolute((0, 0, 0.155), Axis.Y, N, t2),       # J2 -> J3
        revolute((0, 0, 0.135), Axis.Y, N, t3),       # J3 -> J4
        revolute((0, 0, 0.1), Axis.Y, N, t4),         # J4 -> J5
        revolute((0, 0, 0.1176), Axis.Z, P, t5),      # J5 -> {e}
    ]
    return make_arm(segments, origin=T_B0_OFFSET)


# ------------------------------------------------- two-joint planar example

def make_two_link() -> Arm:
    """Two revolute-z joints, 1 m apart, end effector 1 m past J2."""
    return make_arm([revolute((1, 0, 0), Axis.Z),
                     revolute((1, 0, 0), Axis.Z)])


def test_two_link_M():
    expected = mr.RpToTrans(np.eye(3), [2, 0, 0])
    assert np.allclose(make_two_link().get_M(), expected)


def test_two_link_Blist():
    # J1 axis is 2 m from {e}, J2 axis is 1 m from {e}
    expected = np.array([[0, 0, 1, 0, 2, 0],
                         [0, 0, 1, 0, 1, 0]]).T
    assert np.allclose(make_two_link().get_Blist()[0], expected)


# ------------------------------------------------------------ get_T_0i_list

def test_T_0i_list_starts_at_identity_and_has_one_frame_per_joint():
    T_list, M = make_youbot().get_T_0i_list()
    assert len(T_list) == 5
    assert np.allclose(T_list[0], np.eye(4))
    assert np.allclose(M, M_0E_REF)


# ------------------------------------------------------ youBot vs reference

def test_youbot_M():
    assert np.allclose(make_youbot().get_M(), M_0E_REF)


def test_youbot_Blist_shape():
    assert make_youbot().get_Blist()[0].shape == (6, 5)


def test_youbot_Blist():
    assert np.allclose(make_youbot().get_Blist()[0], BLIST_REF)


def test_youbot_T_b0():
    expected = mr.RpToTrans(np.eye(3), T_B0_OFFSET)
    assert np.allclose(make_youbot().get_T_b0(), expected)


def test_M_does_not_include_T_b0():
    """Arm works in {0}: moving the arm on the chassis must not change M."""
    at_origin = make_youbot()
    at_origin.frame_origin = Vector(x=0, y=0, z=0)
    assert np.allclose(at_origin.get_M(), make_youbot().get_M())


# ------------------------------------------------------- forward kinematics

def test_thetalist_comes_from_segments():
    thetas = (0.1, -0.4, 0.7, 0.2, -1.0)
    assert np.allclose(make_youbot(thetas).get_thetalist(), thetas)


def test_T_0e_at_home_is_M():
    assert np.allclose(make_youbot().get_T_0e(), M_0E_REF)


@pytest.mark.parametrize(
    "thetas",
    [
        (0.1, -0.4, 0.7, 0.2, -1.0),
        (0.0, 0.0, 0.2, -1.6, 0.0),
        (np.pi, 0.5, -0.5, 0.3, 1.5),
    ],
)
def test_T_0e_matches_reference_FK(thetas):
    expected = mr.FKinBody(M_0E_REF, BLIST_REF, list(thetas))
    assert np.allclose(make_youbot(thetas).get_T_0e(), expected)


def test_J1_quarter_turn_moves_gripper_to_y():
    """Independent of mr: rotating J1 by +90 deg about z takes the gripper
    from x = 0.033 to y = 0.033, same height."""
    T = make_youbot((np.pi / 2, 0, 0, 0, 0)).get_T_0e()
    assert np.allclose(T[:3, 3], [0, 0.033, 0.6546])
