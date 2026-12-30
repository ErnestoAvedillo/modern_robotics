"""Tests for Segment: fixed transform to the next frame and local screw axis.

Convention under test (see Segment docstring):
    - Frame {i} sits on joint i's axis, so a revolute screw axis in {i} is
      (omega, 0) and a prismatic one is (0, v).
    - get_T_next is the home-configuration transform T_{i,i+1}; theta must not
      affect it.
"""
import numpy as np
import pytest

from segment import (Axis, MotionSign, Rotation, Segment, SegmentType,
                     Vector)

NO_ROTATION = Rotation(Rx=0, Ry=0, Rz=0)


def make_segment(p=(0.0, 0.0, 0.0),
                 rotation=NO_ROTATION,
                 theta=0.0,
                 segment_type=SegmentType.REVOLUTE,
                 axis=Axis.Z,
                 sign=MotionSign.POSITIVE) -> Segment:
    return Segment(p_next=Vector(x=p[0], y=p[1], z=p[2]),
                   r_next=rotation,
                   theta=theta,
                   segment_type=segment_type,
                   axis_actuation=axis,
                   motion_sign=sign)


# ---------------------------------------------------------------- get_T_next

def test_T_next_pure_translation():
    T = make_segment(p=(1, 2, 3)).get_T_next()
    expected = np.array([[1, 0, 0, 1],
                         [0, 1, 0, 2],
                         [0, 0, 1, 3],
                         [0, 0, 0, 1]])
    assert np.allclose(T, expected)


def test_T_next_with_rotation_about_z():
    seg = make_segment(p=(1, 0, 0), rotation=Rotation(Rx=0, Ry=0, Rz=90))
    expected = np.array([[0, -1, 0, 1],
                         [1, 0, 0, 0],
                         [0, 0, 1, 0],
                         [0, 0, 0, 1]])
    assert np.allclose(seg.get_T_next(), expected)


def test_T_next_does_not_depend_on_theta():
    at_home = make_segment(p=(0.1, 0.2, 0.3), theta=0.0).get_T_next()
    rotated = make_segment(p=(0.1, 0.2, 0.3), theta=1.2).get_T_next()
    assert np.allclose(at_home, rotated)


# ----------------------------------------------------------- get_screw_array

@pytest.mark.parametrize(
    "segment_type, axis, sign, expected",
    [
        (SegmentType.REVOLUTE, Axis.X, MotionSign.POSITIVE, [1, 0, 0, 0, 0, 0]),
        (SegmentType.REVOLUTE, Axis.Y, MotionSign.NEGATIVE, [0, -1, 0, 0, 0, 0]),
        (SegmentType.REVOLUTE, Axis.Z, MotionSign.POSITIVE, [0, 0, 1, 0, 0, 0]),
        (SegmentType.PRISMATIC, Axis.X, MotionSign.POSITIVE, [0, 0, 0, 1, 0, 0]),
        (SegmentType.PRISMATIC, Axis.Y, MotionSign.POSITIVE, [0, 0, 0, 0, 1, 0]),
        (SegmentType.PRISMATIC, Axis.Z, MotionSign.NEGATIVE, [0, 0, 0, 0, 0, -1]),
    ],
)
def test_screw_axis_in_local_frame(segment_type, axis, sign, expected):
    seg = make_segment(p=(0.3, -0.2, 0.5), segment_type=segment_type,
                       axis=axis, sign=sign)
    assert np.allclose(seg.get_screw_array(), expected)


def test_screw_axis_ignores_p_next():
    """The offset to the next frame belongs to get_T_next, not to S."""
    near = make_segment(p=(0, 0, 0)).get_screw_array()
    far = make_segment(p=(1, 2, 3)).get_screw_array()
    assert np.allclose(near, far)


def test_revolute_screw_axis_has_zero_pitch():
    S = make_segment(p=(0, 0, 0.147), axis=Axis.Z).get_screw_array()
    omega, v = S[:3], S[3:]
    assert np.isclose(omega @ v, 0.0)


def test_screw_axis_is_stateless():
    seg = make_segment(axis=Axis.Y, sign=MotionSign.NEGATIVE)
    assert np.allclose(seg.get_screw_array(), seg.get_screw_array())
