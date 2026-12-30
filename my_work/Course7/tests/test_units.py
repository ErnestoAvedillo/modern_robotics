"""Tests for the unit conversion done by the pydantic validators.

Input (JSON or constructor)        Stored (used by every method)
    angles in degrees          ->      radians
    joint / wheel speed in rpm ->      rad/s
    prismatic joints: m, m/s   ->      unchanged
Default values and later assignments are not converted.
"""
import numpy as np
import pytest

from base_platform import BasePlatform, Position
from segment import Rotation, Segment

RPM = 2 * np.pi / 60     # 1 rpm in rad/s


def segment(segment_type="REVOLUTE", **kwargs) -> Segment:
    return Segment(p_next={"x": 0, "y": 0, "z": 0.1},
                   r_next={"Rx": 0, "Ry": 0, "Rz": 0},
                   segment_type=segment_type,
                   axis_actuation="Z",
                   motion_sign="POSITIVE",
                   **kwargs)


def platform(**kwargs) -> BasePlatform:
    return BasePlatform(wheel_diameter=0.095, platform_length=0.47,
                        platform_width=0.3, platform_height=0.0963,
                        position={"theta": 0, "x": 0, "y": 0}, **kwargs)


# ------------------------------------------------------------------ Rotation

@pytest.mark.parametrize("degrees, radians",
                         [(0, 0.0), (90, np.pi / 2), (-90, -np.pi / 2),
                          (135, 3 * np.pi / 4), (180, np.pi)])
def test_rotation_angles_are_read_in_degrees(degrees, radians):
    r = Rotation(Rx=degrees, Ry=degrees, Rz=degrees)
    assert np.allclose([r.Rx, r.Ry, r.Rz], radians)


def test_rotation_matrix_uses_degrees_input():
    """Wiki initial reference: Ry = 90 deg gives [[0,0,1],[0,1,0],[-1,0,0]]."""
    R = Rotation(Rx=0, Ry=90, Rz=0).as_matrix()
    assert np.allclose(R, [[0, 0, 1], [0, 1, 0], [-1, 0, 0]])


def test_rotation_rejects_text():
    with pytest.raises(ValueError):
        Rotation(Rx="90", Ry=0, Rz=0)


# ------------------------------------------------------------------ Position

def test_position_theta_is_read_in_degrees():
    p = Position(theta=30, x=-0.5, y=0.2)
    assert np.isclose(p.theta, np.pi / 6)
    assert (p.x, p.y) == (-0.5, 0.2)


def test_position_set_is_not_converted():
    """Odometry stores radians with set(): no second conversion."""
    p = Position()
    p.set(np.array([1.0, 2.0, 3.0]))
    assert np.allclose(p.as_vector(), [1.0, 2.0, 3.0])


# ------------------------------------------------------------ BasePlatform

def test_max_wheel_speed_is_read_in_rpm():
    assert np.isclose(platform(max_wheel_speed=60).wheels[0].max_speed,
                      2 * np.pi)


def test_max_wheel_speed_default_is_not_converted():
    assert platform().wheels[0].max_speed == 10


# ----------------------------------------------------- Segment: revolute

def test_revolute_theta_and_limits_are_read_in_degrees():
    s = segment(theta=-90, min_theta=-102, max_theta=102)
    assert np.isclose(s.theta, -np.pi / 2)
    assert np.isclose(s.min_theta, np.radians(-102))
    assert np.isclose(s.max_theta, np.radians(102))


def test_revolute_max_theta_dot_is_read_in_rpm():
    s = segment(max_theta_dot=95.5)
    assert np.isclose(s.max_theta_dot, 95.5 * RPM)
    assert np.isclose(s.max_theta_dot, 10.0, atol=1e-3)


def test_revolute_defaults_are_not_converted():
    s = segment()
    assert s.theta == 0
    assert s.max_theta_dot == 10
    assert s.min_theta == -np.inf and s.max_theta == np.inf


def test_r_next_is_read_in_degrees():
    s = Segment(p_next={"x": 0, "y": 0, "z": 0},
                r_next={"Rx": 0, "Ry": 0, "Rz": 90},
                segment_type="REVOLUTE", axis_actuation="Z",
                motion_sign="POSITIVE")
    assert np.allclose(s.get_T_next()[:3, :3],
                       [[0, -1, 0], [1, 0, 0], [0, 0, 1]])


def test_theta_updates_stay_in_radians():
    """update_theta adds rad; it must not go through the validator."""
    s = segment(theta=90)
    s.set_theta_dot(1.0)
    s.update_theta()
    assert np.isclose(s.theta, np.pi / 2 + 1.0 * s.delta_time)


def test_limit_check_uses_converted_limits():
    """At 89 deg with a 90 deg limit, 1 rad/s for 0.01 s stays inside,
    but 10 rad/s does not."""
    s = segment(theta=89, min_theta=-90, max_theta=90)
    assert not s.check_theta_limits(1.0)
    assert s.check_theta_limits(10.0)


# ---------------------------------------------------- Segment: prismatic

def test_prismatic_values_are_not_converted():
    s = segment("PRISMATIC", theta=0.05, min_theta=-0.1, max_theta=0.1,
                max_theta_dot=0.5)
    assert (s.theta, s.min_theta, s.max_theta, s.max_theta_dot) == \
        (0.05, -0.1, 0.1, 0.5)


# ------------------------------------------------------ invalid input

@pytest.mark.parametrize("field", ["theta", "min_theta", "max_theta",
                                   "max_theta_dot"])
def test_text_values_are_rejected(field):
    with pytest.raises(ValueError):
        segment(**{field: "90"})


def test_wrong_segment_type_gives_a_validation_error():
    """Not a KeyError from the theta validator."""
    with pytest.raises(ValueError, match="segment_type"):
        segment("SPHERICAL", theta=10, max_theta=20)
