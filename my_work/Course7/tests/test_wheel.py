"""Tests for Wheel and for the two input formats of BasePlatform: a list of
wheels (SI units), or the dimensions of a mecanum platform (speed in rpm)."""
import numpy as np
import pytest

from base_platform import BasePlatform, Wheel

SIZE = {"wheel_diameter": 0.1, "platform_length": 0.456,
        "platform_width": 0.316}
COMMON = {"platform_height": 0.084, "position": {}}


def omni_wheels(distance=0.2, radius=0.05):
    """Three omniwheels at 120 degrees, each driving along the circle."""
    return [Wheel(x=distance * np.cos(a), y=distance * np.sin(a),
                  beta=a + np.pi / 2, radius=radius)
            for a in np.radians([0, 120, 240])]


# --- Wheel ---------------------------------------------------------------

def test_mecanum_row():
    wheel = Wheel(x=0.228, y=0.158, radius=0.05, gamma=-np.pi / 4)
    np.testing.assert_allclose(wheel.get_H_row(), [-7.72, 20, -20])


def test_speed_is_clipped():
    wheel = Wheel(x=0, y=0, radius=0.05, max_speed=10)
    wheel.set_speed(25)
    assert wheel.speed == 10
    wheel.set_speed(-25)
    assert wheel.speed == -10


def test_angle_advances_with_the_speed():
    wheel = Wheel(x=0, y=0, radius=0.05, delta_time=0.01)
    wheel.set_speed(3)
    for _ in range(100):
        wheel.update_angle()
    assert np.isclose(wheel.angle, 3)


# --- BasePlatform --------------------------------------------------------

def test_dimensions_give_the_formula_of_the_book():
    platform = BasePlatform(**SIZE, **COMMON)
    r = 0.05
    a = 1 / (0.456 / 2 + 0.316 / 2)
    expected = r / 4 * np.array([[-a, a, a, -a],
                                 [1, 1, 1, 1],
                                 [-1, 1, -1, 1]])
    np.testing.assert_allclose(platform.get_F(), expected, atol=1e-12)


def test_three_omniwheels_turning_together_only_rotate():
    platform = BasePlatform(wheels=omni_wheels(), **COMMON)
    twist = platform.get_F() @ np.ones(3)
    np.testing.assert_allclose(twist, [0.05 / 0.2, 0, 0], atol=1e-12)
    assert platform.get_F6().shape == (6, 3)


def test_each_wheel_has_its_own_limit():
    wheels = omni_wheels()
    wheels[1].max_speed = 2
    platform = BasePlatform(wheels=wheels, **COMMON)
    platform.set_wheel_velocity([5, 5, 5])
    np.testing.assert_allclose(platform.wheel_velocity, [5, 2, 5])


def test_wrong_number_of_wheel_speeds_is_rejected():
    platform = BasePlatform(**SIZE, **COMMON)
    with pytest.raises(ValueError):
        platform.set_wheel_velocity([1, 2, 3])


@pytest.mark.parametrize("data", [
    {},
    {**SIZE, "wheels": omni_wheels()},
    {"wheel_diameter": 0.1, "platform_length": 0.456},
    {**SIZE, "max_wheel_speed": "100"},
], ids=["nothing", "both formats", "no width", "text speed"])
def test_wrong_input_is_rejected(data):
    with pytest.raises(ValueError):
        BasePlatform(**data, **COMMON)
