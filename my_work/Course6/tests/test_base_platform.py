"""Odometry tests for BasePlatform (capstone milestone 1).

Each case drives the youBot chassis for 1 s (100 steps of 0.01 s) with
constant wheel speeds and checks the final chassis configuration (theta, x, y)
against the expected values from the capstone statement.
"""
import numpy as np
import pytest

from base_platform import BasePlatform, Position

# youBot chassis data (capstone statement)
WHEEL_DIAMETER = 0.095   # r = 0.0475 m
PLATFORM_LENGTH = 0.47   # 2*l
PLATFORM_WIDTH = 0.3     # 2*w
PLATFORM_HEIGHT = 0.0963

DELTA_TIME = 0.01
N_STEPS = 100            # 1 second


def make_platform() -> BasePlatform:
    return BasePlatform(
        wheel_diameter=WHEEL_DIAMETER,
        platform_length=PLATFORM_LENGTH,
        platform_width=PLATFORM_WIDTH,
        platform_height=PLATFORM_HEIGHT,
        position=Position(),
        delta_position=Position(),
        velocity=Position(),
        delta_time=DELTA_TIME,
    )


@pytest.mark.parametrize(
    "wheel_velocity, expected",
    [
        ((10, 10, 10, 10), (0.0, 0.475, 0.0)),      # forward along x
        ((-10, 10, -10, 10), (0.0, 0.0, 0.475)),    # sideways along y
        ((-10, 10, 10, -10), (1.234, 0.0, 0.0)),    # spin counterclockwise
    ],
    ids=["forward_x", "sideways_y", "spin_ccw"],
)
def test_odometry_one_second(wheel_velocity, expected):
    platform = make_platform()

    for _ in range(N_STEPS):
        platform.step(np.array(wheel_velocity, dtype=float))

    np.testing.assert_allclose(platform.position.as_vector(), expected, atol=1e-3)
    # wheels turned at constant speed for 1 s -> angle = speed * 1 s
    np.testing.assert_allclose(platform.wheel_angle, wheel_velocity, atol=1e-9)
