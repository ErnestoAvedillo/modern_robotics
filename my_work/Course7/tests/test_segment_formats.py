"""Tests for the two input formats of Segment.

    - Matrix format (URDF): T_next and axis, in SI units, never converted.
    - Configuration format (JSON): p_next, r_next, axis_actuation and
      motion_sign, with degrees and rpm for revolute joints.
"""
import numpy as np
import pytest

from segment import Segment, SegmentType

MATRIX = {"T_next": np.eye(4), "axis": np.array([0.0, 0.0, -1.0])}
CONFIG = {"p_next": {"x": 0.1, "y": 0.2, "z": 0.3},
          "r_next": {"Rx": 0, "Ry": 0, "Rz": 90},
          "axis_actuation": "Y",
          "motion_sign": "NEGATIVE"}


def without(data, key):
    return {k: v for k, v in data.items() if k != key}


# --- Matrix format -------------------------------------------------------

def test_matrix_format_is_not_converted():
    """URDF values are already in rad and rad/s."""
    s = Segment(segment_type="REVOLUTE", **MATRIX, theta=1.0,
                min_theta=-2.0, max_theta=5.9, max_theta_dot=1.57)
    assert (s.theta, s.min_theta, s.max_theta) == (1.0, -2.0, 5.9)
    assert s.max_theta_dot == 1.57


def test_matrix_format_keeps_geometry():
    s = Segment(segment_type="REVOLUTE", **MATRIX)
    np.testing.assert_allclose(s.get_T_next(), np.eye(4))
    np.testing.assert_allclose(s.get_screw_array(), [0, 0, -1, 0, 0, 0])


def test_matrix_format_accepts_a_tilted_axis():
    """An axis that axis_actuation and motion_sign cannot describe."""
    axis = np.array([0.6, 0.0, 0.8])
    s = Segment(segment_type="PRISMATIC", T_next=np.eye(4), axis=axis)
    np.testing.assert_allclose(s.get_screw_array(), [0, 0, 0, 0.6, 0, 0.8])


# --- Configuration format ------------------------------------------------

def test_config_format_builds_T_next_and_axis():
    s = Segment(segment_type="REVOLUTE", **CONFIG)
    expected = [[0, -1, 0, 0.1],
                [1, 0, 0, 0.2],
                [0, 0, 1, 0.3],
                [0, 0, 0, 1]]
    np.testing.assert_allclose(s.T_next, expected, atol=1e-12)
    np.testing.assert_allclose(s.axis, [0, -1, 0])


@pytest.mark.parametrize("segment_type",
                         ["REVOLUTE", "revolute", SegmentType.REVOLUTE])
def test_config_format_converts_revolute_values_once(segment_type):
    s = Segment(segment_type=segment_type, **CONFIG, theta=90,
                min_theta=-90, max_theta=180, max_theta_dot=60)
    np.testing.assert_allclose(
        [s.theta, s.min_theta, s.max_theta, s.max_theta_dot],
        [np.pi / 2, -np.pi / 2, np.pi, 2 * np.pi])


def test_config_format_does_not_convert_prismatic_values():
    s = Segment(segment_type="PRISMATIC", **CONFIG, theta=0.1,
                max_theta=0.5, max_theta_dot=2)
    assert (s.theta, s.max_theta, s.max_theta_dot) == (0.1, 0.5, 2)


def test_input_dictionary_is_not_modified():
    data = {"segment_type": "REVOLUTE", **CONFIG, "theta": 90}
    copy = dict(data)
    Segment.model_validate(data)
    assert data == copy


# --- Wrong input ---------------------------------------------------------

@pytest.mark.parametrize("data", [
    {},
    {**MATRIX, **CONFIG},
    {"T_next": np.eye(4), "axis_actuation": "Z", "motion_sign": "POSITIVE"},
    without(MATRIX, "axis"),
    without(MATRIX, "T_next"),
    *[without(CONFIG, key) for key in CONFIG],
    {**MATRIX, "T_next": np.eye(3)},
    {**MATRIX, "theta": "10"},
], ids=["nothing", "both formats", "mixed", "no axis", "no T_next",
        *[f"no {key}" for key in CONFIG], "3x3 matrix", "text theta"])
def test_wrong_input_is_rejected(data):
    with pytest.raises(ValueError):
        Segment(segment_type="REVOLUTE", **data)
