"""Tests for the two input formats of Arm: T_b0, or frame_origin and
frame_rotation (degrees)."""
import numpy as np
import pytest

from arm import Arm
from segment import Segment

SEGMENT = {"segment_type": "REVOLUTE", "T_next": np.eye(4),
           "axis": np.array([0.0, 0.0, 1.0])}
T_B0 = np.array([[0.0, -1, 0, 0.1],
                 [1, 0, 0, 0.2],
                 [0, 0, 1, 0.3],
                 [0, 0, 0, 1]])
CONFIG = {"frame_origin": {"x": 0.1, "y": 0.2, "z": 0.3},
          "frame_rotation": {"Rx": 0, "Ry": 0, "Rz": 90}}


@pytest.mark.parametrize("data", [{"T_b0": T_B0}, CONFIG],
                         ids=["matrix", "config"])
def test_both_formats_give_the_same_T_b0(data):
    arm = Arm(list_segments=[Segment(**SEGMENT)], **data)
    np.testing.assert_allclose(arm.get_T_b0(), T_B0, atol=1e-12)


def test_input_dictionary_is_not_modified():
    data = {"list_segments": [SEGMENT], **CONFIG}
    copy = dict(data)
    Arm.model_validate(data)
    assert data == copy


@pytest.mark.parametrize("data", [
    {},
    {"T_b0": T_B0, **CONFIG},
    {"frame_origin": CONFIG["frame_origin"]},
    {"frame_rotation": CONFIG["frame_rotation"]},
    {"T_b0": np.eye(3)},
], ids=["nothing", "both formats", "no rotation", "no origin", "3x3 matrix"])
def test_wrong_input_is_rejected(data):
    with pytest.raises(ValueError):
        Arm(list_segments=[SEGMENT], **data)
