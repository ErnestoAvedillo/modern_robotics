"""Tests for the mass carried by the last segment: gripper and cube.

They describe code that is written step by step. While a step is missing its
tests are SKIPPED, and they start to run by themselves once it exists:

    1. inertia.py: transform_G(G, T). G is the spatial inertia of a piece in
       its own frame {p}, and T the pose of {p} in another frame {a}. Returns
       the spatial inertia of the same piece in {a}.
    2. inertia.py: make_G(mass, com, inertia), and split_G(G), which does the
       opposite and returns mass, com, inertia.
       build_arm / build_bot: segment 5 also carries the palm and the fingers.
    3. inertia.py: cube_inertia(mass, side_length). 3x3 inertia of a solid
       cube about its centre.
       Arm.get_gravity_torques(payload_G=None): payload_G is the spatial
       inertia of the load in the end-effector frame {e}.
    4. Bot.payload_G: the load, created by build_bot from the configuration.
       Bot.get_gravity_torques(): adds it only if the gripper is closed.
"""
import importlib.util
import inspect
import json
from pathlib import Path

import modern_robotics as mr
import numpy as np
import pytest

from arm import Arm
from bot import GripperState
from build_bot import build_bot
from segment import Segment

CODE = Path(__file__).resolve().parent.parent / "code"
g = 9.81
HORIZONTAL = np.radians([170, 155, -146, 102.5, 167.5])
VERTICAL = np.radians([170, 65, -146, 102.5, 167.5])
MASS, SIDE = 0.125, 0.05            # cube of the CoppeliaSim scene
LINK_5_MASS = 0.251
GRIPPER_MASS = 0.12                 # palm 0.1 + two fingers of 0.01


def from_inertia(name):
    """Function of inertia.py, or skip the test if it does not exist yet"""
    if importlib.util.find_spec("inertia") is None:
        pytest.skip("pending: inertia.py")
    function = getattr(importlib.import_module("inertia"), name, None)
    if function is None:
        pytest.skip(f"pending: inertia.{name}")
    return function


def point_mass(mass):
    G = np.zeros((6, 6))
    G[3:, 3:] = mass * np.eye(3)
    return G


@pytest.fixture
def config():
    return json.loads((CODE / "youBot.json").read_text())


@pytest.fixture
def youbot(config):
    arm = build_bot(config, CODE).arm
    for segment, theta in zip(arm.list_segments, HORIZONTAL):
        segment.theta = float(theta)
    return arm


# --- Step 1: a G seen from another frame ----------------------------------

def test_transform_G_with_the_same_frame_changes_nothing():
    transform_G = from_inertia("transform_G")
    G = np.diag([0.1, 0.2, 0.3, 2, 2, 2.0])
    np.testing.assert_allclose(transform_G(G, np.eye(4)), G, atol=1e-12)


def test_transform_G_moves_a_point_mass():
    """2 kg at (0, 0, 0.5): m d^2 = 0.5 around x and y, 0 around z"""
    transform_G = from_inertia("transform_G")
    G = transform_G(point_mass(2.0), mr.RpToTrans(np.eye(3), [0, 0, 0.5]))
    np.testing.assert_allclose(G[:3, :3], np.diag([0.5, 0.5, 0]), atol=1e-12)
    np.testing.assert_allclose(G[3:, 3:], 2.0 * np.eye(3), atol=1e-12)
    # The centre of mass is on the positive side of z
    assert G[1, 3] == pytest.approx(2.0 * 0.5)


def test_transform_G_rotates_the_inertia():
    """After a turn of 90 degrees around z, x and y swap their inertias"""
    transform_G = from_inertia("transform_G")
    T = mr.RpToTrans(np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]),
                     np.zeros(3))
    G = transform_G(np.diag([0.1, 0.2, 0.3, 2, 2, 2.0]), T)
    np.testing.assert_allclose(np.diag(G), [0.2, 0.1, 0.3, 2, 2, 2],
                               atol=1e-12)


def test_transform_G_there_and_back():
    transform_G = from_inertia("transform_G")
    G = np.diag([0.1, 0.2, 0.3, 2, 2, 2.0])
    T = mr.MatrixExp6(mr.VecTose3([0.3, -0.5, 0.8, 0.1, 0.2, -0.4]))
    moved = transform_G(G, T)
    np.testing.assert_allclose(moved, moved.T, atol=1e-12)
    np.testing.assert_allclose(transform_G(moved, mr.TransInv(T)), G,
                               atol=1e-12)


# --- Step 2: the gripper --------------------------------------------------

COM = np.array([0.1, -0.2, 0.3])
INERTIA = np.array([[0.004, 0.0005, 0], [0.0005, 0.003, 0], [0, 0, 0.002]])


def test_make_G_is_the_G_of_a_segment():
    make_G = from_inertia("make_G")
    segment = Segment(segment_type="REVOLUTE", T_next=np.eye(4),
                      axis=np.array([0.0, 0.0, 1.0]),
                      mass=1.5, com=COM, inertia=INERTIA)
    np.testing.assert_allclose(make_G(1.5, COM, INERTIA), segment.get_G(),
                               atol=1e-12)


def test_split_G_undoes_make_G():
    make_G, split_G = from_inertia("make_G"), from_inertia("split_G")
    G = make_G(1.5, COM, INERTIA)
    copy = G.copy()
    mass, com, inertia = split_G(G)
    assert mass == pytest.approx(1.5)
    np.testing.assert_allclose(com, COM, atol=1e-12)
    np.testing.assert_allclose(inertia, INERTIA, atol=1e-12)
    np.testing.assert_array_equal(G, copy)      # the input is not modified


@pytest.fixture
def G_5(youbot):
    """G of segment 5, once it carries the gripper"""
    G = youbot.get_G_list()[4]
    if np.isclose(G[5, 5], LINK_5_MASS):
        pytest.skip("pending: segment 5 does not carry the gripper yet")
    return G


def test_segment_5_carries_the_mass_of_the_gripper(G_5):
    assert G_5[5, 5] == pytest.approx(LINK_5_MASS + GRIPPER_MASS)


def test_com_of_segment_5_with_the_gripper(G_5):
    """Height by hand, from the com of link 5, palm and fingers"""
    height = (0.251 * -0.01683 + 0.1 * 0 + 0.02 * 0.046) / 0.371
    assert G_5[1, 3] / G_5[5, 5] == pytest.approx(height, abs=1e-4)


def test_G_of_segment_5_is_symmetric_and_positive(G_5):
    np.testing.assert_allclose(G_5, G_5.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(G_5) > 0)


def test_gravity_torque_with_the_gripper(youbot, G_5):
    """The arm alone needs 7.42 N m. The gripper adds its weight at the
    distance of frame {5} from joint 2 (0.42 m), and the fingers a bit more"""
    expected = 7.417 + g * (0.1 * 0.42 + 0.02 * (0.42 + 0.046))
    assert -youbot.get_gravity_torques()[1] == pytest.approx(expected,
                                                             abs=0.01)


# --- Step 3: the cube -----------------------------------------------------

def test_cube_data_is_in_the_configuration(config):
    task = config["trajectory"]["pick_and_place"]
    if "cube_mass" not in task:
        pytest.skip("pending: cube_mass and cube_size in youBot.json")
    assert task["cube_mass"] == pytest.approx(MASS)
    assert task["cube_size"] == pytest.approx(SIDE)


def test_cube_inertia():
    """Same inertia as the cube of the CoppeliaSim scene"""
    cube_inertia = from_inertia("cube_inertia")
    np.testing.assert_allclose(cube_inertia(MASS, SIDE),
                               5.2083e-5 * np.eye(3), atol=1e-8)


@pytest.fixture
def payload():
    if "payload_G" not in inspect.signature(
            Arm.get_gravity_torques).parameters:
        pytest.skip("pending: payload_G in Arm.get_gravity_torques")
    return point_mass(MASS)


def test_payload_adds_its_weight_to_each_joint(youbot, payload):
    """Horizontal arm: weight x distance from {e} to joints 2, 3 and 4.
    The last joint of the arm is 2 mm off, hence the tolerance"""
    extra = (youbot.get_gravity_torques(payload_G=payload)
             - youbot.get_gravity_torques())
    distances = np.array([0.5076, 0.3526, 0.2176])
    np.testing.assert_allclose(extra[1:4], -MASS * g * distances, atol=0.005)
    assert extra[0] == pytest.approx(0, abs=1e-9)


def test_payload_is_not_kept_after_releasing_it(youbot, payload):
    before = youbot.get_gravity_torques()
    youbot.get_gravity_torques(payload_G=payload)
    np.testing.assert_array_equal(youbot.get_gravity_torques(), before)


def test_payload_on_a_vertical_arm(youbot, payload):
    """Everything is above the joints: the load needs almost no torque"""
    for segment, theta in zip(youbot.list_segments, VERTICAL):
        segment.theta = float(theta)
    torques = youbot.get_gravity_torques(payload_G=payload)
    assert np.all(np.abs(torques) < 0.05)


# --- Step 4: the cube counts only while the gripper is closed -------------

@pytest.fixture
def bot(config):
    bot = build_bot(config, CODE)
    for segment, theta in zip(bot.arm.list_segments, HORIZONTAL):
        segment.theta = float(theta)
    return bot


def test_build_bot_creates_the_cube(bot):
    G = bot.payload_G
    np.testing.assert_allclose(np.diag(G)[3:], [MASS] * 3)
    np.testing.assert_allclose(G[:3, :3], 5.2083e-5 * np.eye(3), atol=1e-8)


def test_cube_counts_only_with_the_gripper_closed(bot):
    empty = bot.arm.get_gravity_torques()
    loaded = bot.arm.get_gravity_torques(payload_G=bot.payload_G)
    assert loaded[1] < empty[1] - 0.5       # the cube is noticeable
    for state, expected in [(GripperState.OPEN, empty),
                            (GripperState.CLOSED, loaded),
                            (GripperState.OPEN, empty)]:
        bot.gripper = state
        np.testing.assert_allclose(bot.get_gravity_torques(), expected,
                                   atol=1e-12)


def test_gripper_closed_without_a_load(bot):
    bot.payload_G = None
    bot.gripper = GripperState.CLOSED
    np.testing.assert_allclose(bot.get_gravity_torques(),
                               bot.arm.get_gravity_torques(), atol=1e-12)


# --- The load in get_G_list and in the inverse dynamics -------------------

def test_G_list_adds_the_payload_to_the_last_segment_only(youbot, payload):
    before = youbot.get_G_list()
    loaded = youbot.get_G_list(payload_G=payload)
    np.testing.assert_array_equal(loaded[:-1], before[:-1])
    assert loaded[-1][5, 5] == pytest.approx(before[-1][5, 5] + MASS)
    # The load is at {e}, 0.0876 m from the frame of the last segment
    extra = loaded[-1] - before[-1]
    assert extra[1, 3] == pytest.approx(MASS * 0.0876)
    np.testing.assert_array_equal(youbot.get_G_list(), before)


def test_inverse_dynamics_at_rest_with_the_payload(youbot, payload):
    torques = youbot.get_inverse_dynamics(HORIZONTAL, np.zeros(5),
                                          np.zeros(5), payload_G=payload)
    expected = youbot.get_gravity_torques(payload_G=payload)
    np.testing.assert_allclose(torques, expected, atol=1e-9)


def test_forward_dynamics_with_the_payload(youbot, payload):
    """The torques that hold the arm with the load keep it still, and
    without the load they raise it"""
    tau = youbot.get_gravity_torques(payload_G=payload)
    still = youbot.get_forward_dynamics(HORIZONTAL, np.zeros(5), tau,
                                        payload_G=payload)
    np.testing.assert_allclose(still, np.zeros(5), atol=1e-9)
    empty = youbot.get_forward_dynamics(HORIZONTAL, np.zeros(5), tau)
    assert np.abs(empty).max() > 1
