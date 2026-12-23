"""Tests for the trajectory generator (capstone milestone 2).

A Move only knows its target, a 4x4 matrix T_se. The start pose is a 4x4
matrix given from outside: Move.generate_trajectory(T_start). TrajectoryGenerator(origin, moves)
starts the first move at origin (4x4) and each other move where the previous
one ended.

Move.generate_trajectory(T_start) returns a list of (T 4x4, GripperState):
    - round(duration / DELTA_TIME) + 1 points
    - first point = T_start, last point = target
    - straight-line path for the origin of {e} (CartesianTrajectory)
    - quintic time scaling: starts and stops with zero velocity

PickAndPlace builds the 8 moves of the capstone task from the cube poses
(frame {s}) and the grasp / standoff poses (frame {c}): target = T_sc @ T_ce.
"""
import numpy as np
import pytest

from bot import GripperState
from constants import DELTA_TIME
from trajectory_generator import Move, PickAndPlace, Pose, TrajectoryGenerator


def make_pose(p=(0.0, 0.0, 0.0), r=(0.0, 0.0, 0.0)) -> Pose:
    """p in metres, r = (Rx, Ry, Rz) in degrees."""
    return Pose.model_validate({
        "position": {"x": p[0], "y": p[1], "z": p[2]},
        "orientation": {"Rx": r[0], "Ry": r[1], "Rz": r[2]},
    })


ORIGIN = make_pose((0.0, 0.0, 0.5))
TARGET = make_pose((1.0, -0.5, 0.2), (0.0, 135.0, 90.0))


def make_move(target=TARGET, gripper=GripperState.OPEN,
              duration=1.0) -> Move:
    """target is a Pose; the Move receives its 4x4 matrix."""
    return Move(target=target.get_T(), gripper=gripper, duration=duration)


def run_move(origin=ORIGIN, **kwargs):
    """Trajectory of a single move that starts at origin."""
    return make_move(**kwargs).generate_trajectory(origin.get_T())


def positions(trajectory) -> np.ndarray:
    return np.array([T[:3, 3] for T, _ in trajectory])


# --------------------------------------------------------------------- Pose

def test_pose_get_T():
    T = make_pose((1, 2, 3), (0, 0, 90)).get_T()
    expected = np.array([[0, -1, 0, 1],
                         [1, 0, 0, 2],
                         [0, 0, 1, 3],
                         [0, 0, 0, 1]])
    assert np.allclose(T, expected)


def test_pose_identity():
    assert np.allclose(make_pose().get_T(), np.eye(4))


# ------------------------------------------------------- Move: point count

@pytest.mark.parametrize(
    "duration, n_points",
    [
        (1.0, 101),
        (2.0, 201),
        (0.63, 64),     # 0.63 / 0.01 is 62.999... in floating point
        (0.29, 30),     # 0.29 / 0.01 is 28.999... in floating point
        (0.625, 63),    # gripper open/close time in the capstone
        (0.01, 2),      # shortest valid move
    ],
)
def test_number_of_points(duration, n_points):
    assert len(run_move(duration=duration)) == n_points


@pytest.mark.parametrize("duration", [0.0, -1.0, 0.004])
def test_too_short_duration_raises(duration):
    with pytest.raises(ValueError):
        run_move(duration=duration)


# ------------------------------------------------------- Move: point format

def test_points_are_4x4_and_gripper_state():
    for T, gripper in run_move():
        assert T.shape == (4, 4)
        assert isinstance(gripper, GripperState)


def test_points_are_valid_SE3():
    for T, _ in run_move():
        R = T[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3))
        assert np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(T[3], [0, 0, 0, 1])


@pytest.mark.parametrize("state", [GripperState.OPEN, GripperState.CLOSED])
def test_every_point_carries_the_gripper_state(state):
    trajectory = run_move(gripper=state)
    assert all(gripper == state for _, gripper in trajectory)


def test_gripper_state_by_name():
    move = Move.model_validate({
        "target": TARGET.get_T(),
        "gripper": "CLOSED",
        "duration": 1.0,
    })
    assert move.gripper == GripperState.CLOSED


def test_move_target_is_a_matrix():
    move = make_move()
    assert isinstance(move.target, np.ndarray)
    assert np.allclose(move.target, TARGET.get_T())


def test_move_has_no_origin():
    """The start pose is an argument, not part of the move."""
    assert "origin" not in Move.model_fields


# ------------------------------------------------------ Move: the path

def test_starts_at_origin_and_ends_at_target():
    trajectory = run_move()
    assert np.allclose(trajectory[0][0], ORIGIN.get_T())
    assert np.allclose(trajectory[-1][0], TARGET.get_T())


def test_origin_moves_along_a_straight_line():
    p = positions(run_move())
    start, end = p[0], p[-1]
    direction = (end - start) / np.linalg.norm(end - start)
    offsets = p - start
    off_line = offsets - np.outer(offsets @ direction, direction)
    assert np.allclose(off_line, 0, atol=1e-9)


def test_midpoint_is_halfway():
    """Quintic scaling is symmetric: s(T/2) = 0.5."""
    trajectory = run_move(duration=1.0)
    mid = positions(trajectory)[50]
    expected = (ORIGIN.position.as_vector() + TARGET.position.as_vector()) / 2
    assert np.allclose(mid, expected)


def test_progress_is_monotonic():
    """The gripper never moves backwards along the line."""
    p = positions(run_move())
    distance_to_target = np.linalg.norm(p - p[-1], axis=1)
    assert np.all(np.diff(distance_to_target) <= 1e-12)


def test_smooth_start_and_stop():
    """Quintic: first and last steps are much smaller than the middle one."""
    p = positions(run_move())
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    middle = steps[len(steps) // 2]
    assert steps[0] < 0.01 * middle
    assert steps[-1] < 0.01 * middle


def test_steps_are_small():
    """No jumps: with 1 s for ~1.1 m, every step is below 3 cm."""
    p = positions(run_move())
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    assert steps.max() < 0.03


def test_origin_equal_to_target_stays_still():
    """Opening/closing the gripper: same pose for every point."""
    trajectory = run_move(target=ORIGIN, gripper=GripperState.CLOSED,
                          duration=0.63)
    assert len(trajectory) == 64
    for T, gripper in trajectory:
        assert np.allclose(T, ORIGIN.get_T())
        assert gripper == GripperState.CLOSED


def test_duration_matches_delta_time():
    """N points cover duration with spacing DELTA_TIME."""
    n = len(run_move(duration=1.0))
    assert np.isclose((n - 1) * DELTA_TIME, 1.0)


# ===================================================== TrajectoryGenerator


DOWN = (0.0, 135.0, 0.0)        # degrees: gripper tilted down, for a grasp
HOME = make_pose((0.2, 0.0, 0.75))
ABOVE_START = make_pose((1.0, 0.0, 0.125), DOWN)
AT_START = make_pose((1.0, 0.0, 0.025), DOWN)


def move(target, gripper, duration) -> Move:
    """target is a Pose; the Move receives its 4x4 matrix."""
    return Move(target=target.get_T(), gripper=gripper, duration=duration)


def make_generator(moves, origin=HOME) -> TrajectoryGenerator:
    return TrajectoryGenerator(origin=origin.get_T(), moves=moves)


def pick_moves():
    """Approach, descend, close, lift: 4 moves, 2 + 1 + 0.63 + 1 s."""
    O, C = GripperState.OPEN, GripperState.CLOSED
    return [
        move(ABOVE_START, O, 2.0),
        move(AT_START, O, 1.0),
        move(AT_START, C, 0.63),
        move(ABOVE_START, C, 1.0),
    ]


def test_single_move_equals_the_move_itself():
    m = move(ABOVE_START, GripperState.OPEN, 1.0)
    full = make_generator([m]).generate_trajectory()
    alone = m.generate_trajectory(HOME.get_T())
    assert len(full) == len(alone)
    for (T_a, g_a), (T_b, g_b) in zip(full, alone):
        assert np.allclose(T_a, T_b) and g_a == g_b


def test_two_moves_do_not_repeat_the_junction_point():
    m1 = move(ABOVE_START, GripperState.OPEN, 1.0)
    m2 = move(AT_START, GripperState.OPEN, 1.0)
    trajectory = make_generator([m1, m2]).generate_trajectory()
    assert len(trajectory) == 101 + 100


def test_pick_sequence_length():
    trajectory = make_generator(pick_moves()).generate_trajectory()
    assert len(trajectory) == 201 + 100 + 63 + 100


def test_pick_sequence_starts_and_ends_at_the_right_poses():
    trajectory = make_generator(pick_moves()).generate_trajectory()
    assert np.allclose(trajectory[0][0], HOME.get_T())
    assert np.allclose(trajectory[-1][0], ABOVE_START.get_T())


def test_each_move_reaches_its_target_at_the_junction():
    """Index of the last point of move i = sum of (points - 1) so far."""
    moves = pick_moves()
    trajectory = make_generator(moves).generate_trajectory()
    index = 0
    for m in moves:
        index += round(m.duration / DELTA_TIME)
        assert np.allclose(trajectory[index][0], m.target)


def test_gripper_sequence():
    """Open until the gripper starts closing, closed from then on.
    The junction point keeps the state of the move that ends there."""
    trajectory = make_generator(pick_moves()).generate_trajectory()
    states = [g for _, g in trajectory]
    first_closed = states.index(GripperState.CLOSED)
    assert first_closed == 200 + 100 + 1
    assert all(s == GripperState.OPEN for s in states[:first_closed])
    assert all(s == GripperState.CLOSED for s in states[first_closed:])


def test_gripper_stays_still_while_closing():
    trajectory = make_generator(pick_moves()).generate_trajectory()
    closing = trajectory[300:300 + 63]
    for T, _ in closing:
        assert np.allclose(T, AT_START.get_T())


def test_no_jumps_across_junctions():
    trajectory = make_generator(pick_moves()).generate_trajectory()
    p = np.array([T[:3, 3] for T, _ in trajectory])
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    assert steps.max() < 0.02


def test_generating_twice_gives_the_same_trajectory():
    generator = make_generator(pick_moves())
    first = generator.generate_trajectory()
    second = generator.generate_trajectory()
    assert len(first) == len(second)
    assert all(np.allclose(a[0], b[0]) for a, b in zip(first, second))


def test_no_moves_raises():
    with pytest.raises(ValueError):
        make_generator([]).generate_trajectory()


def test_each_move_starts_where_the_previous_one_ended():
    """The second part equals the second move run from the first target."""
    m1 = move(ABOVE_START, GripperState.OPEN, 1.0)
    m2 = move(AT_START, GripperState.CLOSED, 1.0)
    trajectory = make_generator([m1, m2]).generate_trajectory()
    expected = m2.generate_trajectory(ABOVE_START.get_T())
    for (T_a, g_a), (T_b, g_b) in zip(trajectory[101:], expected[1:]):
        assert np.allclose(T_a, T_b) and g_a == g_b


def test_origin_changes_only_the_first_move():
    """Another start pose: first point differs, later moves are the same."""
    other = make_pose((0.4, 0.1, 0.6), (0.0, 80.0, 0.0))
    a = make_generator(pick_moves()).generate_trajectory()
    b = make_generator(pick_moves(), origin=other).generate_trajectory()
    assert np.allclose(b[0][0], other.get_T())
    assert len(a) == len(b)
    assert all(np.allclose(x[0], y[0]) for x, y in zip(a[200:], b[200:]))


def test_generator_from_dict():
    """Moves as in the JSON file; Motion adds the origin."""
    data = {"origin": HOME.get_T(),
            "moves": [m.model_dump() for m in pick_moves()]}
    data["moves"][0]["gripper"] = "OPEN"
    generator = TrajectoryGenerator.model_validate(data)
    assert len(generator.generate_trajectory()) == 201 + 100 + 63 + 100


# ============================================================ PickAndPlace

# Same task as youBot.json: positions in m, angles in degrees.
PICK_AND_PLACE = {
    "cube_initial": {"position": {"x": 1, "y": 0, "z": 0.025},
                     "orientation": {"Rx": 0, "Ry": 0, "Rz": 0}},
    "cube_final": {"position": {"x": 0, "y": -1, "z": 0.025},
                   "orientation": {"Rx": 0, "Ry": 0, "Rz": -90}},
    "T_ce_grasp": {"position": {"x": 0, "y": 0, "z": -0.025},
                   "orientation": {"Rx": 0, "Ry": 135, "Rz": 0}},
    "T_ce_stand_off": {"position": {"x": 0, "y": 0, "z": 0.075},
                       "orientation": {"Rx": 0, "Ry": 135, "Rz": 0}},
    "approach_duration": 5,
    "transfer_duration": 8,
    "vertical_duration": 1.5,
    "gripper_duration": 0.63,
}


def make_pick_and_place(**changes) -> PickAndPlace:
    return PickAndPlace.model_validate({**PICK_AND_PLACE, **changes})


def expected_targets(task: PickAndPlace):
    """The 8 targets T_sc @ T_ce, in order."""
    initial, final = task.cube_initial.get_T(), task.cube_final.get_T()
    grasp, stand_off = task.T_ce_grasp.get_T(), task.T_ce_stand_off.get_T()
    return [initial @ stand_off, initial @ grasp, initial @ grasp,
            initial @ stand_off, final @ stand_off, final @ grasp,
            final @ grasp, final @ stand_off]


def test_pick_and_place_has_eight_moves():
    moves = make_pick_and_place().create_moves()
    assert len(moves) == 8
    assert all(isinstance(m, Move) for m in moves)


def test_pick_and_place_targets_are_cube_times_gripper():
    task = make_pick_and_place()
    for m, T in zip(task.create_moves(), expected_targets(task)):
        assert np.allclose(m.target, T)


def test_pick_and_place_target_positions():
    """Standoff 10 cm above the grasp; grasp at z = 0 in {s}."""
    expected = [(1, 0, 0.1), (1, 0, 0), (1, 0, 0), (1, 0, 0.1),
                (0, -1, 0.1), (0, -1, 0), (0, -1, 0), (0, -1, 0.1)]
    for m, p in zip(make_pick_and_place().create_moves(), expected):
        assert np.allclose(m.target[:3, 3], p)


def test_pick_and_place_gripper_states():
    O, C = GripperState.OPEN, GripperState.CLOSED
    states = [m.gripper for m in make_pick_and_place().create_moves()]
    assert states == [O, O, C, C, C, C, O, O]


def test_pick_and_place_durations():
    durations = [m.duration for m in make_pick_and_place().create_moves()]
    assert durations == [5, 1.5, 0.63, 1.5, 8, 1.5, 0.63, 1.5]


def test_pick_and_place_default_durations():
    data = {k: v for k, v in PICK_AND_PLACE.items()
            if not k.endswith("_duration")}
    task = PickAndPlace.model_validate(data)
    assert (task.approach_duration, task.transfer_duration,
            task.vertical_duration, task.gripper_duration) == (5, 8, 1.5, 0.63)


def test_pick_and_place_gripper_does_not_move_while_closing_or_opening():
    moves = make_pick_and_place().create_moves()
    assert np.allclose(moves[2].target, moves[1].target)
    assert np.allclose(moves[6].target, moves[5].target)


def test_pick_and_place_orientation_follows_the_final_cube():
    """Cube rotated -90 deg about z: the gripper is rotated the same way."""
    moves = make_pick_and_place().create_moves()
    Rz = make_pose(r=(0, 0, -90)).get_T()[:3, :3]
    assert np.allclose(moves[5].target[:3, :3], Rz @ moves[1].target[:3, :3])


def test_pick_and_place_full_trajectory_length():
    """Sum of round(duration / dt) over the 8 moves, plus the first point."""
    moves = make_pick_and_place().create_moves()
    trajectory = make_generator(moves).generate_trajectory()
    assert len(trajectory) == 500 + 150 + 63 + 150 + 800 + 150 + 63 + 150 + 1


def test_pick_and_place_gripper_still_for_at_least_63_rows():
    """Capstone requirement: the gripper is still while it opens or closes."""
    moves = make_pick_and_place().create_moves()
    trajectory = make_generator(moves).generate_trajectory()
    still = [T for T, g in trajectory if np.allclose(T, moves[2].target)]
    assert len(still) >= 63


def test_pick_and_place_trajectory_ends_at_final_standoff():
    task = make_pick_and_place()
    trajectory = make_generator(task.create_moves()).generate_trajectory()
    assert np.allclose(trajectory[-1][0], expected_targets(task)[-1])
    assert trajectory[-1][1] == GripperState.OPEN
