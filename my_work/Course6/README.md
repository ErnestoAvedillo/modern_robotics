# Course 6 — Capstone: KUKA youBot pick-and-place

Simulation of the KUKA youBot mobile manipulator (an omnidirectional platform
with 4 mecanum wheels plus a 5-joint arm) picking up a cube and placing it
somewhere else.

The program:

1. Reads the robot description and the task from a JSON file.
2. Builds the 8 pick-and-place segments automatically from the cube poses
   and the grasp/standoff poses, and generates the reference trajectory of
   the gripper.
3. Tracks that trajectory with a feedforward + PI controller, respecting the
   maximum speeds and the joint limits.
4. Writes a CSV with the robot configuration at every step, to replay it in
   CoppeliaSim (Scene 6), and plots the tracking error and the 3D path of the
   gripper (desired vs. actual).

The robot is **modular**: the geometry of the arm and the platform is
described in the JSON file, not in the code.

---

## Installation

Requirements: **Python ≥ 3.13** and the packages below. The project is
managed with [uv](https://docs.astral.sh/uv/), which also installs the right
Python version if it is missing.

| Package | Use |
|---|---|
| `numpy` | Matrices and vectors |
| `modern-robotics` | Library of the *Modern Robotics* book (`MatrixLog6`, `Adjoint`, `CartesianTrajectory`, …) |
| `pydantic` | Loading and validating the JSON configuration |
| `matplotlib` | Error and trajectory plots |
| `pytest` | Tests only (development dependency) |

**1. Install uv** (once per machine):

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or, with an existing Python
pip install uv
```

**2. Create the environment and install the dependencies**, from the project
root:

```bash
uv sync
```

This creates a `.venv` folder with Python 3.13 (pinned in `.python-version`)
and installs the exact versions listed in `uv.lock`. There is no need to
activate the environment: `uv run` uses it automatically.

**Without uv**, a standard virtual environment also works:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy modern-robotics pydantic matplotlib pytest
python main.py -c youBot.json -o scene6.csv
```

---

## Running

From the folder that contains `main.py`:

```bash
# Simulate and open the plots in windows
uv run python main.py -c youBot.json -o scene6.csv

# Save the plots with a prefix
uv run python main.py -c youBot.json -o scene6.csv -p best
```

| Argument | Description |
|---|---|
| `-c`, `--config` | JSON file with the robot, the gains and the task |
| `-o`, `--output` | Output CSV for Scene 6 (overwritten if it exists) |
| `-p`, `--plot` | Optional. Prefix for the plot images: `<prefix>_error.png` and `<prefix>_trajectory.png`. Without it, the plots open in windows |

When it finishes, it prints the final error and shows or saves the two plots.

**Viewing the result in CoppeliaSim:** open Scene 6 (*CSV Mobile Manipulation
youBot*), load the generated CSV and press *play*.

---

## Execution flow

```
youBot.json
   │
   ▼
main.py ──► Motion(config)
              ├─ Bot (BasePlatform + Arm made of Segments)
              ├─ PickAndPlace(cube poses, T_ce_grasp, T_ce_standoff).create_moves()
              │     → 8 Moves (target T_se, duration, gripper)
              └─ TrajectoryGenerator(origin = initial_reference, moves)
   │
   ▼
Motion.run()
   ├─ generate_trajectory()  → list of (desired T_se 4×4, gripper state)
   └─ for each pair of consecutive points (X_d, X_d,next):
        1. X        = actual gripper pose               (Bot.get_T_se)
        2. V, X_err = feedforward + PI control           (Motion.feedback_control)
        3. speeds   = pinv(J_e) · V                      (4 wheels + 5 joints)
        4. if any joint would leave its limits:
              zero its column in J_e and recompute speeds
        5. Bot.step(speeds)                              (one step, Δt = 0.01 s)
        6. store the configuration (13 values), X_err and the
           actual / desired gripper positions
   │
   ▼
main.py ──► CSV (Scene 6) + X_err plot + 3D trajectory plot
```

---

## Configuration file (JSON)

```jsonc
{
  "bot": {
    "platform": {
      "position": {"theta": -30, "x": -0.5, "y": 0},  // initial chassis pose (deg, m)
      "wheel_diameter": 0.095,
      "platform_length": 0.47,                    // 2·l
      "platform_width": 0.3,                      // 2·w
      "platform_height": 0.0963,                  // z of frame {b}
      "max_wheel_speed": 100                      // rpm
    },
    "arm": {
      "frame_origin":   {"x": 0.1662, "y": 0, "z": 0.0026},  // {0} seen from {b}
      "frame_rotation": {"Rx": 0, "Ry": 0, "Rz": 0},         // deg
      "list_segments": [
        {
          "p_next": {"x": 0.033, "y": 0, "z": 0.147},  // position of {i+1} in {i}
          "r_next": {"Rx": 0, "Ry": 0, "Rz": 0},        // orientation of {i+1} in {i} (deg)
          "segment_type": "REVOLUTE",                   // REVOLUTE | PRISMATIC
          "axis_actuation": "Z",                        // X | Y | Z
          "motion_sign": "POSITIVE",                    // POSITIVE | NEGATIVE
          "theta": 0,                                   // initial angle, deg (optional, 0)
          "max_theta_dot": 100,                         // rpm (optional)
          "min_theta": -170, "max_theta": 170           // limits, deg (optional, ±∞)
        }
        // ... one object per joint
      ]
    },
    "gripper": "OPEN"                                   // OPEN | CLOSED
  },
  "Kp": 8.0,                                            // proportional gain
  "Ki": 0.0,                                            // integral gain
  "trajectory": {
    "initial_reference": {                              // optional: first point of the reference
      "position":    {"x": 0, "y": 0, "z": 0.5},
      "orientation": {"Rx": 0, "Ry": 90, "Rz": 0}
    },
    "pick_and_place": {
      "cube_initial": {                                 // T_sc,initial (world frame {s})
        "position":    {"x": 1, "y": 0, "z": 0.025},
        "orientation": {"Rx": 0, "Ry": 0, "Rz": 0}
      },
      "cube_final": {                                   // T_sc,final (world frame {s})
        "position":    {"x": 0, "y": -1, "z": 0.025},
        "orientation": {"Rx": 0, "Ry": 0, "Rz": -90}
      },
      "T_ce_grasp": {                                   // gripper in the CUBE frame {c}
        "position":    {"x": 0, "y": 0, "z": -0.025},
        "orientation": {"Rx": 0, "Ry": 135, "Rz": 0}
      },
      "T_ce_stand_off": {                               // gripper in the CUBE frame {c}
        "position":    {"x": 0, "y": 0, "z": 0.075},
        "orientation": {"Rx": 0, "Ry": 135, "Rz": 0}
      },
      "approach_duration": 5,                           // s (optional, 5)
      "transfer_duration": 8,                           // s (optional, 8)
      "vertical_duration": 1.5,                         // s (optional, 1.5)
      "gripper_duration": 0.63                          // s (optional, 0.63)
    }
  }
}
```

Notes:

- **Units in the JSON:** lengths in metres, times in seconds, **angles in
  degrees** and **revolute joint / wheel speeds in rpm**. The validators
  convert them to radians and rad/s when the file is loaded, so everything
  inside the code is in SI units (rad, rad/s). Prismatic joints are not
  converted (m, m/s). Default values and values assigned after loading are not
  converted either: they are already in rad and rad/s.
- **Comments:** JSON has no comments. Keys such as `"_comment"` are ignored by
  the models, so they can be used as notes.
- **Orientations:** angles Rx, Ry, Rz with `R = Rz · Ry · Rx`. With
  Rx = Ry = Rz = 0 the gripper points up; `Ry = 135` tilts it 45° past the
  horizontal, pointing forward and down.
- **Cube and gripper poses:** `cube_initial` and `cube_final` are given in the
  world frame {s}. `T_ce_grasp` and `T_ce_stand_off` are given in the **cube
  frame** {c}, so the same two poses are reused for picking and placing:
  `T_se = T_sc · T_ce`.
- **`initial_reference`:** first point of the reference trajectory. The
  capstone asks for a reference that differs from the actual gripper pose
  (at least 30° and 0.2 m) to show that the controller removes the initial
  error. If it is omitted, the reference starts at the actual gripper pose.
- **Gripper:** the open/close segments last `gripper_duration` (0.63 s, the
  time the gripper takes in CoppeliaSim), so the gripper stays still for at
  least 63 rows.
- **Initial arm pose:** with all joints at 0 the arm is straight and at a
  singularity (the gripper cannot move down). Start with the arm bent, for
  example J3 = −11.5° and J4 = −90°.
- **Δt** is not set in the JSON: it is `DELTA_TIME` in `constants.py`.

---

## Conventions

- **Frames:** {s} world, {b} chassis, {0} arm base, {i} joint i, {e} gripper.
  A matrix `T_ab` gives the pose of {b} seen from {a}.
- **Gripper pose:** `T_se = T_sb(φ, x, y) · T_b0 · T_0e(θ)`.
- **Each segment** goes from joint i to joint i+1 (or to the gripper, for the
  last one). Its local axis is `(ω, 0)` for a revolute joint or `(0, v)` for a
  prismatic one, with sign `motion_sign`.
- **Axes in the gripper frame:** `B_i = Ad(M⁻¹ · T_0i) · S_i`, with `M = T_0e`
  at the home configuration (all θ = 0).
- **Robot Jacobian (6×9):** `J_e = [ Ad(T_eb) · F6 | J_arm ]`, the 4 wheels
  first and then the 5 joints. `speeds` uses the same order.
- **Twists and errors:** 6-vectors in the order `(ωx, ωy, ωz, vx, vy, vz)`.

---

## Modules and classes

### `constants.py`

| Constant | Value | Use |
|---|---|---|
| `DELTA_TIME` | 0.01 s | Simulation and trajectory time step |
| `MIN_ROTATIONAL_VELOCITY` | 1e-3 rad/s | Below this, odometry treats the chassis rotation as zero |

### `segment.py` — arm building blocks

| Class | Description |
|---|---|
| `SegmentType` | Enum: `REVOLUTE`, `PRISMATIC` |
| `Axis` | Enum: `X`, `Y`, `Z` (actuation axis in frame {i}) |
| `MotionSign` | Enum: `POSITIVE` (+1), `NEGATIVE` (−1) |
| `Vector` | `x, y, z`. `as_vector()` → array of 3 |
| `Rotation` | `Rx, Ry, Rz` (given in degrees, stored in rad). `as_matrix()` → `Rz · Ry · Rx` (3×3) |
| `Segment` | One link together with the joint at its start |

The three enums accept their name as text (`"REVOLUTE"`, `"y"`, …), so they
can be written that way in the JSON.

`theta`, `min_theta` and `max_theta` of a **revolute** segment are given in
degrees and stored in radians, and `max_theta_dot` is given in rpm and stored
in rad/s. Field order matters: `segment_type` is declared first so the
validators know whether to convert.

**`Segment`**

| Method | What it does |
|---|---|
| `get_T_next()` | Fixed `T_i,i+1`, from `p_next` and `r_next` |
| `get_screw_array()` | Joint axis in its local frame (6-vector) |
| `set_theta_dot(v)` | Stores the speed clipped to `±max_theta_dot` |
| `update_theta()` | `theta += theta_dot · delta_time` |
| `check_theta_limits(v)` | `True` if speed `v` (clipped) would take `theta` out of `[min_theta, max_theta]` in the next step. Changes nothing |

### `arm.py` — `Arm`

Fields: `list_segments`, `frame_origin` and `frame_rotation` (pose of {0} in
{b}).

| Method | What it does |
|---|---|
| `get_T_0i_list()` | `(T_list, M)`: pose of each joint in {0} at home, and `M = T_0e` |
| `get_T_b0()` | Pose of the arm base seen from the chassis |
| `get_M()` | `M`, the home pose of the gripper in {0} |
| `get_Blist()` | `(Blist, M)`: joint axes in the gripper frame (6×n) |
| `get_thetalist()` | Current joint angles |
| `get_T_0e()` | Current gripper pose in {0} (forward kinematics) |
| `get_Jacobian()` | Arm Jacobian in the gripper frame (6×n) |
| `update_thetas(speeds)` / `step(speeds)` | Applies one step to each joint. If a joint would leave its limits, it is stopped (last-resort safeguard) |
| `check_theta_limits(speeds)` | Indices of the joints that would leave their limits with those speeds |

### `base_platform.py` — mobile platform

| Class | Description |
|---|---|
| `Position` | Chassis `theta` (given in degrees, stored in rad), `x, y`. `as_vector()` and `set(array)` |
| `BasePlatform` | Dimensions, pose, speeds and angles of the 4 wheels |

`NUM_WHEELS = 4`. Wheel order: the same as the columns of `F`.
`max_wheel_speed` is given in rpm and stored in rad/s.

| Method | What it does |
|---|---|
| `get_F()` | 3×4 matrix from wheel speeds to the planar chassis twist `(ωz, vx, vy)` |
| `get_F6()` | `F` extended to 6×4 for the Jacobian |
| `get_Tsb(position)` | Chassis pose in the world, at height `platform_height` |
| `get_R_sb()` | Chassis rotation used to move the displacement to the world frame |
| `set_wheel_velocity(u)` | Stores the speeds clipped to `±max_wheel_speed` |
| `update_velocity()` | `velocity = F · wheel_velocity` |
| `update_wheel_velocity()` | Inverse: `pinv(F) · velocity` |
| `update_wheel_angle()` | `wheel_angle += wheel_velocity · Δt` |
| `get_delta_position()` | Odometry: displacement in frame {b} over one step, straight or along an arc |
| `update_position()` | Adds that displacement to the pose, in the world frame |
| `get_twist()` | Chassis twist as a 6-vector |
| `step(u)` | One full step: clipping, velocity, wheel angles and odometry |

### `bot.py` — the complete robot

| Class | Description |
|---|---|
| `GripperState` | Enum: `OPEN` (0), `CLOSED` (1) |
| `Bot` | `platform`, `arm` and `gripper` |

| Method | What it does |
|---|---|
| `get_T_se(position)` | Gripper pose in the world: `T_sb · T_b0 · T_0e` |
| `get_Jacobian()` | 6×9 `J_e` (wheels first, then joints) |
| `step(speeds)` | Splits the 9 speeds between platform (4) and arm (5) and advances one step |
| `get_config_bot()` | Row of 13 values for the CSV (see below) |
| `check_theta_limits(speeds)` | Same as in `Arm`, taking the 9 speeds |

### `trajectory_generator.py` — reference trajectory

| Class | Description |
|---|---|
| `Pose` | `position` (`Vector`) and `orientation` (`Rotation`). `get_T()` → 4×4 matrix |
| `PickAndPlace` | Cube poses, `T_ce_grasp`, `T_ce_stand_off` and the four durations. `create_moves()` → the 8 `Move`s of the task |
| `Move` | `target` (4×4 `T_se`), `duration`, `gripper` |
| `TrajectoryGenerator` | `origin` (4×4) and a list of `moves` |

`PickAndPlace.create_moves()` computes every target as `T_sc · T_ce`:

| # | Target | Gripper | Duration |
|---|---|---|---|
| 1 | standoff above the initial cube | OPEN | `approach_duration` |
| 2 | grasp at the initial cube | OPEN | `vertical_duration` |
| 3 | (same pose) close | CLOSED | `gripper_duration` |
| 4 | standoff above the initial cube | CLOSED | `vertical_duration` |
| 5 | standoff above the final cube | CLOSED | `transfer_duration` |
| 6 | grasp at the final cube | CLOSED | `vertical_duration` |
| 7 | (same pose) open | OPEN | `gripper_duration` |
| 8 | standoff above the final cube | OPEN | `vertical_duration` |

- `Move.generate_trajectory(origin)`: Cartesian trajectory from `origin` to
  `target` (`mr.CartesianTrajectory` with quintic time scaling: it starts and
  stops at zero velocity). Returns `round(duration / Δt) + 1` points
  `(T, gripper)`.
- `TrajectoryGenerator.generate_trajectory()`: chains the moves, each one from
  the last point of the previous one, without repeating the junction point.

### `motion.py` — `Motion`

Builds the `Bot`, the 8 moves (`PickAndPlace`) and the `TrajectoryGenerator`
from the JSON data and runs the simulation. The first point of the reference
is `initial_reference` if given, otherwise the actual gripper pose.

| Method | What it does |
|---|---|
| `generate_trajectory()` | Generates and stores the reference trajectory |
| `feedback_control(X, X_d, X_d_next)` | Returns `(V, X_err)` from the control law below. Accumulates the error integral |
| `run()` | Full loop. Returns `(errors, configs, real_poses, desired_poses)`: N−1 errors, N configurations and N−1 actual / desired gripper positions (x, y, z) |

**Control law:**

```
X_err = log(X⁻¹ · X_d)                                pose error, in the gripper frame
V_d   = log(X_d⁻¹ · X_d,next) / Δt                    reference velocity
V     = Ad(X⁻¹ · X_d) · V_d + Kp · X_err + Ki · ∫X_err dt
```

**Joint limits:** before moving the robot, `run` checks whether any joint
would leave its limits. If so, it zeroes that joint's column in `J_e` and
recomputes `speeds = pinv(J_e, 1e-3) · V`, so the rest of the robot takes over
its part of the motion. It repeats until no joint goes out of range.

### `main.py`

| Function | What it does |
|---|---|
| `main(config, output, plot_error, plot_trajectory_file)` | Runs `Motion.run()`, writes the CSV, prints the final error and draws both plots |
| `plot_errors(errors, moves, plot_file)` | Plots the 6 components of `X_err` against time: angular (rad) on top, linear (m) below, with a dashed line at the start of each move |
| `plot_trajectory(real_poses, desired_poses, plot_file)` | 3D plot of the gripper path: desired (red) and actual (blue) |

---

## Configuration CSV format (CoppeliaSim Scene 6)

Each row is the robot configuration at one time step and has **13 values**,
in this order:

| Column | Value | Unit | Source in the code |
|---|---|---|---|
| 1 | φ — chassis angle | rad | `platform.position.theta` |
| 2 | chassis x | m | `platform.position.x` |
| 3 | chassis y | m | `platform.position.y` |
| 4–8 | J1–J5 — arm joints | rad | `arm.get_thetalist()` |
| 9–12 | W1–W4 — wheel angles | rad | `platform.wheel_angle` |
| 13 | Gripper (0 = open, 1 = closed) | — | `bot.gripper.value` |

- One row per step, with **Δt = 0.01 s**. The first row is the initial
  configuration, so there is one more row than control steps.
- **No header**: only comma-separated numbers.

---

## Results

The `results/` directory contains three Scene 6 runs:

| Directory | Controller | Cube task | Result |
|---|---|---|---|
| `best/` | Feedforward + PI, `Kp = 8`, `Ki = 0.1` | `(1, 0, 0)` to `(0, -1, -pi/2)` | Smooth convergence with no visible overshoot |
| `overshoot/` | Feedforward + PI, `Kp = 2`, `Ki = 2` | `(1, 0, 0)` to `(0, -1, -pi/2)` | Controlled overshoot and oscillation, converging before grasp |
| `newTask/` | Feedforward + PI, `Kp = 8`, `Ki = 0.1` | `(1, 1, pi/4)` to `(1, -1, -pi/2)` | Successful new cube task |

Each result directory contains the generated Scene 6 CSV, the `X_err` data CSV,
the error and 3D trajectory plots, the JSON configuration used, a log of the
command and a CoppeliaSim video. The CSV files contain 2027 rows, 13 columns
and a 0.01 s interval between successive configurations.

The initial end-effector reference differs from the actual initial pose by at
least 0.2 m and 30 degrees. The resulting error data converges to zero before
the grasp operation.

---

## Enhancements

Beyond the basic Mobile Manipulation Capstone implementation, this project
includes:

- **Joint-limit avoidance:** if an arm joint would leave its allowed range,
  its column is removed from the end-effector Jacobian and the pseudoinverse
  solution is recomputed using the rest of the robot.
- **Modular robot configuration:** platform dimensions, arm geometry, joint
  limits and maximum speeds are loaded from JSON.
- **Validated units:** Pydantic models accept angles and revolute or wheel
  speeds in degrees and rpm and convert them to radians and rad/s.
- **Automatic eight-segment planning:** standoff, grasp, transfer, release and
  final standoff poses are generated from the cube poses.
- **Visual and numerical verification:** the program writes `X_err`, an error
  plot and a 3D plot of desired and actual gripper trajectories.
- **Reproducible results:** each result directory stores the exact JSON and
  command used to generate the CSV and plots.

---

## Tests

In `tests/`, with pytest:

```bash
uv run python -m pytest tests -q
```

| File | What it covers |
|---|---|
| `test_segment.py` | Fixed segment transform and local joint axis |
| `test_arm.py` | `M`, `Blist` and forward kinematics, against the capstone reference values |
| `test_arm_step.py` | Arm step and speed clipping |
| `test_base_platform.py` | Platform odometry |
| `test_bot.py` | `T_se` and the robot Jacobian (checked with finite differences) |
| `test_bot_step.py` | Robot step and configuration row |
| `test_trajectory_generator.py` | `Pose`, `Move`, chaining of moves and the 8 `PickAndPlace` segments |
| `test_units.py` | Degree → rad and rpm → rad/s conversions of the JSON inputs |

`Motion` and the joint limits do not have tests yet. The tests are kept in the
development folder only; they are not part of the capstone deliverable.
