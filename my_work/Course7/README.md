# Course 6 — Capstone: KUKA youBot pick-and-place

Simulation of the KUKA youBot mobile manipulator (an omnidirectional platform
with 4 mecanum wheels plus a 5-joint arm) picking up a cube and placing it
somewhere else.

The main program:

1. Reads the robot (geometry, limits, masses and inertias) from its URDF, and
   the initial state, the gains and the task from a JSON file.
2. Builds the 8 pick-and-place segments automatically from the cube poses
   and the grasp/standoff poses, and generates the reference trajectory of
   the gripper.
3. Tracks that trajectory with a feedforward + PI controller, respecting the
   maximum speeds and the joint limits.
4. Writes a CSV with the robot configuration at every step, to replay it in
   CoppeliaSim (Scene 6), and plots the tracking error and the 3D path of the
   gripper (desired vs. actual).
5. Calculates the torque each arm motor needs, cube included, and compares it
   with the limit of the motor. It also calculates the torque of each wheel.

A second program, `simulate.py`, moves the arm with torques instead of speeds,
to see how much the weight of the cube makes it deviate.

The robot is **not in the code**: another robot with a mecanum platform and a
serial arm can be used by changing the URDF and the `robot` block of the JSON
file.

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
| `matplotlib` | Error, trajectory and torque plots |
| `xacrodoc` | Converting the xacro files to URDF, without ROS |
| `yourdfpy` | Reading the URDF |
| `pytest` | Tests |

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
source .venv/bin/activate
pip install numpy modern-robotics pydantic matplotlib xacrodoc yourdfpy pytest
python code/main.py -c code/youBot.json -o out/scene6.csv
```

---

## Running

### Trajectory (`main.py`)

Run it from the project root:

```bash
# Simulate and open the plots in windows
uv run python code/main.py -c code/youBot.json -o out/scene6.csv

# Save the plots with a prefix
uv run python code/main.py -c code/youBot.json -o out/scene6.csv -p out/scene6
```

| Argument | Description |
|---|---|
| `-c`, `--config` | JSON file with the robot, the gains and the task |
| `-o`, `--output` | Output CSV for Scene 6 (overwritten if it exists) |
| `-p`, `--plot` | Optional. Prefix for the plot images: `<prefix>_error.png`, `<prefix>_trajectory.png`, `<prefix>_torques.png` and `<prefix>_wheels.png`. Without it, the plots open in windows |

Next to the output CSV it also writes `<output>_Xerr.csv`, with the pose error
of every step, and a copy of the configuration. It prints the final error and
the maximum torque of each joint, with a warning if a motor goes over its
limit, and the maximum torque of each wheel.

### Arm dynamics (`simulate.py`)

It has no arguments and uses relative paths, so run it from `code/`:

```bash
cd code
uv run python simulate.py
```

It takes about half a minute. It prints the maximum error of each joint, plots
the error over time and writes `out/scene6_real.csv`: the same rows as
`main.py`, but with the angles the arm really reaches. The gains, and whether
the control knows about the cube, are set in the call to `make_tracker` at the
end of the file. The `out/` folder must exist (`main.py` creates it).

### Tests

From the project root:

```bash
PYTHONPATH=code uv run python -m pytest tests
```

### CoppeliaSim

Open `scene/Scene6_youBot_cube_urdf.ttt`, load the generated CSV and press
*play*. The cube poses typed into the scene must match the JSON file, but the
scene takes radians.

---

## Execution flow

```
youBot.json ──► URDF (xacro)
   │                │
   ▼                ▼
main.py ──► build_bot(config, folder)
   │          ├─ urdf_loader     → links and joints
   │          ├─ build_arm       → Arm made of Segments, with their masses
   │          ├─ build_platform  → BasePlatform made of Wheels
   │          └─ payload_G       → inertia of the cube
   ▼
Motion(bot, config)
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
        4. if any joint goes faster than it may near its limits:
              fix it at its allowed speed and recompute the others
        5. Bot.step(speeds)                              (one step, Δt = 0.01 s)
        6. store the configuration (13 values), X_err and the
           actual / desired gripper positions
   │
   ▼
main.py ──► CSV (Scene 6) + X_err plot + 3D trajectory plot
   │
   ├─ Motion.get_torques(configs)        → arm torques + plot, against the limits
   └─ Motion.get_wheel_torques(configs)  → wheel torques + plot
```

---

## Configuration file (JSON)

```jsonc
{
  "robot": {                                            // which robot it is
    "xacro_path": "../description/robots/youbot.urdf.xacro",
    "package_name": "youbot_description",
    "package_path": "../description",
    "base_link": "base_link",                           // chassis frame {b}
    "ee_link": "gripper_palm_link",                     // last link of the arm
    "tool_offset": {"x": 0, "y": 0, "z": 0.0876},       // {e} seen from ee_link (m)
    "wheel_joints": ["wheel_joint_fl", "wheel_joint_fr",
                     "wheel_joint_br", "wheel_joint_bl"],
    "roller_angles": [-45, 45, -45, 45]                 // one per wheel (deg)
  },
  "bot": {                                              // how it starts
    "platform": {
      "position": {"theta": -30, "x": -0.5, "y": 0}     // chassis pose (deg, m)
    },
    "arm": {
      "list_segments": [                                // one object per joint
        {"theta": 170},                                 // initial angle (deg)
        {"theta": 65},
        {"theta": -134.5},
        {"theta": 192.5},
        {"theta": 167.5}
      ]
    },
    "gripper": "OPEN"                                   // OPEN | CLOSED
  },
  "Kp": 2.0,                                            // proportional gain
  "Ki": 0.5,                                            // integral gain
  "trajectory": {
    "initial_reference": null,                          // optional: first pose of the reference
    "pick_and_place": {
      "cube_mass": 0.125,                               // kg (optional, no load)
      "cube_size": 0.05,                                // side, m (needed with cube_mass)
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

- **Paths** in `robot` are relative to the folder of the JSON file.
- **From the URDF:** segment geometry, joint axes, position, speed and torque
  limits, masses, inertias, wheel positions and radius, and chassis height.
- **Order of the wheels:** `wheel_joints` and `roller_angles` go in the order of
  the columns of `F`: front left, front right, rear right, rear left.
- **Units in the JSON:** lengths in metres, times in seconds, masses in kg and
  **angles in degrees**. They are converted to radians when the file is loaded,
  so everything inside the code is in SI units. The URDF is already in SI
  units.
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
  error. It takes a `position` (m) and an `orientation` (deg), like the cube
  poses. If it is `null` or omitted, the reference starts at the actual
  gripper pose.
- **Gripper:** the open/close segments last `gripper_duration` (0.63 s, the
  time the gripper takes in CoppeliaSim), so the gripper stays still for at
  least 63 rows.
- **Initial arm pose:** the angles are those of the URDF, where 0 is one end of
  the travel of most joints, not the straight arm. The arm points straight up
  at `[170, 65, -146, 102.5, 167.5]`, which is a singularity: start with the
  arm bent.
- **Cube:** its mass only counts while the gripper is closed. It is taken as a
  solid cube centred at {e}.
- **Δt** is not set in the JSON: it is `DELTA_TIME` in `constants.py`.

---

## Conventions

- **Frames:** {s} world, {b} chassis, {0} arm base, {i} joint i, {e} gripper.
  A matrix `T_ab` gives the pose of {b} seen from {a}.
- **Gripper pose:** `T_se = T_sb(φ, x, y) · T_b0 · T_0e(θ)`.
- **Each segment** goes from joint i to joint i+1 (or to the gripper, for the
  last one). Its local axis is `(ω, 0)` for a revolute joint or `(0, v)` for a
  prismatic one, and it includes the sign of the motion.
- **Axes in the gripper frame:** `B_i = Ad(M⁻¹ · T_0i) · S_i`, with `M = T_0e`
  at the home configuration (all θ = 0).
- **Robot Jacobian (6×9):** `J_e = [ Ad(T_eb) · F6 | J_arm ]`, the 4 wheels
  first and then the 5 joints. `speeds` uses the same order.
- **Twists and errors:** 6-vectors in the order `(ωx, ωy, ωz, vx, vy, vz)`.
- **Spatial inertia `G_i` (6×6):** about the **origin of frame {i}**, not about
  the centre of mass, which is already included in it. To express it in another
  frame, `G_a = Ad(T_ap⁻¹)ᵀ · G_p · Ad(T_ap⁻¹)`. Matrices in the same frame can
  be added.
- **Dynamics:** gravity and the joint axes (`Slist`) are given in the chassis
  frame {b}.

---

## Modules and classes

### `constants.py`

| Constant | Value | Use |
|---|---|---|
| `DELTA_TIME` | 0.01 s | Simulation and trajectory time step |
| `MIN_ROTATIONAL_VELOCITY` | 1e-3 rad/s | Below this, odometry treats the chassis rotation as zero |
| `BRAKING_TIME` | 0.2 s | How gradually a joint slows down near its limits. Longer: it starts to slow down earlier |
| `GRAVITY` | (0, 0, −9.81) m/s² | Gravity vector, for a horizontal chassis |

### `urdf_loader.py` — reading the URDF

| Function or class | What it does |
|---|---|
| `load_urdf(xacro_path, package_name, package_path)` | Converts the xacro file to URDF and reads it, without meshes |
| `get_links(urdf)` / `LinkData` | Mass, centre of mass, inertia and radius of each link |
| `get_joints(urdf)` / `JointData` | Type, parent, child, pose, axis and limits of each joint |
| `get_chain(joints, base_link, ee_link)` | Joints from one link to the other, in order |
| `get_carried_links(joints, link, stop_names)` | Links that move rigidly with a link, and their poses. This is how the gripper is added to the last segment |

### `build_bot.py`, `build_arm.py`, `build_platform.py`

| Function | What it does |
|---|---|
| `build_bot(config_data, config_dir)` | Builds the complete `Bot`, including the inertia of the cube |
| `build_arm(chain, T_tool, initial_angles, links, joints)` | One `Segment` per moving joint. Fixed joints are merged into the next section |
| `build_platform(links, joints, base_link, wheel_joints, roller_angles, position)` | One `Wheel` per wheel joint, and the height of the chassis |

### `inertia.py` — spatial inertia

| Function | What it does |
|---|---|
| `make_G(mass, com, inertia)` | 6×6 matrix of a rigid body, about the origin of its frame |
| `split_G(G)` | The opposite: mass, centre of mass and 3×3 inertia |
| `transform_G(G, T)` | The same inertia seen from another frame |
| `cube_inertia(mass, side_length)` | 3×3 inertia of a solid cube about its centre |

### `segment.py` — arm building blocks

| Class | Description |
|---|---|
| `SegmentType` | Enum: `REVOLUTE`, `PRISMATIC` |
| `Axis` | Enum: `X`, `Y`, `Z` (actuation axis in frame {i}) |
| `MotionSign` | Enum: `POSITIVE` (+1), `NEGATIVE` (−1) |
| `Vector` | `x, y, z`. `as_vector()` → array of 3 |
| `Rotation` | `Rx, Ry, Rz` (given in degrees, stored in rad). `as_matrix()` → `Rz · Ry · Rx` (3×3) |
| `Segment` | One link together with the joint at its start |

The three enums accept their name as text (`"REVOLUTE"`, `"y"`, …).

A `Segment` is created from one of two formats, which cannot be mixed:

- **Matrix format**, used with the URDF: `T_next` and `axis`. Everything is in
  SI units and nothing is converted.
- **Configuration format**: `p_next`, `r_next`, `axis_actuation` and
  `motion_sign`. For revolute joints the angles are in degrees and
  `max_theta_dot` in rpm, and they are converted to rad and rad/s.

It also stores `mass`, `com`, `inertia` and `max_torque`.

**`Segment`**

| Method | What it does |
|---|---|
| `get_T_next()` | Fixed `T_i,i+1`, the pose of the next frame at home |
| `get_screw_array()` | Joint axis in its local frame (6-vector) |
| `set_theta_dot(v)` | Stores the speed clipped to `±max_theta_dot` |
| `update_theta()` | `theta += theta_dot · delta_time` |
| `check_theta_limits(v)` | `True` if speed `v` (clipped) would take `theta` out of `[min_theta, max_theta]` in the next step. Changes nothing |
| `check_torque_limits(torque)` | `True` if the torque is over `max_torque` |
| `get_G()` | 6×6 spatial inertia about the origin of frame {i} |

### `arm.py` — `Arm`

Fields: `list_segments` and `T_b0` (pose of {0} in {b}). `T_b0` can also be
given as `frame_origin` (m) and `frame_rotation` (deg).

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
| `get_theta_dots()` | Current joint speeds |
| `get_theta_dot_limits()` | `(minimum, maximum)` speed allowed for each joint, from the distance to its limits |
| `get_max_thetas()` / `get_min_thetas()` / `get_max_torques()` | Limits of all the joints |

Dynamics. These methods use the angles they receive, and `payload_G` is the
inertia of the load in {e} (`None`: no load):

| Method | What it does |
|---|---|
| `get_G_list(payload_G)` | Spatial inertia of each segment. The load is added to the last one |
| `get_M_list()` | Pose of each frame {i} seen from the previous one, at home |
| `get_S_list()` | Joint axes in the chassis frame {b} (6×n) |
| `get_inverse_dynamics(thetalist, theta_dots, theta_ddots, payload_G, chassis_acceleration)` | Torques needed for a motion. The arm feels the acceleration of the chassis, seen from {b}, as a gravity that points the opposite way |
| `get_forward_dynamics(thetalist, theta_dots, tau, payload_G)` | Accelerations that some torques produce |
| `get_gravity_torques(payload_G)` | Torques that hold the arm still at its current angles |

### `base_platform.py` — mobile platform

| Class | Description |
|---|---|
| `Position` | Chassis `theta` (given in degrees, stored in rad), `x, y`. `as_vector()` and `set(array)` |
| `Wheel` | Position, radius, driving direction `beta`, roller angle `gamma`, maximum speed, speed and angle of one wheel |
| `BasePlatform` | List of `Wheel`s, height, pose and velocity of the chassis, and `G`, the spatial inertia of everything fixed to it, wheels included |

Wheel order: the same as the columns of `F`.

| Method | What it does |
|---|---|
| `get_H()` | 4×3 matrix from the planar chassis twist to the wheel speeds, one row per wheel |
| `get_F()` | `pinv(H)`: 3×4 matrix from wheel speeds to the planar chassis twist `(ωz, vx, vy)` |
| `get_F6()` | `F` extended to 6×4 for the Jacobian |
| `get_Tsb(position)` | Chassis pose in the world, at height `platform_height` |
| `get_R_sb()` | Chassis rotation used to move the displacement to the world frame |
| `set_wheel_velocity(u)` | Stores the speeds clipped to the maximum of each wheel |
| `update_velocity()` | `velocity = F · wheel_velocity` |
| `update_wheel_velocity()` | Inverse: `pinv(F) · velocity` |
| `update_wheel_angle()` | `wheel_angle += wheel_velocity · Δt` |
| `get_delta_position()` | Odometry: displacement in frame {b} over one step, straight or along an arc |
| `update_position()` | Adds that displacement to the pose, in the world frame |
| `get_twist()` | Chassis twist as a 6-vector |
| `get_wheel_torques(chassis_force)` | `Fᵀ · (Mz, Fx, Fy)`: torque of each wheel that pushes the chassis with that force, seen from {b} |
| `step(u)` | One full step: clipping, velocity, wheel angles and odometry |

### `bot.py` — the complete robot

| Class | Description |
|---|---|
| `GripperState` | Enum: `OPEN` (0), `CLOSED` (1) |
| `Bot` | `platform`, `arm`, `gripper` and `payload_G` (inertia of the cube in {e}, or `None`) |

| Method | What it does |
|---|---|
| `get_T_se(position)` | Gripper pose in the world: `T_sb · T_b0 · T_0e` |
| `get_Jacobian()` | 6×9 `J_e` (wheels first, then joints) |
| `step(speeds)` | Splits the 9 speeds between platform (4) and arm (5) and advances one step |
| `get_config_bot()` | Row of 13 values for the CSV (see below) |
| `check_theta_limits(speeds)` | Same as in `Arm`, taking the 9 speeds |
| `get_gravity_torques()` | Same as in `Arm`. The cube only counts if the gripper is closed |
| `get_S_list()` / `get_M_list()` / `get_G_list(payload_G)` | Same as in `Arm`, for the whole robot. The chassis is described with three extra joints in front of those of the arm: slide along x, slide along y and turn about z |
| `get_inverse_dynamics(q, q_dots, q_ddots, payload_G)` | Force on the chassis `(Fx, Fy, Mz)`, in the world frame, and torques of the arm. `q` is `(x, y, φ)` and the joint angles |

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

Takes the `Bot`, builds the 8 moves (`PickAndPlace`) and the
`TrajectoryGenerator` from the JSON data and runs the simulation. The first point of the reference
is `initial_reference` if given, otherwise the actual gripper pose.

| Method | What it does |
|---|---|
| `generate_trajectory()` | Generates and stores the reference trajectory |
| `feedback_control(X, X_d, X_d_next)` | Returns `(V, X_err)` from the control law below. Accumulates the error integral |
| `run()` | Full loop. Returns `(errors, configs, real_poses, desired_poses)`: N−1 errors, N configurations and N−1 actual / desired gripper positions (x, y, z). Also stores the joint speeds and accelerations in `theta_dots` and `theta_ddots` |
| `get_torques(configs)` | Torques of the arm motors at every step. Call it after `run()` |
| `get_chassis_accelerations(configs)` | Linear acceleration of the chassis at every step, seen from {b} |
| `get_wheel_torques(configs)` | Torques of the wheel motors at every step, without friction. Call it after `run()` |

**Control law:**

```
X_err = log(X⁻¹ · X_d)                                pose error, in the gripper frame
V_d   = log(X_d⁻¹ · X_d,next) / Δt                    reference velocity
V     = Ad(X⁻¹ · X_d) · V_d + Kp · X_err + Ki · ∫X_err dt
```

**Joint limits:** a joint slows down gradually as it gets close to its limits.
The speeds allowed at each step are

```
(θ_min − θ) / BRAKING_TIME  ≤  θ̇  ≤  (θ_max − θ) / BRAKING_TIME
```

If a joint goes faster, `run` fixes it at its allowed speed and recomputes the
others, so that the rest of the robot does what is missing:

```
speeds = pinv(J_free, 1e-3) · (V − J_e · fixed) + fixed
```

`fixed` holds the speeds already decided, and `J_free` is `J_e` with the columns
of those joints set to zero. It repeats until every joint is within its allowed
speeds.

### `simulate.py` — arm moved by torques

`main.py` assumes that the joints follow the speeds exactly. Here the control
decides torques, and the arm moves as its masses allow. The chassis is assumed
not to accelerate.

| Function | What it does |
|---|---|
| `make_controller(arm, theta_desired, Kp, Kd)` | Control that takes the arm to a fixed position |
| `make_tracker(arm, thetas_d, theta_dots_d, theta_ddots_d, Kp, Kd, Ki, payloads)` | Control that follows a trajectory. `payloads` is the load the control knows about |
| `simulate_arm(arm, thetalist, get_tau, duration, dt, payloads)` | Simulates the arm, with torque and joint limits. `payloads` is the load it really carries |
| `plot_tracking_error(errors, grippers, plot_file)` | Plots the error of each joint over time |

**Control law** (computed torque), with `e = θ_d − θ`:

```
θ̈   = θ̈_d + Kp · e + Kd · ė + Ki · ∫e dt
τ   = InverseDynamics(θ, θ̇, θ̈)                      cut at the motor limits
```

### `main.py`

| Function | What it does |
|---|---|
| `main(bot, config_data, output_file, plot_error, plot_trajectory_file, plot_torques_file, plot_wheels_file)` | Runs `Motion.run()`, writes the CSV files, prints the final error and the maximum torques, and draws the four plots |
| `plot_errors(errors, moves, plot_file)` | Plots the 6 components of `X_err` against time: angular (rad) on top, linear (m) below, with a dashed line at the start of each move |
| `plot_trajectory(real_poses, desired_poses, plot_file)` | 3D plot of the gripper path: desired (red) and actual (blue) |
| `plot_torques(torques, segments, moves, plot_file)` | Torque of each motor against time, with its limit. Grey background: gripper closed |
| `plot_wheel_torques(torques, moves, plot_file)` | Torque of each wheel against time. Grey background: gripper closed |
| `print_torque_limits(torques, segments)` | Prints the maximum torque of each joint and warns if it is over the limit |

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

### Capstone runs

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

These runs are from the version before the URDF. Their JSON files describe the
arm by hand and have no `robot` block, so the current program cannot read them.

### Motor torques

With the current `youBot.json`, no motor goes over its limit, cube included:

| Joint | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Motor limit (N·m) | 9.5 | 9.5 | 6 | 2 | 1 |
| Maximum used | 0 % | 86 % | 59 % | 47 % | 0 % |

The wheels need very little, without counting friction:

| Wheel | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Maximum torque (N·m) | 0.25 | 0.32 | 0.26 | 0.30 |

### Effect of the cube on the arm

Maximum error of joint 4, the one that deviates most, in `simulate.py`:

| Control | Kp | Kd | Ki | Maximum | Just before release |
|---|---|---|---|---|---|
| Knows the cube | 100 | 20 | 0 | 0.0° | 0.0° |
| Does not know it | 100 | 20 | 0 | 16.7° | 14.1° |
| Does not know it | 100 | 20 | 1000 | 13.3° | 0.4° |
| Does not know it | 400 | 40 | 200 | 4.5° | 1.0° |
| Does not know it | 400 | 40 | 1000 | 4.4° | 0.5° |

`Ki` removes the error while the arm carries the cube. `Kp` reduces the jumps
when it picks the cube up and releases it.

---

## Known simplifications

- **The rotation of the chassis is not included** in the torques of the arm. Its
  linear acceleration is: it stays below 0.9 m/s² and changes the torques by
  0.5 N·m at most, on joint 2. `simulate.py` includes neither of them.
- **The torques of the wheels do not include** friction or the inertia of the
  wheels as they turn, and are not compared with a limit: the 30 N·m of the
  URDF have not been checked with manufacturer data.
- **Some mass data are estimates.** The centres of mass of links 2, 3 and 4, the
  inertia of link 2 and the inertias of the gripper were corrected in
  `description/` using the meshes, not manufacturer data. The inertias of the
  chassis, the wheels and their casters were larger than physically possible,
  and were replaced by those of a solid box and solid cylinders. The original
  values are kept there as comments.
- **No friction or motor inertia**, and no contact between the cube and the
  gripper: the cube is just an extra mass while the gripper is closed.

---

## Enhancements

Beyond the basic Mobile Manipulation Capstone implementation, this project
includes:

- **Joint-limit avoidance:** the arm joints slow down gradually near their
  limits, and the pseudoinverse solution is recomputed so that the rest of the
  robot makes up for it. This avoids sudden stops and jerks of the chassis.
- **Robot read from its URDF:** geometry, limits, masses and inertias of the
  platform and the arm are not in the code.
- **Arm dynamics:** motor torques along the trajectory, compared with their
  limits, and simulation of the arm moved by torques, with the cube as a load.
- **Validated data:** Pydantic models check the configuration when it is
  loaded.
- **Automatic eight-segment planning:** standoff, grasp, transfer, release and
  final standoff poses are generated from the cube poses.
- **Visual and numerical verification:** the program writes `X_err` and plots
  the error, the desired and actual gripper trajectories and the motor torques.
- **Reproducible results:** each result directory stores the exact JSON and
  command used to generate the CSV and plots.
