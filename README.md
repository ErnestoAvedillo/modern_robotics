# Modern Robotics: coursework and youBot capstone

My solutions to the *Modern Robotics: Mechanics, Planning, and Control*
courses, based on the [book](http://modernrobotics.org) by Kevin Lynch and
Frank Park. They cover kinematics, dynamics, motion planning, grasping and
mobile manipulation, written in Python and visualised in CoppeliaSim.

The main project is the **capstone**: a simulation of a KUKA youBot, a mobile
base with four mecanum wheels and a 5-joint arm, that picks up a cube and
places it somewhere else.

[Watch the capstone simulation (mp4)](my_work/Course6/results/best/scene6.mp4)

## Contents

| Folder | Topic | What is inside |
|---|---|---|
| [Course1](my_work/Course1) | Rigid-body motion | Exercises on rotations, transformation matrices and twists |
| [Course2](my_work/Course2) | Robot kinematics | Numerical inverse kinematics with the body Jacobian, logging every iteration |
| [Course3](my_work/Course3/project) | Robot dynamics | Forward dynamics simulation of a 6-joint arm with a 4th-order Runge-Kutta integrator |
| [Course4](my_work/Course4) | Motion planning | A\* search, and [RRT and PRM planners](my_work/Course4/RRT-PRM) with obstacle avoidance |
| [Course5](my_work/Course5) | Manipulation | [Form-closure test](my_work/Course5/grab) and [stability of assemblies with friction](my_work/Course5/friction), both solved with linear programming |
| [Course6](my_work/Course6) | Capstone | youBot pick-and-place: trajectory generation, feedforward + PI control and joint limits |
| [Course7](my_work/Course7) | Work in progress | Extension of the capstone towards dynamics (masses, inertias, torques). It does not run yet |

Courses 2 to 6 have their own READMEs with the details of each solution.

[doc/](doc) holds reference material: the Python source and manual of the
Modern Robotics library, and the CoppeliaSim scenes.

## Running the code

You need [uv](https://docs.astral.sh/uv/), which also installs Python 3.13 if
it is missing. Start every block from the root of the repository.

**Capstone**

```bash
cd my_work/Course6
uv run --with matplotlib python main.py -c youBot.json -o scene6.csv
```

This simulates the task, plots the tracking error and the gripper path, and
writes `scene6.csv`. To see the robot move, load that file in CoppeliaSim
Scene 6 (*CSV Mobile Manipulation youBot*).

**Capstone tests**

```bash
cd my_work/Course6
uv run python -m pytest
```

**Motion planners**

```bash
cd my_work/Course4/RRT-PRM
uv run --with matplotlib python RRT.py
uv run --with matplotlib python PRM.py
```

**Form closure and friction**

```bash
cd my_work/Course5/grab/code
uv run grab.py --file points_CLOSURE.csv
```

```bash
cd my_work/Course5/friction/code
uv run friction.py -g exercise1/stand_geometry.csv -c exercise1/stand.csv
```

## Credits and licences

- The code uses the
  [Modern Robotics library](https://github.com/NxRLab/ModernRobotics) by
  NxRLab, released under the MIT licence (see [LICENSE](LICENSE)). The copy in
  `doc/` is theirs, not mine.
- The CoppeliaSim scenes come from the course material.
- The youBot model in
  [my_work/Course7/description](my_work/Course7/description) is the
  `youbot_description` package, by its original authors, under GPLv3.

If you are taking these courses, please use this repository to compare
approaches and not to copy answers.
