# Course2 Inverse Kinematics Routine

This folder contains a Python routine for solving inverse kinematics using the body-frame Jacobian method from the Modern Robotics library.

## What the routine does

- `init_thetalist(Tsd, L1, L2)` computes an initial estimate for the first three joint angles using the wrist position and a planar 2-link arm approximation.
- `IKinBodyIterates(Blist, M, T, thetalist0, eomg, ev)` performs iterative inverse kinematics in the body frame.
  - It uses `mr.FKinBody` to compute the current end-effector pose.
  - It computes the body twist error from the desired pose using `mr.MatrixLog6` and `mr.se3ToVec`.
  - It updates the joint angles using the pseudoinverse of the body Jacobian from `mr.JacobianBody`.
  - Iteration continues until both orientation and position error norms fall below the tolerances `eomg` and `ev`, or until the maximum iteration count is reached.
- The results are saved to `ikin_body_results.csv` and `ikin_body_log.txt`.

## Main program flow

1. Robot parameters are defined in the `__main__` section:
   - `W1`, `W2`, `L1`, `L2`, `H1`, `H2`
2. The home configuration `M` is defined as a 4x4 transformation matrix.
3. The screw axis list `Slist` and body screw axis list `Blist` are defined.
4. The desired end-effector pose `Tsd` is defined as a 4x4 transformation matrix.
5. `init_thetalist` produces the initial joint guess `thetalist0`.
6. `IKinBodyIterates` is called with `Blist`, `M`, `Tsd`, the initial guess, and error tolerances.
7. The final joint angles and a success flag are printed.

## Output files

- `iterates.csv`: Contains the joint angle values computed in each iteration. Instead of 3, I save all steps in my iteration (In my case are 7)
- `log.txt`: Contains a text log of each iteration, the current joint vector, the desired pose, and the twist error.

## Run instructions
it is Necessary to install modern robotics and numpy and pandas

From `packages/Python/tests/Course2` run:

```bash
python3 -m Project_Course2
```

or:

```bash
python3 Project_Course2.py
```

## Notes

- The routine uses the Modern Robotics Python package via `import modern_robotics as mr`.
- The initial guess computed by `init_thetalist` only approximates the first three joints, and the remaining joints are left as zeros in the example.
- The CSV file currently receives only the joint values appended on each iteration.
