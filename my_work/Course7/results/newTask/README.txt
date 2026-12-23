Feedforward + PI controller with joint-limit avoidance. Joint columns in the robot Jacobian are set to zero when the corresponding arm joint would exceed its limits, and the control is recomputed using a pseudoinverse.

Feedback gains: Kp = 8.0, Ki = 0.1.

Cube poses in Scene 6 format (x, y, theta), with theta in radians:
- Initial: (1, 1, 0.785398)
- Goal: (1, -1, -1.570796)

The error plot shows convergence to small tracking error during the trajectory. The 3D trajectory plot shows the actual end-effector path following the desired eight-segment motion for this new cube task.
