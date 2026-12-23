Feedforward + PI controller with joint-limit avoidance. Joint columns in the robot Jacobian are set to zero when the corresponding arm joint would exceed its limits, and the control is recomputed using a pseudoinverse.

Feedback gains: Kp = 8.0, Ki = 0.1.

The default cube task is used: initial pose (1, 0, 0) and final pose (0, -1, -pi/2). The error plot shows smooth convergence to nearly zero during the first trajectory segment, with no visible overshoot. The 3D trajectory plot shows the actual end-effector path closely following the desired eight-segment path.
