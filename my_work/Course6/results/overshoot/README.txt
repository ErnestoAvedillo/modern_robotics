Feedforward + PI controller with joint-limit avoidance. Joint columns in the robot Jacobian are set to zero when the corresponding arm joint would exceed its limits, and the control is recomputed using a pseudoinverse.

Feedback gains: Kp = 2.0, Ki = 2.0.

The default cube task is used: initial pose (1, 0, 0) and final pose (0, -1, -pi/2). The error plot shows noticeable overshoot and oscillation before convergence before the cube is grasped. The 3D trajectory plot shows the resulting deviation from the reference path and its later convergence.
