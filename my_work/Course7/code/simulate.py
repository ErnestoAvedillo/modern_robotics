
import matplotlib.pyplot as plt
import numpy as np
import modern_robotics as mr
from constants import DELTA_TIME

JOINT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def make_controller(arm, theta_desired, Kp, Kd):
    """Returns a get_tau function that takes the arm to a fixed position
    and holds it there.

    parameters:
        arm: Arm to control
        theta_desired: angles to reach, in rad
        Kp: gain on the position error, in 1/s^2
        Kd: gain on the speed error, in 1/s
    returns:
        function (thetalist, theta_dots, k) -> torques, in N m. The step k
        is not used, because the goal does not change
    """
    def get_tau(thetalist, theta_dots, k):
        theta_ddots = Kp * (theta_desired - thetalist) - Kd * theta_dots
        return arm.get_inverse_dynamics(thetalist, theta_dots, theta_ddots)
    return get_tau


def make_tracker(arm, thetas_d, theta_dots_d, theta_ddots_d,
                 Kp, Kd, Ki=0, payloads=None):
    """Returns a get_tau function that follows a trajectory. Each table has
    one row per step and one column per joint.

    The function remembers the accumulated error between calls, so create a
    new one for every simulation.

    parameters:
        arm: Arm to control
        thetas_d: desired angles, in rad
        theta_dots_d: desired speeds, in rad/s
        theta_ddots_d: desired accelerations, in rad/s^2
        Kp: gain on the position error, in 1/s^2
        Kd: gain on the speed error, in 1/s
        Ki: gain on the accumulated position error, in 1/s^3
        payloads: load the control knows about at every step: its 6x6
            inertia matrix in {e}, or None if there is no load. Without the
            list, the control assumes that the gripper is always empty
    returns:
        function (thetalist, theta_dots, k) -> torques, in N m
    """
    integral_error = np.zeros_like(thetas_d[0])

    def get_tau(thetalist, theta_dots, k):
        payload_G = payloads[k] if payloads is not None else None
        integral_error[:] += (thetas_d[k] - thetalist) * DELTA_TIME
        theta_ddots = (theta_ddots_d[k]
                       + Kp * (thetas_d[k] - thetalist)
                       + Kd * (theta_dots_d[k] - theta_dots)
                       + Ki * integral_error)
        return arm.get_inverse_dynamics(thetalist, theta_dots, theta_ddots,
                                        payload_G)
    return get_tau


def simulate_arm(arm, thetalist, get_tau, duration, dt=DELTA_TIME,
                 payloads=None):
    """Moves the arm with the given torques. The chassis does not move.
    Torques are cut at the motor limits, and a joint that reaches one of its
    limits stops there.

    parameters:
        arm: Arm to simulate
        thetalist: initial angles, in rad. The arm starts from rest
        get_tau: function (thetalist, theta_dots, k) -> torques, in N m,
            where k is the step number
        duration: simulated time, in s
        dt: time step, in s
        payloads: load the gripper really carries at every step: its 6x6
            inertia matrix in {e}, or None if there is no load. Without the
            list, the gripper is always empty
    returns:
        angles at every instant, one row per instant
    """
    theta_dots = np.zeros_like(thetalist)
    history = [thetalist]
    max_torques = arm.get_max_torques()
    max_thetas = arm.get_max_thetas()
    min_thetas = arm.get_min_thetas()
    for k in range(round(duration / dt)):
        tau = get_tau(thetalist, theta_dots, k)
        tau = np.clip(tau, -max_torques, max_torques)
        payload_G = payloads[k] if payloads is not None else None
        theta_ddots = arm.get_forward_dynamics(thetalist,
                                               theta_dots,
                                               tau,
                                               payload_G)
        thetalist, theta_dots = mr.EulerStep(thetalist,
                                             theta_dots,
                                             theta_ddots,
                                             dt)
        outside = (thetalist < min_thetas) | (thetalist > max_thetas)
        thetalist = np.clip(thetalist, min_thetas, max_thetas)
        theta_dots[outside] = 0
        history.append(thetalist)
    return np.array(history)


def plot_tracking_error(errors, grippers, plot_file=None):
    """Plots the error of each joint over time.

    Grey background: gripper closed, carrying the load.

    parameters:
        errors: real angle minus desired angle, in degrees, one row per
            instant and one column per joint
        grippers: gripper state at every step, 1 if closed
        plot_file: where to save the figure. If None, opens a window
    """
    time = np.arange(len(errors)) * DELTA_TIME
    fig, ax = plt.subplots(figsize=(10, 5))
    closed = np.flatnonzero(grippers == 1)
    if len(closed) > 0:
        ax.axvspan(time[closed[0]], time[closed[-1] + 1], color="grey",
                   alpha=0.12, linewidth=0, label="Gripper closed")
    ax.axhline(0, color="grey", linewidth=0.8)
    for i, error in enumerate(errors.T):
        ax.plot(time, error, color=JOINT_COLORS[i % len(JOINT_COLORS)],
                linewidth=1.5, label=f"Joint {i + 1}")
    ax.set_title("Tracking error (real angle - desired angle)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (deg)")
    ax.set_xlim(0, time[-1])
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if plot_file:
        fig.savefig(plot_file, dpi=150)
        print(f"Error plot saved to {plot_file}")
    else:
        plt.show()


if __name__ == "__main__":
    import json
    from build_bot import build_bot
    from motion import Motion

    with open("youBot.json") as f:
        config = json.load(f)
    bot = build_bot(config, ".")
    motion = Motion(bot, config)
    _, configs, _, _ = motion.run()

    # Desired motion: one row per step
    n = len(bot.arm.list_segments)
    thetas_d = np.array(configs)[:, 3:3 + n]
    theta_dots_d = motion.theta_dots
    grippers = np.array(configs)[1:, -1]
    payloads = [bot.payload_G if closed == 1 else None for closed in grippers]
    theta_ddots_d = np.vstack((motion.theta_ddots[1:], np.zeros((1, n))))

    tracker = make_tracker(bot.arm, thetas_d, theta_dots_d, theta_ddots_d,
                           Kp=400, Kd=40, Ki=100, payloads=payloads)
    duration = len(theta_dots_d) * DELTA_TIME
    history = simulate_arm(bot.arm, thetas_d[0], tracker, duration,
                           payloads=payloads)
    errors = np.degrees(history - thetas_d)
    print("Maximum error of each joint (deg):",
          np.abs(errors).max(axis=0).round(3))
    plot_tracking_error(errors, grippers)
    # Same rows as main.py, but with the real
    # angles of the arm
    real_configs = np.array(configs)
    real_configs[:, 3:3 + n] = history
    np.savetxt("../out/scene6_real.csv", real_configs, delimiter=",",
               fmt="%.6f")
