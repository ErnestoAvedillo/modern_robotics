"""
Capstone (Course 6): KUKA youBot mobile manipulation, pick and place.
CoppeliaSim Scene 6. It also plots X_err, the 3D path of the gripper and the
torques of the motors of the arm and the wheels.

Usage (from the Course6 folder):

    uv run python main.py -c youBot.json -o scene6.csv
    uv run python main.py -c youBot.json -o scene6.csv -p plots

    -c  JSON configuration (metres, seconds, degrees, rpm)
    -o  output CSV for Scene 6
    -p  optional prefix: saves plots_error.png, plots_trajectory.png,
        plots_torques.png and plots_wheels.png (without it, the plots open
        in windows)
"""
import argparse
import csv
import json
from motion import Motion
from bot import GripperState
from constants import DELTA_TIME
import matplotlib.pyplot as plt
import numpy as np
import os
import shutil
from build_bot import build_bot


def plot_trajectory(real_poses, desired_poses, plot_file=None):
    """Plots the trajectory of the end-effector over time.
    The trajectory is expected to be two lists, where each tuple
    contains the real position and desired position of the end-effector.
    If plot_file is provided, saves the plot to the file; otherwise, displays
    it.
    """
    real_poses = np.array(real_poses)
    desired_poses = np.array(desired_poses)
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(real_poses[:, 0],
            real_poses[:, 1],
            real_poses[:, 2],
            label="Real end-effector path",
            color="blue")
    ax.plot(desired_poses[:, 0],
            desired_poses[:, 1],
            desired_poses[:, 2],
            label="Desired end-effector path",
            color="red")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("End-effector Trajectory")
    ax.legend()
    if plot_file:
        fig.savefig(plot_file, dpi=150)
        print(f"Trajectory plot saved to {plot_file}")
    else:
        plt.show()


def plot_errors(errors, moves, plot_file=None):
    """Plots the six components of X_err over time.

    Top: angular error (rad). Bottom: linear error (m). Dashed vertical lines
    mark the start of each move. Saves the figure to plot_file if given,
    otherwise opens a window.
    """
    errors = np.array(errors)
    time = np.arange(len(errors)) * DELTA_TIME
    fig, (ax_ang, ax_lin) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    for i, name in enumerate(["ωx", "ωy", "ωz"]):
        ax_ang.plot(time, errors[:, i], label=name)
    for i, name in enumerate(["vx", "vy", "vz"]):
        ax_lin.plot(time, errors[:, 3 + i], label=name)
    start = 0.0
    for move in moves:
        for ax in (ax_ang, ax_lin):
            ax.axvline(start, color="grey", linestyle="--", linewidth=0.8)
        start += round(move.duration / DELTA_TIME) * DELTA_TIME
    ax_ang.set_ylabel("Angular error (rad)")
    ax_lin.set_ylabel("Linear error (m)")
    ax_lin.set_xlabel("Time (s)")
    for ax in (ax_ang, ax_lin):
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
    fig.suptitle("End-effector error X_err")
    fig.tight_layout()
    if plot_file:
        fig.savefig(plot_file, dpi=150)
        print(f"Error plot saved to {plot_file}")
    else:
        plt.show()


def plot_torques(torques, segments, moves, plot_file=None):
    """Plots the torque of each arm motor over time, one panel per joint.

    Dashed lines: limits of the motor. Red dots: steps over the limit. Grey
    background: gripper closed, carrying the load. Saves the figure to
    plot_file if given, otherwise opens a window.
    """
    torques = np.array(torques)
    time = np.arange(len(torques)) * DELTA_TIME
    fig, axes = plt.subplots(len(segments), 1, sharex=True, squeeze=False,
                             figsize=(10, 2 * len(segments)))
    for i, (ax, segment) in enumerate(zip(axes[:, 0], segments)):
        torque, limit = torques[:, i], segment.max_torque
        start = 0.0
        for move in moves:
            end = start + round(move.duration / DELTA_TIME) * DELTA_TIME
            if move.gripper == GripperState.CLOSED:
                ax.axvspan(start, end, color="grey", alpha=0.12, linewidth=0)
            start = end
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.plot(time, torque, color="#257de0", linewidth=1.5)
        title = f"Joint {i + 1}: max {np.abs(torque).max():.2f} N m"
        if np.isfinite(limit):
            title += f" of {limit:g} N m"
            for value in (-limit, limit):
                ax.axhline(value, color="black", linestyle="--",
                           linewidth=1)
            over = np.array([segment.check_torque_limits(t) for t in torque])
            if over.any():
                title += f", OVER THE LIMIT in {over.sum()} steps"
                ax.plot(time[over], torque[over], "o", color="#dc3c3d",
                        markersize=6)
            top = 1.2 * max(limit, np.abs(torque).max())
            ax.set_ylim(-top, top)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("N m")
        ax.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 0].set_xlim(0, time[-1])
    fig.suptitle("Motor torques (dashed: motor limit, grey: gripper closed)")
    fig.tight_layout()
    if plot_file:
        fig.savefig(plot_file, dpi=150)
        print(f"Torque plot saved to {plot_file}")
    else:
        plt.show()


def plot_wheel_torques(torques, moves, plot_file=None):
    """Plots the torque of each wheel motor over time, one panel per wheel
    with the same scale.

    Grey background: gripper closed, carrying the load. Friction is not
    included. Saves the figure to plot_file if given, otherwise opens a
    window.
    """
    torques = np.array(torques)
    num_wheels = torques.shape[1]
    time = np.arange(len(torques)) * DELTA_TIME
    fig, axes = plt.subplots(num_wheels, 1, sharex=True, sharey=True,
                             squeeze=False, figsize=(10, 2 * num_wheels))
    for i, ax in enumerate(axes[:, 0]):
        torque = torques[:, i]
        start = 0.0
        for move in moves:
            end = start + round(move.duration / DELTA_TIME) * DELTA_TIME
            if move.gripper == GripperState.CLOSED:
                ax.axvspan(start, end, color="grey", alpha=0.12, linewidth=0)
            start = end
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.plot(time, torque, color="#257de0", linewidth=1.5)
        ax.set_title(f"Wheel {i + 1}: max {np.abs(torque).max():.2f} N m",
                     loc="left", fontsize=10)
        ax.set_ylabel("N m")
        ax.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 0].set_xlim(0, time[-1])
    fig.suptitle("Wheel torques, without friction (grey: gripper closed)")
    fig.tight_layout()
    if plot_file:
        fig.savefig(plot_file, dpi=150)
        print(f"Wheel torque plot saved to {plot_file}")
    else:
        plt.show()


def print_torque_limits(torques, segments):
    """Prints the maximum torque of each joint and warns if it goes over the
    limit of its motor"""
    for i, segment in enumerate(segments):
        torque = torques[:, i]
        over = [k for k, t in enumerate(torque)
                if segment.check_torque_limits(t)]
        line = (f"Joint {i + 1}: max torque {np.abs(torque).max():.2f} N m,"
                f" limit {segment.max_torque:g} N m")
        if over:
            line += (f"  WARNING: over the limit in {len(over)} steps,"
                     f" first at {over[0] * DELTA_TIME:.2f} s")
        print(line)


def main(bot, config_data,
         output_file,
         plot_error=None,
         plot_trajectory_file=None,
         plot_torques_file=None,
         plot_wheels_file=None):
    """
    Main function to initialize the bot and motion instance, generate the
    trajectory, and save it to the output file.
    """
    motion_instance = Motion(bot, config_data)
    errors, trajectory, real_poses, desired_poses = motion_instance.run()

    # Save the generated trajectory to the specified output file
    if os.path.exists(output_file):
        print(f"Output file {output_file} already exists. Overwriting...")
    with open(output_file, "w") as f:
        writer = csv.writer(f)
        for row in trajectory:
            writer.writerow(row)
    output_err_file = os.path.splitext(output_file)[0] + "_Xerr.csv"
    with open(output_err_file, "w") as f:
        writer = csv.writer(f)
        for row in errors:
            writer.writerow(row)
    print(f"Trajectory saved to {output_file}")
    print(f"Final error: {np.round(errors[-1], 6)}")
    # Plot the trajectory of the end-effector
    plot_errors(errors, motion_instance.trajectory_generator.moves, plot_error)
    # Plot the trajectory of the end-effector
    plot_trajectory(real_poses, desired_poses, plot_trajectory_file)
    # Torques of the arm motors, compared with their limits
    torques = motion_instance.get_torques(trajectory)
    segments = bot.arm.list_segments
    print_torque_limits(torques, segments)
    plot_torques(torques, segments,
                 motion_instance.trajectory_generator.moves,
                 plot_torques_file)
    # Torques of the wheel motors
    wheel_torques = motion_instance.get_wheel_torques(trajectory)
    for i, torque in enumerate(np.abs(wheel_torques).max(axis=0)):
        print(f"Wheel {i + 1}: max torque {torque:.2f} N m, without friction")
    plot_wheel_torques(wheel_torques,
                       motion_instance.trajectory_generator.moves,
                       plot_wheels_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the Course6 robotic bot"
                                     " functionalities.")
    parser.add_argument("-c",
                        "--config",
                        type=str,
                        help="Upload the bot configuration")
    parser.add_argument("-o",
                        "--output",
                        type=str,
                        help="Specify the output file for the trajectory")
    parser.add_argument("-p",
                        "--plot",
                        type=str,
                        default=None,
                        help="Save the error, trajectory and torque plots as "
                             "image files starting with the specified name "
                             "(if omitted, the plots open in windows)")
    args = parser.parse_args()
    file_config = args.config
    try:
        with open(file_config, "r") as f:
            config_data = json.load(f)
    except FileNotFoundError:
        print(f"Configuration file not found: {file_config}")
        exit(1)
    except Exception as e:
        print(f"Error loading configuration: {e}")
        exit(1)
    if os.path.dirname(args.output):
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
    if args.plot and os.path.dirname(args.plot):
        os.makedirs(os.path.dirname(args.plot), exist_ok=True)
    shutil.copy(args.config, os.path.splitext(args.output)[0] +
                "_config_" + os.path.basename(args.config))
    if args.plot:
        basename = os.path.splitext(args.plot)[0]
        plot_error = basename + "_error.png"
        plot_trajectory_file = basename + "_trajectory.png"
        plot_torques_file = basename + "_torques.png"
        plot_wheels_file = basename + "_wheels.png"
    else:
        plot_error = None
        plot_trajectory_file = None
        plot_torques_file = None
        plot_wheels_file = None
    bot = build_bot(config_data, os.path.dirname(file_config))
    main(bot, config_data, args.output, plot_error, plot_trajectory_file,
         plot_torques_file, plot_wheels_file)
