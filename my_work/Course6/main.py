"""
Capstone (Course 6): KUKA youBot mobile manipulation, pick and place.
CoppeliaSim Scene 6. It also plots X_err and the 3D path of the gripper.

Usage (from the Course6 folder):

    uv run python main.py -c youBot.json -o scene6.csv
    uv run python main.py -c youBot.json -o scene6.csv -p plots

    -c  JSON configuration (metres, seconds, degrees, rpm)
    -o  output CSV for Scene 6
    -p  optional prefix: saves plots_error.png and plots_trajectory.png
        (without it, the plots open in windows)
"""
import argparse
import csv
import json
from motion import Motion
from constants import DELTA_TIME
import matplotlib.pyplot as plt
import numpy as np
import os
import shutil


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


def main(config_data, output_file, plot_error=None, plot_trajectory_file=None):
    """
    Main function to initialize the bot and motion instance, generate the
    trajectory, and save it to the output file.
    """
    motion_instance = Motion(config_data)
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
                        help="Save the error plot and trajectory to a file "
                             "starting with the specified name as an image "
                             "file (if omitted, the plot opens in a window)")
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
    else:
        plot_error = None
        plot_trajectory_file = None
    main(config_data, args.output, plot_error, plot_trajectory_file)
