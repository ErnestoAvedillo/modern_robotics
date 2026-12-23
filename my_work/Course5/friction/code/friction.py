"""Stability of a planar assembly of rigid bodies with Coulomb friction.

Decides whether an assembly of bodies resting on each other and on the ground
can remain standing under gravity (acting in -Y), or whether it must collapse.

Each contact k between two bodies has two unknowns: the normal force N_k and
the friction force T_k (the friction column is already scaled by mu). The
program looks for contact forces such that:

    A    · x  = B     force and moment balance: 3 equations per body
    A_ub · x <= 0     friction cone |T_k| <= N_k: 2 inequalities per contact
    N_k >= 0          contacts can only push

A contact between two bodies uses the same unknowns in the equations of both
bodies, with opposite sign (action and reaction). The problem is solved with
scipy.optimize.linprog: if a solution exists the assembly can remain standing,
the forces are printed and a free-body diagram of each body is drawn.

Usage example (run from this folder):

    # Assembly of the subject: stands, then collapses
    python friction.py -g exercise1/stand_geometry.csv -c exercise1/stand.csv
    python friction.py -g exercise1/colapsing_geometry.csv \\
                       -c exercise1/colapsing.csv
    # Own assembly (three-brick arch): stands, then collapses
    python friction.py -g exercise2/geometry.csv -c exercise2/stand.csv
    python friction.py -g exercise2/geometry.csv -c exercise2/colapsing.csv
    # Other options
    python friction.py -g ... -c ... -v                     # print matrices
    python friction.py -g ... -c ... -o out.png --no-show   # save the figure

Input files (CSV, the first line is a header and is skipped):

    Geometry, one row per body (body 0 is the ground and is not listed):
        element,comX,comY,weight
        1,25,35,2

    Contacts, one row per contact point:
        body1,body2,X,Y,alfa,mu
        1,2,60,60,180,0.5

    alfa is the direction, in degrees from the X axis, of the contact normal
    pointing into body1. body2 receives the opposite force. A flat contact is
    modelled with two contacts, one at each corner.
"""

from pathlib import Path
import argparse
import csv
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog
import matplotlib.pyplot as plt

Array = NDArray[np.float64]


def parse_args() -> argparse.Namespace:
    """Read the command line arguments."""
    parser = argparse.ArgumentParser(
        description="Check whether a planar body assembly can remain standing."
    )
    parser.add_argument(
        "--geometry", "-g", required=True,
        help="CSV file with the geometry of the body: one row per element."
             " Each row should contain the element data."
             " Body Nr. Center of mass X, Center of mass Y, weight"
             " The first line is a header and is skipped.",
    )
    parser.add_argument(
        "--contacts", "-c", required=True,
        help="CSV file with one contact per row. "
             " Each row should have the following information"
             " first body, second body, coord X of contact, coord Y of the "
             "contact, direction in degrees of the vector, Mu coeficient"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print parsing steps and the matrices of the linear program.",
    )
    parser.add_argument(
        "--output", "-o",
        help="Save the figure to this image file.",
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="Do not open the plot window.",
    )
    return parser.parse_args()


def load_csv(
    file_path: Path, verbose: bool = False
) -> Array:
    """Read a CSV file of numbers into an array, skipping the header line.

    Used for both input files: contacts (6 columns) and geometry (4 columns).

    Parameters
    ----------
    file_path : Path
        Path to the CSV file.
    verbose : bool, optional
        If True, print the values read, by default False.

    Returns
    -------
    Array
        One row per line of the file, one column per value. For example,
        exercise1/stand.csv gives shape (4, 6) and
        exercise1/stand_geometry.csv gives shape (2, 4).
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} does not exist")
    if file_path.suffix != ".csv":
        raise ValueError("Unsupported file format, a .csv file is expected")

    if verbose:
        print("Parsing CSV file...")
    points = []
    with open(file_path, "r", newline="") as f:
        rows = list(csv.reader(f))
    for n, row in enumerate(rows[1:], start=2):  # skip the header
        if not row:  # skip blank lines
            continue
        try:
            points.append([float(x) for x in row])
        except (ValueError, IndexError):
            raise ValueError(
                f"{file_path}, line {n}: expected  numbers, got {row}"
            )
    if not points:
        raise ValueError("No points found in the file")

    if verbose:
        print("List of points and directions:")
        for point in points:
            for value in point:
                print(value, end=" ")
            print()
    arr = np.array(points)
    return arr


def define_wrenches(
    points: Array, center_mass: Array
) -> tuple[Array, Array, Array, Array]:
    """Build the linear program of the static equilibrium of the assembly.

    The unknowns are x = [N_0, T_0, N_1, T_1, ...]: normal and friction force
    of each contact (the friction column is already scaled by mu).

    Parameters
    ----------
    points : Array
        Contacts, shape (n_contacts, 6): body1, body2, X, Y, alfa, mu.
    center_mass : Array
        Bodies, shape (n_bodies, 4): element, comX, comY, weight.

    Returns
    -------
    A : Array, shape (3 * n_bodies, 2 * n_contacts)
        Equilibrium equations: moment, Fx and Fy of each body.
    B : Array, shape (3 * n_bodies,)
        Right-hand side of the equilibrium: cancels the weight of each body.
    A_ub : Array, shape (2 * n_contacts, 2 * n_contacts)
        Coulomb friction cone, two rows per contact:
        T - N <= 0 and -T - N <= 0.
    B_ub : Array, shape (2 * n_contacts,)
        Right-hand side of the inequalities (all zeros).
    """
    # Define the number of unknowns and equations
    incognits = 2 * len(points)
    equations = 3 * len(center_mass)
    # Extract reference points for each solid to calculate the moment arm
    reference_points = []
    for n in range(1, len(center_mass) + 1):
        for point in points:
            if point[0] == n:
                reference_points.append(point[2:4])
                break
            elif point[1] == n:
                reference_points.append(point[2:4])
                break
        if len(reference_points) == len(center_mass):
            break
    reference_points = np.array(reference_points)
    # Initialize the matrices for the system of equations and the right-hand
    # side
    A = np.zeros((equations, incognits))
    B = np.zeros(equations)
    # Fill in the matrices for each contact point and body
    for n, point in enumerate(points):
        body_1 = point[0].astype(int)
        body_2 = point[1].astype(int)
        coord = point[2:4]
        friction = point[5]
        angle = point[4]
        # Calculate the force and friction components for the contact point
        force = np.array([np.cos(np.radians(angle)),
                          np.sin(np.radians(angle))])
        # Calculate the friction force component for the contact point
        force_friction = friction * np.array([-force[1], force[0]])
        # Assign the force and friction components to the appropriate body
        # if it is not the ground (body 0)
        if body_1 != 0:
            moment_arm = coord - reference_points[body_1 - 1]
            torque = moment_arm[0] * force[1] - moment_arm[1] * force[0]
            torque_friction = (moment_arm[0] * force_friction[1] -
                               moment_arm[1] * force_friction[0])
            A[3 * (body_1 - 1), 2 * n] = torque
            A[3 * (body_1 - 1) + 1, 2 * n] = force[0]
            A[3 * (body_1 - 1) + 2, 2 * n] = force[1]
            A[3 * (body_1 - 1), 2 * n + 1] = torque_friction
            A[3 * (body_1 - 1) + 1, 2 * n + 1] = force_friction[0]
            A[3 * (body_1 - 1) + 2, 2 * n + 1] = force_friction[1]
        # Repeat the same for the second body if it is not the ground (body 0)
        if body_2 != 0:
            force = -force
            force_friction = -force_friction
            moment_arm = coord - reference_points[body_2 - 1]
            torque = moment_arm[0] * force[1] - moment_arm[1] * force[0]
            torque_friction = (moment_arm[0] * force_friction[1] -
                               moment_arm[1] * force_friction[0])
            A[3 * (body_2 - 1), 2 * n] = torque
            A[3 * (body_2 - 1) + 1, 2 * n] = force[0]
            A[3 * (body_2 - 1) + 2, 2 * n] = force[1]
            A[3 * (body_2 - 1), 2 * n + 1] = torque_friction
            A[3 * (body_2 - 1) + 1, 2 * n + 1] = force_friction[0]
            A[3 * (body_2 - 1) + 2, 2 * n + 1] = force_friction[1]
    # Include the effect of the weights of the bodies on the right-hand side
    for i in range(len(center_mass)):
        cm = center_mass[i, 1:3]
        weight = center_mass[i, 3]
        moment_arm = cm - reference_points[i]
        torque = - moment_arm[0] * (-weight)  # Assuming weight acts downward
        B[3 * i] = torque
        B[3 * i + 1] = 0
        B[3 * i + 2] = weight
    # Set up the inequality constraints for the friction forces
    # Each contact has two unknowns: normal and friction components
    # The constraints ensure that the friction force does not exceed
    # the normal force multiplied by the friction coefficient
    A_ub = np.zeros((incognits, incognits))
    B_ub = np.zeros(incognits)
    for n in range(incognits // 2):
        A_ub[2 * n, 2 * n] = -1
        A_ub[2 * n, 2 * n + 1] = 1
        A_ub[2 * n + 1, 2 * n] = -1
        A_ub[2 * n + 1, 2 * n + 1] = -1
    return A, B, A_ub, B_ub


def plot_forces(points: Array, center_mass: Array, magnitudes: Array) -> None:
    """Free-body diagram of each body: contact forces, weight and values.

    magnitudes holds [N, T] for each contact: row k matches points[k].
    parameters:
        points: Array containing contact point information.
        center_mass: Array containing the center of mass and weight of each
            body.
        magnitudes: Array containing the magnitudes of the normal and friction
            forces for each contact.
    """
    mags = magnitudes.reshape(-1, 2)
    ang = np.radians(points[:, 4])
    n = np.column_stack((np.cos(ang), np.sin(ang)))       # normal
    t = points[:, 5, None] * n[:, ::-1] * [-1, 1]         # mu * tangent
    F = mags[:, :1] * n + mags[:, 1:] * t                 # force on first body
    xy = points[:, 2:4]
    nb = len(center_mass)

    fig, axes = plt.subplots(1, nb, squeeze=False, figsize=(5 * nb, 5))
    for body, ax in enumerate(axes[0], start=1):
        cx, cy, w = center_mass[body - 1, 1:4]
        # Contacts of this body: +1 if it is the first body, -1 if the second
        signs = np.where(points[:, 0] == body, 1,
                         np.where(points[:, 1] == body, -1, 0))
        mine = signs != 0
        # Scale per body: longest arrow = 30 % of this body's size
        span = np.ptp(np.vstack((xy[mine], [[cx, cy]]))) or 1.0
        biggest = max(np.linalg.norm(F[mine], axis=1).max(initial=0), w) or 1.0
        scale = 0.3 * span / biggest

        # Weight
        drawn = [(cx, cy), (cx, cy - scale * w)]
        ax.scatter(cx, cy, marker="x", color="k")
        ax.annotate("", xy=(cx, cy - scale * w), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="-|>", color="k"))
        ax.annotate(f"W={w:.2f}", (cx, cy), textcoords="offset points",
                    xytext=(5, -15))
        # Contact forces
        for k in np.flatnonzero(mine):
            f = signs[k] * F[k]
            tip = xy[k] + scale * f
            drawn += [tuple(xy[k]), tuple(tip)]
            ax.scatter(*xy[k], color="tab:blue", zorder=3)
            ax.annotate("", xy=tip, xytext=xy[k],
                        arrowprops=dict(arrowstyle="-|>", color="tab:red"))
            # Label at the arrow tip, pushed further along the force, so
            # labels of nearby contacts move apart instead of overlapping
            d = f / (np.linalg.norm(f) or 1.0)
            ax.annotate(f"{k}: Fx={f[0]:.2f}\n   Fy={f[1]:.2f}",
                        tip, textcoords="offset points",
                        xytext=(8 * d[0], 8 * d[1]),
                        ha="left" if d[0] >= 0 else "right",
                        va="bottom" if d[1] >= 0 else "top",
                        fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  ec="none", alpha=0.8))
        ax.update_datalim(drawn)
        ax.autoscale_view()
        ax.margins(0.15)
        ax.set_title(f"Body {body}")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)


def main() -> None:
    args = parse_args()
    print(f"Grabbing {args.contacts} and {args.geometry}")

    points = load_csv(Path(args.contacts), args.verbose)
    center_mass = load_csv(Path(args.geometry), args.verbose)
    A, B, A_ub, B_ub = define_wrenches(points, center_mass)
    c = np.ones(A.shape[1])
    if args.verbose:
        print("Matrix A:")
        print(A)
        print("Matrix B:")
        print(B)
        print("Matrix A_ub:")
        print(A_ub)
        print("Matrix B_ub:")
        print(B_ub)
    bounds = [(0, None) if j % 2 == 0
              else (None, None) for j in range(A.shape[1])]
    res = linprog(c=c, A_ub=A_ub, b_ub=B_ub, A_eq=A, b_eq=B,
                  bounds=bounds, method="highs")
    if res.success:
        is_closure = True
        magnitudes = np.asarray(res.x)
    else:
        is_closure = False
        magnitudes = None

    if is_closure:
        print("The assembly can remain standing")
        print("Force magnitude at each contact:", magnitudes)
    else:
        print("The assembly will collapse")

        # I hope you find it useful for understanding the grasp configuration.
    if magnitudes is not None:
        plot_forces(points, center_mass, magnitudes)
        if args.output:
            plt.savefig(args.output, dpi=150, bbox_inches="tight")
            print(f"Figure saved to {args.output}")
        if not args.no_show:
            plt.show()


if __name__ == "__main__":
    main()
