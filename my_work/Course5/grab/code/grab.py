"""Form-closure test for a planar rigid body held by point contacts.

Each contact is given by its position (X, Y) and the direction `alfa` (degrees,
measured from the X axis) of its contact normal. The body is in form closure
when the contact forces can balance each other using only pushes (no pulling),
and they can resist any wrench (force or moment) applied to the body.

Mathematically, with one wrench w_i = (moment, fx, fy) per contact, there must
be magnitudes lambda_i >= 1 such that sum(lambda_i * w_i) = 0 (found with
linear programming), and the wrenches must span the whole 3D wrench space
(matrix rank 3).

Usage example (run from this folder):

    python grab.py -f points_CLOSURE.csv          # form closure case
    python grab.py -f points_NO_CLOSURE.csv       # not form closure case
    python grab.py -f points_CLOSURE.csv -v       # also print the arrays
    python grab.py -f points_CLOSURE.csv -o out.png --no-show  # save image

Input file (CSV, first line is a header):

    X,Y,alfa
    0.0,0.0,90.0
    5.0,0.0,90.0
    ...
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
        description="Check whether a planar body is in form closure."
    )
    parser.add_argument(
        "--file", "-f", required=True,
        help="CSV file with one contact per row: X, Y, alfa (degrees). "
             "(X, Y) is the contact position and alfa the direction of the "
             "contact normal, measured from the X axis. The first line is a "
             "header and is skipped.",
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


def load_contacts(
    file_path: Path, verbose: bool = False
) -> tuple[Array, Array]:
    """Read the CSV file.

    Returns the contact positions (N x 2) and the normal directions in
    degrees (N).
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} does not exist")
    if file_path.suffix != ".csv":
        raise ValueError("Unsupported file format, a .csv file is expected")

    if verbose:
        print("Parsing CSV file...")
    points: list[tuple[float, float]] = []
    directions: list[float] = []
    with open(file_path, "r", newline="") as f:
        rows = list(csv.reader(f))
    for n, row in enumerate(rows[1:], start=2):  # skip the header
        if not row:  # skip blank lines
            continue
        try:
            points.append((float(row[0]), float(row[1])))
            directions.append(float(row[2]))
        except (ValueError, IndexError):
            raise ValueError(
                f"{file_path}, line {n}: expected 3 numbers, got {row}"
            )
    if not points:
        raise ValueError("No points found in the file")

    if verbose:
        print("List of points and directions:")
        for (x, y), alfa in zip(points, directions):
            print(f"X={x}, Y={y}, alfa={alfa}")
    return np.array(points), np.array(directions)


def build_wrenches(points: Array, directions: Array) -> tuple[Array, Array]:
    """Build the unit contact forces and their wrenches.

    The first contact is the reference point for the moments. Returns the
    forces (N x 2) and the wrenches (N x 3), where each wrench is
    (moment, fx, fy).
    """
    angles = np.radians(directions)
    forces = np.column_stack((np.cos(angles), np.sin(angles)))
    # Moment of each force about the reference point: cross(distance, force)
    distances = points - points[0]
    moments = distances[:, 0] * forces[:, 1] - distances[:, 1] * forces[:, 0]
    wrenches = np.column_stack((moments, forces))
    return forces, wrenches


def check_form_closure(
    wrenches: Array, verbose: bool = False
) -> tuple[bool, Array | None]:
    """Decide whether the contacts give form closure.

    Returns (is_form_closure, magnitudes), where magnitudes holds the force
    magnitude at each contact (None if there is no form closure).
    """
    # Equilibrium equations: sum of moments = 0, sum of forces in X and Y = 0.
    # Unknowns: one magnitude per contact, each at least 1 (a strict push),
    # minimizing their sum.
    A = wrenches.T
    b = np.zeros(A.shape[0])
    c = np.ones(A.shape[1])
    if verbose:
        print("Matrix A:")
        print(A)
        print("Matrix B:")
        print(b)

    res = linprog(c=c, A_eq=A, b_eq=b, bounds=(1, None), method="highs")
    if verbose:
        print("linprog message:", res.message)

    # Pushes that cancel out are not enough: the wrenches must also span the
    # 3D wrench space, otherwise some motion is not blocked.
    rank = np.linalg.matrix_rank(wrenches)
    if verbose:
        print("Rank of the wrench matrix:", rank)
    if res.success and rank == 3:
        return True, np.asarray(res.x)
    return False, None


def clip_half_plane(polygon: list[Array], a: Array, d: float) -> list[Array]:
    """Keep the part of a polygon where a . x <= d (Sutherland-Hodgman)."""
    clipped: list[Array] = []
    for i, current in enumerate(polygon):
        following = polygon[(i + 1) % len(polygon)]
        f_cur = float(a @ current - d)
        f_next = float(a @ following - d)
        if f_cur <= 0:
            clipped.append(current)
        if f_cur * f_next < 0:  # the edge crosses the boundary line
            t = f_cur / (f_cur - f_next)
            clipped.append(current + t * (following - current))
    return clipped


def rotation_center_region(
    points: Array, forces: Array, box: Array, ccw: bool
) -> list[Array]:
    """Region of rotation centers that the contacts allow.

    A body rotating about the center c with angular velocity w moves the
    contact point p with velocity w * z x (p - c). The contact is not
    penetrated when the velocity along the normal n is not negative, which
    for counterclockwise rotation (w > 0) means (p - c) x n >= 0. For each
    contact this is a half-plane of centers; the allowed centers are the
    intersection of all of them. Clockwise rotation (w < 0) reverses every
    inequality. The result is clipped to `box` = [xmin, xmax, ymin, ymax].
    """
    xmin, xmax, ymin, ymax = box
    polygon = [np.array(v) for v in
               ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax))]
    sign = 1.0 if ccw else -1.0
    for p, n in zip(points, forces):
        # (p - c) x n >= 0  <=>  (n_y, -n_x) . c <= p x n  (CCW)
        a = sign * np.array([n[1], -n[0]])
        d = sign * float(p[0] * n[1] - p[1] * n[0])
        polygon = clip_half_plane(polygon, a, d)
        if len(polygon) < 3:
            return []
    return polygon


def plot_contacts(
    points: Array, forces: Array, is_closure: bool = False
) -> None:
    """Draw the contacts, their normals and the feasible twist cone.

    The twist cone is drawn as the regions of rotation centers (Lynch and
    Park, Modern Robotics, chapter 12.1): orange for counterclockwise
    rotations, blue for clockwise ones. With form closure there is none.
    """
    reference = points[0]
    distances = points - reference
    # Length of the lines of action, based on the size of the geometry
    length = 2 * np.max(np.linalg.norm(distances, axis=1)) or 1.0

    fig, ax = plt.subplots()
    # Centers of rotation are shown inside the area covered by the lines
    box = np.array([points[:, 0].min() - length, points[:, 0].max() + length,
                    points[:, 1].min() - length, points[:, 1].max() + length])
    for ccw, color, label in ((True, "tab:orange", "CCW rotation centers"),
                              (False, "tab:blue", "CW rotation centers")):
        region = rotation_center_region(points, forces, box, ccw)
        if region:
            xy = np.array(region)
            ax.fill(xy[:, 0], xy[:, 1], color=color, alpha=0.5, zorder=1,
                    label=label)
    for i, (point, force) in enumerate(zip(points, forces)):
        start = point - length * force
        end = point + length * force
        ax.plot([start[0], end[0]], [start[1], end[1]],
                linestyle="--", color="gray")
        # Arrow along the contact normal
        ax.annotate(
            "", xy=point + 0.5 * length * force, xytext=point,
            arrowprops=dict(arrowstyle="-|>", color="tab:green", lw=2),
        )
        # Contact index
        ax.annotate(str(i), point, textcoords="offset points", xytext=(5, 5))
    ax.scatter(points[:, 0], points[:, 1], color="tab:blue", zorder=3)
    ax.scatter(*reference, color="tab:red", zorder=4, label="reference")
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    result = ("FORM CLOSURE (no twist cone)" if is_closure
              else "NOT FORM CLOSURE")
    ax.set_title(f"Contacts, normals and twist cone\n{result}")
    ax.grid(alpha=0.3)
    ax.legend()


def main() -> None:
    args = parse_args()
    print(f"Grabbing {args.file}")

    points, directions = load_contacts(Path(args.file), args.verbose)
    forces, wrenches = build_wrenches(points, directions)
    is_closure, magnitudes = check_form_closure(wrenches, args.verbose)

    if is_closure:
        print("Result: FORM CLOSURE")
        print("Force magnitude at each contact:", magnitudes)
    else:
        print("Result: NOT FORM CLOSURE")

    # This part is not strictly necessary for this project.
    # I have created it for helping me to visualize the contact points
    # And the corresponding force directions
    # It shows the twist cone and the rotation centers too.
    # I hope you find it useful for understanding the grasp configuration.
    plot_contacts(points, forces, is_closure)
    if args.output:
        plt.savefig(args.output, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {args.output}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
