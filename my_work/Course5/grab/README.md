# grab

Checks whether a planar rigid body held by point contacts is in **form
closure**, using linear programming (`scipy.optimize.linprog`), and plots the
contacts together with the direction of each contact normal.

## Project layout

```text
code/      grab.py and the two example inputs (points_*.csv)
results/   figures and output logs (log_*.txt) of the two test cases
```

## How it works

Each contact has a force of unknown magnitude `λᵢ` acting along its contact
normal. The program looks for magnitudes such that:

- the sum of the forces in X is zero,
- the sum of the forces in Y is zero,
- the sum of the moments about the reference point (the first contact) is zero,

with every `λᵢ >= 1` (all contacts push, with a minimum magnitude of 1) and the
total `Σ λᵢ` minimized. In addition, the contact wrenches (moment, fx, fy) must
span the whole 3D wrench space (matrix rank 3); otherwise some motion of the
body would not be blocked, even if the pushes cancel out.

- **Form closure:** both conditions hold.
- **Not form closure:** no such magnitudes exist, or the wrenches do not span
  the wrench space.

## Requirements

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/) (recommended) or `pip`

Dependencies: `matplotlib`, `scipy` and `numpy`.

## Installation

### With uv (recommended)

```bash
uv sync
```

This creates the `.venv` virtual environment and installs the versions pinned
in `uv.lock`.

### With pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install "matplotlib>=3.11.2" "scipy>=1.18.1" "numpy>=1.26.0"
```

## Usage

Run the program from the `code` folder.

With uv:

```bash
cd code

# Form closure case
uv run grab.py --file points_CLOSURE.csv

# Not form closure case
uv run grab.py --file points_NO_CLOSURE.csv
```

With the virtual environment activated:

```bash
python grab.py --file points_CLOSURE.csv
```

To also print the parsing steps and the matrices of the linear program:

```bash
python grab.py --verbose -f points_CLOSURE.csv
```

### Options

| Option | Description |
| --- | --- |
| `-f`, `--file` | Input file (`.csv`). Required. |
| `-v`, `--verbose` | Prints parsing steps, the parsed points, the matrices `A` and `B` and the rank of the wrench matrix. |
| `-o`, `--output` | Saves the figure to the given image file. |
| `--no-show` | Does not open the plot window. |
| `-h`, `--help` | Show the help message. |

## Input file format

Each contact has its `X` and `Y` coordinates and the angle `alfa` (in degrees,
measured from the X axis) of the contact normal. The first contact is used as
the reference point when computing moments.

The first line is a header and is skipped. Blank lines are ignored.

```csv
X,Y,alfa
0.0,0.0,90.0
5.0,0.0,90.0
5.0,6.0,180.0
-3.0,8.0,345.0
```

## Output

The program prints `FORM CLOSURE` or `NOT FORM CLOSURE`. In the first case it
also prints the magnitude `λᵢ` of the force at each contact, in the same order
as the input file.

Form closure case (`points_CLOSURE.csv`):

```text
Result: FORM CLOSURE
Force magnitude at each contact: [ 1.          8.33012702 34.82050808 36.0488426 ]
```

Not form closure case (`points_NO_CLOSURE.csv`):

```text
Result: NOT FORM CLOSURE
```

A matplotlib window opens showing the contacts, the lines of action (dashed)
and the direction of each contact normal (green arrows), as in the images
below. The reference contact is drawn in red. When the body is not in form
closure, the feasible twist cone is shown as the region of rotation centers
(orange: counterclockwise rotations, blue: clockwise rotations). With form
closure there is no twist cone. Close the window to end the program.

The figures and the complete logs (run with `--verbose`) are in `results/`.

Not form closure case:

![No CLOSURE case](results/NO_CLOSURE.png)

Form closure case:

![CLOSURE case](results/CLOSURE.png)
