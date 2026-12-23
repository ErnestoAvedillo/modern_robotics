# friction

Checks whether a planar structure made of rigid bodies (bricks) that rest on
each other and on the ground can stay in **static equilibrium** under gravity,
taking **Coulomb friction** at every contact into account. The problem is solved
as a linear program with `scipy.optimize.linprog`, and the contact forces found
are drawn on a free-body diagram of each body.

## Project layout

```text
code/
  friction.py           the program
  exercise1/                 assembly from the subject (two leaning bodies)
    stand_geometry.csv       centres of mass and masses, standing case
    stand.csv                contacts, standing case
    colapsing_geometry.csv   centres of mass and masses, collapsing case
    colapsing.csv            contacts, collapsing case
  exercise2/                 our own assembly: three-brick arch (bridge)
    geometry.csv             same masses for both cases
    stand.csv
    colapsing.csv
results/
  exercise1/                 subject drawing, force figure and logs
  exercise2/                 bridge drawing, force figure and logs
```

## How it works

Every contact `k` between two bodies has two unknowns:

- `N_k`: magnitude of the normal force (a contact can only push, so `N_k >= 0`),
- `T_k`: magnitude of the friction force along the contact tangent.

For each body that is not the ground, the program writes the three equilibrium
equations: sum of moments, sum of forces in X and sum of forces in Y, including
the weight acting at the centre of mass. A contact between two bodies uses the
**same unknowns** in the equations of both bodies, with opposite sign
(action and reaction), so no extra equations are needed.

Friction is limited by Coulomb's law, `|F_friction| <= mu * N`. Since `mu` is
already included in the friction column, this becomes two linear inequalities
per contact:

```text
 T_k <= N_k
-T_k <= N_k
```

The resulting linear program is:

```text
A    · x  = B       equilibrium: 3 equations per body
A_ub · x <= B_ub    friction cone: 2 inequalities per contact
N_k >= 0, T_k free
```

- **The assembly can remain standing**: a solution exists. The program prints
  the forces and draws them.
- **The assembly will collapse**: no forces can keep the structure in
  equilibrium.

There are usually more unknowns than equations, so the solution is not unique:
`linprog` returns one valid set of forces (the one that minimises the sum of
all the unknowns `N_k + T_k`).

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

Run the program from the `code` folder:

```bash
cd code
```

| Case | Command |
| --- | --- |
| Exercise 1, stands | `uv run friction.py -g exercise1/stand_geometry.csv -c exercise1/stand.csv` |
| Exercise 1, collapses | `uv run friction.py -g exercise1/colapsing_geometry.csv -c exercise1/colapsing.csv` |
| Exercise 2, stands | `uv run friction.py -g exercise2/geometry.csv -c exercise2/stand.csv` |
| Exercise 2, collapses | `uv run friction.py -g exercise2/geometry.csv -c exercise2/colapsing.csv` |

With the virtual environment activated, replace `uv run` with `python`.

When the structure stands, a window opens with the free-body diagrams. Close it
to end the program. To save the figure without opening the window:

```bash
uv run friction.py -g exercise2/geometry.csv -c exercise2/stand.csv -o bridge.png --no-show
```

### Options

| Option | Description |
| --- | --- |
| `-g`, `--geometry` | CSV file with the centre of mass and weight of each body. Required. |
| `-c`, `--contacts` | CSV file with one contact per row. Required. |
| `-v`, `--verbose` | Also prints the parsing steps. |
| `-o`, `--output` | Saves the figure to the given image file. |
| `--no-show` | Does not open the plot window. |
| `-h`, `--help` | Shows the help message. |

The figure is only drawn when the structure stands: when it collapses there
are no forces to show.

## Input files

In both files the first line is a header and is skipped.

### Geometry

One row per body. Row `i` describes body `i` (bodies are numbered from 1; body
`0` is the ground).

```csv
element,comX,comY,weight
1,14.14,7.78,2
2,39.75,14.14,2
3,65.36,7.78,2
```

### Contacts

One row per contact point:

```csv
body1,body2,X,Y,alfa,mu
0,1,0,0,270,0.5
1,2,17.68,17.68,225,0.5
```

| Column | Meaning |
| --- | --- |
| `body1`, `body2` | The two bodies in contact (`0` is the ground). |
| `X`, `Y` | Position of the contact point. |
| `alfa` | Direction, in degrees from the X axis, of the normal force acting **on `body1`**. It points into `body1`; `body2` receives the opposite force. |
| `mu` | Friction coefficient of the contact. |

A flat support between two bodies is modelled with **two contacts, one at each
corner** of the contact surface. For example, a brick standing on the ground
has two rows `0,n,...,270,mu`: the ground (`body1`) is pushed down (270°), so
the brick is pushed up.

## Results

The complete logs and figures are in [`results/`](results/).

### Exercise 1: the assembly of the subject

Body 1 rests on the ground at `(0, 0)` and leans against body 2 at `(60, 60)`.
Body 2 rests on the ground on two points, at `(60, 0)` and `(72, 0)`.

![Exercise 1 assembly, from the subject](results/exercise1/subject.png)

| Case | Masses (body 1, body 2) | mu | Result |
| --- | --- | --- | --- |
| [`stand`](results/exercise1/log_stand.txt) | 2, 10 | 0.5 at all four contacts | The assembly can remain standing |
| [`colapsing`](results/exercise1/log_colapsing.txt) | 2, 5 | 0.1 between body 1 and the ground, 0.5 elsewhere | The assembly will collapse |

**Stands.** Forces found, as `[N, T]` per contact in the order of `stand.csv`:

| Contact | Bodies | Point | N | T |
| --- | --- | --- | --- | --- |
| 0 | ground – 1 | (0, 0) | 1.722 | -1.111 |
| 1 | ground – 2 | (60, 0) | 2.500 | 2.500 |
| 2 | ground – 2 | (72, 0) | 7.778 | -1.389 |
| 3 | 1 – 2 | (60, 60) | 0.556 | -0.556 |

In contacts 1 and 3, `|T| = N`: friction is at its limit `mu·N`, so these
contacts are about to slip.

![Exercise 1, contact forces of the standing case](results/exercise1/stand.png)

**Collapses.** Body 1 leans on body 2, so its foot needs a horizontal friction
force to keep from sliding away. With `mu = 0.1` the ground cannot supply
enough of it, so body 1 has to push harder on body 2. With a mass of only 5,
body 2 cannot take that push without tipping over its right corner `(72, 0)`,
and no set of contact forces balances both bodies. The program finds no
solution, so no figure is drawn.

### Exercise 2: our own assembly, a three-brick arch

A bridge made of three equal trapezoidal bricks (mass 2 each). The two outer
bricks stand on the ground and the middle one (the keystone, body 2) is wedged
between them along two joints inclined at 45°. There is no ground under the
keystone. Each flat contact is modelled by its two corners.

The drawing shows every contact point and centre of mass (purple arrows: the
weights). It was made in a CAD program, so its `y` and `z` axes are the `X` and
`Y` of the input files, in mm.

![Exercise 2 assembly: the bridge](results/exercise2/bridge.png)

| Body | Centre of mass | Mass |
| --- | --- | --- |
| 1 (left brick) | (14.14, 7.78) | 2 |
| 2 (keystone) | (39.75, 14.14) | 2 |
| 3 (right brick) | (65.36, 7.78) | 2 |

| Case | mu (all contacts) | Result |
| --- | --- | --- |
| [`stand`](results/exercise2/log_stand.txt) | 0.5 | The assembly can remain standing |
| [`colapsing`](results/exercise2/log_colapsing.txt) | 0.2 | The assembly will collapse |

**Stands.** The keystone hangs from the two 45° joints. Their normals have an
upward component, so they carry its weight, but they also push the outer
bricks outwards. Friction with the ground (red arrows at the bottom of bodies
1 and 3) holds that push.

![Exercise 2, contact forces of the standing case](results/exercise2/stand.png)

**Collapses.** With `mu = 0.2` the ground friction under the outer bricks is
too small to hold the outward push of the keystone: the outer bricks slide
apart and the keystone falls.

**Minimum friction (optional part of the subject).** With the same `mu` at
every contact, a bisection with the program gives `mu_min ≈ 0.215`: the
bridge collapses below this value and stands above it.

### Reading the figures

One plot per body (free-body diagram):

- **Red arrows**: total force (normal plus friction) of each contact acting on
  that body, labelled with the contact number and its `Fx`, `Fy` components. A
  contact shared by two bodies appears in both plots with opposite arrows.
- **Black arrow**: the weight, acting at the centre of mass (`x`).

Each body has its own arrow scale, so compare the values in the labels, not the
arrow lengths, between plots.
