# Course 3 — Robot dynamics (RK4 simulation)

This folder contains a Python routine that simulates robot dynamics for the Modern Robotics Course 3 project. The simulation uses a Runge–Kutta 4th-order integrator (RK4) instead of a simple Euler step for improved numerical accuracy.

## Summary
- Purpose: simulate robot joint trajectories using `modern_robotics` dynamics.
- Integrator: Runge–Kutta 4 (RK4) wrapper that calls `mr.ForwardDynamics` for accelerations.
- Outputs: CSV files with joint positions over time (see "Output files").

## Requirements
- Python 3.8+ recommended
- Dependencies: see `requirements.txt` (modern_robotics, numpy, pandas, tqdm)

## Installation
Create and activate a virtual environment, then install dependencies from `requirements.txt`.

Linux / macOS
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Note:depending on your system you may have to use pyhton3 instead of python.

## Usage
Run the example script from this folder:

```bash
python3 project.py
# or, when installed as a module
python3 -m project
```

Expected output: `simulation1.csv` and/or `simulation2.csv` containing one row per time step with columns such as `time, theta1, theta2, ..., thetaN`.

## API (public functions)
- `simulate(thetalist, dthetalist, tau, g, Ftip, Mlist, Glist, Slist, dt, max_iterations)`
  - Parameters: describe types and meanings (e.g., `thetalist`: list[float] initial joint angles; `tau`: list[float] actuator torques; `g`: gravity vector; `dt`: time step; `max_iterations`: number of steps)
  - Returns: list of joint configurations over time and writes CSV file(s).

- `Range_kutta4_step(theta, dtheta, tau, g, Ftip, Mlist, Glist, Slist)`
  - Performs a single RK4 integration step. Internally uses `mr.ForwardDynamics` to compute accelerations and `mr.EulerStep` for intermediate state updates.

Add more detailed parameter and return type documentation in the code docstrings for clarity.

## Main program flow
1. Define robot parameters: `Glist`, `Mlist`, `Slist`, initial `thetalist`, `dthetalist`, gravity `g`, external wrench `Ftip`, and torques `tau`.
2. Set simulation parameters: time step `dt` and `max_iterations`.
3. Call `simulate(...)` to run the simulation and produce CSV output.

## Output files
- `simulation1.csv`: joint positions for exercise 1 (columns: `time, theta1, theta2, ..., thetaN`).
- `simulation2.csv`: joint positions for exercise 2.
