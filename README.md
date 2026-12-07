# MAE 506 project: bipedal wheeled robot, single common wheel-speed input

Python code for every model, analysis, controller, simulation, figure and animation in
the analysis PDF.

## Setup

```
pip install -r requirements.txt
```
On Linux, gmsh needs `libGLU` (`apt install libglu1-mesa`). `ffmpeg` on the PATH is optional (MP4 export).

## Run everything

```
python run_all.py path/to/Z_o_enie1.STEP      # full pipeline, about 6 minutes
python run_all.py --skip-cad                  # reuse params.json and silhouette.json, about 4 minutes
```
Figures (PDF + PNG) go to `../figures`, numbers to `../results`, LaTeX macros to `../report`.
You can also run single steps, e.g. `python analysis.py` or `python simulate.py --fast`.

## Files

| File | What it does |
|---|---|
| `cad_mass_properties.py` | Imports the STEP, gives every solid a mass (datasheet values for bought parts, densities for the rest), lumps the robot into body + wheels. Writes `params.json`, `mass_table.csv`. |
| `cad_render.py` | Renders the CAD (isometric and side views), builds the 2D silhouette used by the animation (`silhouette.json`). |
| `model.py` | `Params`, nonlinear design model (`design_rhs`), analytic linearization (`linear_model`), transfer functions, truth model (`truth_rhs`: 2-DOF Lagrangian + FOC speed PI with torque limit). |
| `controllers.py` | Controllability/observability matrices, CCF, Gramians, Bass-Gura, tracking gain G, LQR, integral LQR, observers, margins. |
| `design.py` | All design choices in one place (poles, LQR weights, observer noise, sensor specs, 200 Hz rate). Change these to retune. |
| `analysis.py` | Stability, Lyapunov, phase portraits, TFs, root locus, controllability, observability, minimal realizations, fundamental limitation, gains and margins. |
| `simulate.py` | Scenarios S1 to S8 on the truth model with a 200 Hz discrete controller. |
| `animate.py` | MP4/GIF of the implementation test drawn with the CAD silhouette, plus snapshot figure. |
| `export_numbers.py` | Writes `../report/numbers.tex` and `masstable.tex`, so the report numbers always match the code. |
| `plotstyle.py` | Shared plot style. |

## Conventions

* Input `u = n_c` = commanded common wheel speed in **rpm**, relative to the body (what the hub-motor FOC driver regulates).
* Output `y = x` = forward position in m.
* State `s = [x, v, theta, omega]`; theta is pitch from vertical, positive = leaning forward, measured from the balanced pose (the CAD pose is 7.8 deg behind it).
* CAD frame: X = wheel axle, Y = up, +Z = forward.

## Main assumptions (edit in `cad_mass_properties.py` / `model.py`)

* Hub wheel 3.6 kg each, RMD-X8 0.71 kg, battery 1.05 kg, PC 1.0 kg, printed PLA at 700 kg/m^3 effective.
* Speed-loop time constant 50 ms, wheel speed limit 350 rpm, torque limit 24 N m (both motors).
* IMU pitch noise 0.2 deg, Hall odometry 90 counts per wheel revolution.
