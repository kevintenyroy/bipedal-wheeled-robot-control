"""
run_all.py - reproduces every number, figure and animation of the project.

    python run_all.py path/to/robot.STEP          # full pipeline (about 6 min)
    python run_all.py --skip-cad                  # reuse params.json / silhouette.json

Order: CAD mass properties -> CAD render/silhouette -> analysis -> simulations
       -> animation -> numbers.tex (macros used by the report)
"""
import os
import sys
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)


if __name__ == "__main__":
    if "--skip-cad" not in sys.argv:
        step = sys.argv[1]
        run("cad_mass_properties.py", step, HERE)
        run("cad_render.py", step)
    run("analysis.py")
    run("simulate.py")
    run("animate.py")
    run("export_numbers.py")
    print("done - figures in ../figures, results in ../results")
