"""Reconstruct the two-stage pure-water run from the archived thermal kernels."""
from pathlib import Path
import subprocess
import sys

first = Path("cylinder_icing_2d_water_175um")
options = ["--fluid", "water", "--flow-coupling", "gray", "--initial-profile", "phase-tanh",
           "--mach-limit", "0.3", "--contour-interval", "1000", "--checkpoint-interval", "30000"]
subprocess.run([sys.executable, str(first / "run.py"), *options, "--steps", "3750000",
                "--tag", "water_74min", "--field-steps", "60000", "600000", "2280000", "3600000"], check=True)
restart = first / "results/water_74min/checkpoint.npz"
subprocess.run([sys.executable, "recovery/run.py", *options, "--steps", "4440000",
                "--tag", "recovery_guarded", "--resume", str(restart.resolve()),
                "--field-steps", "4440000"], check=True)
