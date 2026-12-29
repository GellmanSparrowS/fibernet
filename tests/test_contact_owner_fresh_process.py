"""Preserve arithmetic-domain tests in an isolated standard core process."""
import os
from pathlib import Path
import subprocess
import sys

def test_contact_owners_in_fresh_process(tmp_path):
    test_dir = Path(__file__).resolve().parent
    source = test_dir.parent
    cases = [test_dir / "_interlayer_friction_cases.py",
             test_dir / "_planar_fiber_contact_owner_cases.py"]
    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env.pop("PYTEST_ADDOPTS", None)
    paths = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (paths + os.pathsep if paths else "") + str(source)
    run = subprocess.run([sys.executable, "-B", "-m", "pytest", "--noconftest",
                          "-o", "addopts=", "-q", *map(str, cases)],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90)
    assert run.returncode == 0, run.stdout + run.stderr
