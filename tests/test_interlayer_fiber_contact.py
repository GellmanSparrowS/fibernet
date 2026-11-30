"""Run the contact cases with the native core's standard arithmetic environment."""
import os
from pathlib import Path
import subprocess
import sys


def test_interlayer_contact_in_fresh_process(tmp_path):
    # Other native backends loaded by repository-wide conftest can enable
    # flush-to-zero on the current thread. Never disable the solver's witness
    # or alter the caller's numerical mode to make these cases pass.
    cases = Path(__file__).with_name("_interlayer_fiber_contact_cases.py").resolve()
    source = cases.parents[1]
    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] += os.pathsep + str(source)
    else:
        env["PYTHONPATH"] = str(source)
    run = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "--noconftest", "-o", "addopts=", "-q", str(cases)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90,
    )
    assert run.returncode == 0, run.stdout + run.stderr
