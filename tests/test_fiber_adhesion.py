"""Run the contact cases with the native core's standard arithmetic environment."""
import os
from pathlib import Path
import subprocess
import sys


def test_adhesion_contract_in_fresh_process(tmp_path):
    # Other native backends loaded by repository-wide conftest can enable
    # flush-to-zero on the current thread. Never disable the solver's witness
    # or alter the caller's numerical mode to make these cases pass.
    test_dir = Path(__file__).resolve().parent
    source = test_dir.parent
    cases = [
        test_dir / "_fiber_adhesion_cases.py",
        test_dir / "_fiber_adhesion_free_flight_cases.py",
        test_dir / "_fiber_adhesion_edge_work_cases.py",
        test_dir / "_fiber_adhesion_broadphase_cases.py",
        test_dir / "_fiber_adhesion_junction_cases.py",
        test_dir / "_strand_law_cases.py",
        test_dir / "_strand_graph_cases.py",
        test_dir / "_strand_integrator_cases.py",
    ]
    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env.pop("PYTEST_ADDOPTS", None)
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] += os.pathsep + str(source)
    else:
        env["PYTHONPATH"] = str(source)
    run = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "--noconftest", "-o", "addopts=", "-q", *map(str, cases)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90,
    )
    assert run.returncode == 0, run.stdout + run.stderr
