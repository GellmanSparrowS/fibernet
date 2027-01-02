"""Check point-junction fracture without an unrelated native runtime's FP mode."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("case", [
    "test_coarse_spurious_break_is_unresolved_not_label",
    "test_finer_subcritical_and_supercritical_agree",
])
def test_fracture_event_classification_in_fresh_process(case, tmp_path):
    # The full Windows suite initializes native backends that can enable
    # flush-to-zero. Keep the solver's gradual-underflow witness unchanged,
    # and execute each original physical assertion in a clean interpreter.
    test_dir = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env.pop("PYTEST_ADDOPTS", None)
    source = str(test_dir.parent)
    env["PYTHONPATH"] = (env["PYTHONPATH"] + os.pathsep if env.get("PYTHONPATH") else "") + source
    target = str(test_dir / "_audit_second_review_fracture_cases.py") + "::" + case
    run = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "--noconftest", "-o", "addopts=", "-q", target],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 passed" in run.stdout, run.stdout + run.stderr
