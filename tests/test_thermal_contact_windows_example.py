"""Check thermal window replay against an independent six-volume reference."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.linalg import expm

def test_thermal_contact_windows(tmp_path):
    # The two extra state rows integrate signed heat into the receiver.
    y = np.r_[np.array([336., 339., 341., 313., 315., 319.]) - 300., [0., 0.]]
    for us, ga, gb in [(9, 0., 0.), (6, 2e-7, 0.), (10, 0., 0.),
                       (6, 0., 2e-7), (69, 0., 0.)]:
        A = np.zeros((8, 8))
        for i, j, g in [(0, 1, 1e-7), (1, 2, 1e-7), (3, 4, 1e-7),
                        (4, 5, 1e-7), (0, 3, ga), (2, 5, gb)]:
            A[i, j] += g/8e-12
            A[j, i] += g/8e-12
            A[i, i] -= g/8e-12
            A[j, j] -= g/8e-12
        A[6, [0, 3]] = [ga/8e-12, -ga/8e-12]
        A[7, [2, 5]] = [gb/8e-12, -gb/8e-12]
        y = expm(A*us*1e-6) @ y
    reference = y[-2:]*8e-12
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root)}

    def replay(*args):
        return json.loads(subprocess.run(
            [sys.executable, *args], cwd=tmp_path, env=env, check=True,
            capture_output=True, text=True, timeout=60,
        ).stdout)

    coarse = replay("-c", "import json; from examples.thermal_contact_windows import "
                    "run_example; print(json.dumps(run_example(8)))")["resolved"]["interface_heat_J"]
    results = replay("-m", "examples.thermal_contact_windows")
    resolved = results["resolved"]["interface_heat_J"]
    np.testing.assert_allclose(resolved, reference, rtol=.005, atol=0.)
    assert np.all(np.abs(resolved-reference) < np.abs(coarse-reference))
    assert results["endpoints_only"]["interface_heat_J"] == [0., 0.]
    assert sum(results["dwell_averaged"]["interface_heat_J"]) > 1.02*sum(resolved)
    for row in results.values():
        np.testing.assert_allclose(sum(row["interface_heat_J"]),
                                   row["receiver_energy_change_J"], atol=1e-21, rtol=0.)
        assert abs(row["total_energy_change_J"]) < 1e-21
