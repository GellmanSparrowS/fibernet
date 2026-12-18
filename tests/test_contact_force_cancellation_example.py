# SPDX-License-Identifier: MIT
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def test_opposite_contacts_cancel_only_in_the_resultant(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    run = subprocess.run([sys.executable, "-B", "-m", "examples.contact_force_cancellation"],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=45)
    assert run.returncode == 0, run.stdout + run.stderr
    cases = json.loads(run.stdout)
    coarse = cases["symmetric_coarse"]
    fine = cases["symmetric_fine"]
    control = cases["one_contact_fine"]
    for case in cases.values():
        assert [int(x["edge_id"]) for x in case["edges"]] == [
            2**53 + i for i in (151, 158, 169, 180)
        ]
        assert case["peak_replay_residual_N"] < 1e-23
        assert all(x["active_samples"] == 0 for x in case["edges"][2:])

    assert coarse["minimum_saved_gap_m"] > 0.
    assert all(x["active_samples"] == 0 for x in coarse["edges"])
    assert fine["minimum_saved_gap_m"] < 0.
    a, b = fine["edges"][:2]
    assert a["active_samples"] == b["active_samples"] >= 3
    assert a["force_norm_integral_N_s"] > 0.
    assert math.isclose(a["force_norm_integral_N_s"], b["force_norm_integral_N_s"], rel_tol=1e-10)
    assert fine["peak_resultant_N"] < 1e-10 * a["peak_force_norm_N"]

    a, b = control["edges"][:2]
    assert a["active_samples"] >= 3 and b["active_samples"] == 0
    assert math.isclose(control["peak_resultant_N"], a["peak_force_norm_N"], rel_tol=1e-8)
