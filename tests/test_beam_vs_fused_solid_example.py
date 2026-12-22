"""The delivered CLI uses the public Tet4 solver and strict force/work checks."""
import json
import subprocess
import sys

import numpy as np
import pytest


def test_public_amg_whole_network_fixture():
    for provider in ("netgen.occ", "pyamg"):
        pytest.importorskip(provider)
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "examples.beam_vs_fused_solid", "--radius-mm", "0.35"],
        check=True, capture_output=True, text=True, timeout=120,
    )
    beam, solid = (json.loads(line) for line in proc.stdout.splitlines())
    assert beam["kind"] == "beam"
    assert solid["solver"] == "fibernet-amg-cg"
    assert 0 < solid["tet"] <= 60000
    assert beam["stroke_m"] == solid["stroke_m"] == 1.8e-6
    for row in (beam, solid):
        assert row["force_N"] > 0
        np.testing.assert_allclose(row["energy_J"], .5*row["force_N"]*row["stroke_m"],
                                   rtol=1.e-7, atol=0.)
    assert 1.3 < solid["force_ratio"] < 2.0
