"""Synthetic checks for finite-chord transfer and native impact replay."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from examples.impact_thermal_replay import _weights


def test_finite_chord_weights():
    a = np.array([0., 0., 0.])
    b = np.array([4., 0., 0.])
    c = np.array([1., 3., 0.])
    r = np.sqrt(13.)
    # The supported interval is [0, 3]. Integrate 1 - x/4 and x/4 explicitly.
    expected = [15/8, 9/8]
    np.testing.assert_allclose(_weights(a, b, c, r), expected, rtol=0., atol=1e-14)
    np.testing.assert_allclose(_weights(b, a, c, r), expected[::-1], rtol=0., atol=1e-14)
    for radius in (2., 3.):
        np.testing.assert_array_equal(_weights(a, b, c, radius), [0., 0.])
    frac = 3/8
    split = a + frac * (b - a)
    left, mid1 = _weights(a, split, c, r)
    mid2, right = _weights(split, b, c, r)
    loads = [left + (1 - frac)*(mid1 + mid2), right + frac*(mid1 + mid2)]
    np.testing.assert_allclose(loads, expected, rtol=0., atol=1e-14)


def test_native_impact_thermal_replay(tmp_path):
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-m", "examples.impact_thermal_replay"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True, text=True, check=True, timeout=90,
    )
    data = json.loads(completed.stdout)
    assert data["nodes"] == 24 and data["fiber_edges"] == 48
    core, other = [data[k] for k in ("core", "redistributed")]
    for case in (core, other):
        heat = case["heat_into_web_J"]
        assert heat > 0
        np.testing.assert_allclose(heat, case["web_energy_change_J"], atol=1e-12, rtol=1e-8)
        assert abs(case["total_energy_change_J"]) < 1e-12
        assert int(case["peak_node_id"]) > 2**53
        assert 0 < case["peak_time_s"] <= .003
    np.testing.assert_allclose(core["heat_into_web_J"], other["heat_into_web_J"], rtol=.03)
    assert 0 < other["peak_added_temperature_K"] < .8 * core["peak_added_temperature_K"]
    assert core["peak_node_id"] != other["peak_node_id"]
