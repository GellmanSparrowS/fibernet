"""Validate the source-only crossed-contact thermomechanical example."""

import json
import subprocess
import sys

import numpy as np
from examples.crossing_contact_thermal import (
    _MODULUS_PA,
    _LENGTH_M,
    _RADIUS_M,
    _SITES_M,
    run,
    _beam_compliance,
)


def green(s, t, length, ei):
    # Independent continuum solution: solve two right-clamp conditions after integrating EI y'''' = delta(x-t).
    v = s / length
    z = t / length
    cc = np.linalg.solve(
        [[1.0, 1.0], [2.0, 3.0]], [-((1 - z) ** 3) / 6.0, -((1 - z) ** 2) / 2.0]
    )
    return length**3 / ei * (cc @ [v * v, v**3] + max(v - z, 0.0) ** 3 / 6.0)


def oracle(mat):
    second_moment_m4 = np.pi / 4 * _RADIUS_M**4
    C = np.array(
        [
            [
                green(
                    _SITES_M[i], _SITES_M[j], _LENGTH_M[0], mat[0] * second_moment_m4[0]
                )
                for j in range(2)
            ]
            for i in range(2)
        ]
    )
    for i in range(2):
        C[i, i] += green(
            _SITES_M[2 + i],
            _SITES_M[2 + i],
            _LENGTH_M[i + 1],
            mat[i + 1] * second_moment_m4[i + 1],
        )
    return C


def test_native_compliance_against_clamped_continuum():
    # Independent clamped Euler–Bernoulli responses; shared port is not diagonal.
    C, K, B = _beam_compliance(2, _MODULUS_PA, np.eye(3))
    np.testing.assert_allclose(C, oracle(_MODULUS_PA), rtol=1e-9)
    f = np.array([1e-9, 2e-9])
    u = np.linalg.solve(K, B @ f)
    np.testing.assert_allclose(u @ K @ u, f @ C @ f, rtol=1e-9)


def test_ids_orientation_and_cli():
    p = subprocess.run(
        [sys.executable, "-B", "-m", "examples.crossing_contact_thermal"],
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    normal = json.loads(p.stdout)
    reverse = run(reverse=True)
    for key in normal:
        if key.endswith("_order"):
            assert normal[key] == reverse[key]
        elif isinstance(normal[key], dict):
            for field in normal[key]:
                np.testing.assert_allclose(
                    normal[key][field], reverse[key][field], rtol=1e-9, atol=0.0
                )
        else:
            np.testing.assert_allclose(normal[key], reverse[key], rtol=1e-12)
    assert normal["interface_order"] == ["first_crossing", "second_crossing"]
    assert normal["temperature_order"] == [
        "shared_beam_first",
        "shared_beam_second",
        "upper_beam_first",
        "upper_beam_second",
    ]
    assert normal["second_onset_s"] > normal["independent_second_onset_s"]
    assert normal["midpoint_gap_m"][1] > 1e-9 and normal["midpoint_force_N"][1] == 0
    assert normal["independent_midpoint_force_N"][1] > 0
    # A positive background transfers heat even before mechanical closure.
    coupled = normal["coupled_at_onset"]
    independent = normal["independent_at_onset"]
    assert coupled["interface_heat_J"][1] > 0.0
    assert independent["temperature_K"][3] - coupled["temperature_K"][3] > 3.0


def test_refining_thermal_steps_keeps_timing_and_excess_heating():
    coarse = run()
    fine = run(max_step_s=0.125e-6)
    assert fine["second_onset_s"] == coarse["second_onset_s"]
    assert fine["independent_second_onset_s"] == coarse["independent_second_onset_s"]
    for key in ("coupled_at_onset", "independent_at_onset"):
        np.testing.assert_allclose(
            fine[key]["temperature_K"], coarse[key]["temperature_K"], rtol=0, atol=0.012
        )
        np.testing.assert_allclose(
            fine[key]["interface_heat_J"],
            coarse[key]["interface_heat_J"],
            rtol=0,
            atol=3e-12,
        )
    assert (
        fine["independent_at_onset"]["temperature_K"][-1]
        - fine["coupled_at_onset"]["temperature_K"][-1]
        > 3.0
    )
