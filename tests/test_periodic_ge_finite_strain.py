import json
import subprocess
import sys

import pytest


def test_native_finite_strain_cli():
    provider = pytest.importorskip("exudyn")
    if provider.__version__ != "1.14.6":
        pytest.skip("periodic GE requires qualified Exudyn 1.14.6")
    options = ["-O"] if sys.flags.optimize else []
    proc = subprocess.run([sys.executable,*options,"-B","-m","examples.periodic_ge_finite_strain"],
                          check=True,capture_output=True,text=True,timeout=120)
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [row["mode"] for row in rows] == ["axial","simple_shear"]
    assert all(row["subdivisions"] == 4 and row["strain"] == .03 for row in rows)
    for row in rows:
        assert row["EB_Pa"] > row["Timoshenko_Pa"] > 0.
        assert row["energy_density_J_m3"] > 0. and row["centered_tangent_Pa"] > 0.
        assert row["work_relative"] < 1e-3
        assert row["translation_error_m"] < 1e-14 and row["rotation_error"] < 1e-10
        assert row["angular_balance_Pa"] < 1e-5
    assert rows[1]["secant_vs_tangent"] > rows[0]["secant_vs_tangent"] > 0.
