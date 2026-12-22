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


def test_targeted_split_preserves_periodic_graph():
    import numpy as np
    from examples.periodic_ge_finite_strain import _model, _split_family
    from fibernet.sim.homogenization import homogenize_periodic_frame

    graph, shifts, materials, records, _ = _model()
    ref=homogenize_periodic_frame(graph,np.eye(3),shifts,length_unit="mm",material_override=materials)
    for axis in (0,1):
        g,s,m=_split_family(graph,shifts,materials,records,axis)
        assert len(g.edges)*8 == 256
        assert set(graph.edges) <= set(g.edges)
        assert len(g.nodes) == len(graph.nodes)+8
        got=homogenize_periodic_frame(g,np.eye(3),s,length_unit="mm",material_override=m)
        np.testing.assert_allclose(got.stiffness,ref.stiffness,rtol=1e-7,atol=1e-7)
