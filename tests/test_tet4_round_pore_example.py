import json
import math
from importlib import import_module

import pytest
from fibernet.core.structure_graph import StructureGraph

from fibernet.examples import tet4_round_pore as example


def test_round_pore_help_does_not_compute(capsys, monkeypatch):
    monkeypatch.setattr(example, "_make_domains", lambda *_: pytest.fail("help meshed geometry"))
    with pytest.raises(SystemExit) as exc:
        example.main(["--help"])
    assert exc.value.code == 0 and "--graph" in capsys.readouterr().out


def test_graph_topology_and_undeclared_crossings():
    for name, counts in (("reference", (16, 18)), ("extra-crosslink", (18, 21))):
        g = example._scaffold_graph(name)
        assert (g.num_nodes, g.num_edges) == counts
        assert len(example._round_graph_cylinders(g)) == counts[1]
    g = StructureGraph(dimension=3)
    a, b, c, d = (g.add_node(p) for p in ((0., 0., 0.), (1., 1., 0.),
                                          (0., 1., 0.), (1., 0., 0.)))
    g.add_edge(a, b, radius=.05)
    g.add_edge(c, d, radius=.05)
    with pytest.raises(ValueError, match="without a shared graph node"):
        example._round_graph_cylinders(g)


def test_graph_choice_is_validated_before_meshing(monkeypatch):
    monkeypatch.setattr(example, "_make_domains", lambda *a, **k: pytest.fail("invalid input meshed"))
    with pytest.raises(ValueError, match="graph_variant"):
        example.compare_round_pore(graph_variant="custom")


def test_round_pore_native_standard_remesh_and_solve(capsys):
    for name in ("gmsh", "ngsolve", "pyamg"):
        try:
            import_module(name)
        except (OSError, ImportError):
            pytest.skip("optional Gmsh, NGSolve and PyAMG providers required")
    example.main(["--dc"])
    r = json.loads(capsys.readouterr().out)
    assert r["tier"] == "standard"
    assert r["shared_cad_surfaces"] == 14
    assert 1500 < r["solid_tetrahedra"] < 9200
    assert 7000 < r["pore_tetrahedra"] < 20000
    assert .90 < r["solid_mesh_volume_mm3"] / r["solid_CAD_volume_mm3"] < 1.
    assert 0.04 < r["grip_reaction_N"] < .12
    assert r["grip_stroke_m"] == 2e-6
    assert -4e-4 < r["relative_flow_change"] < -1e-4
    a,b=r["before"],r["after"]
    assert math.isclose(r["relative_flow_change"],b["flow_m3_s"]/a["flow_m3_s"]-1.)
    for q in (a,b):
        assert q["cap_outward_flow_m3_s"][0] < 0. < q["cap_outward_flow_m3_s"][1]
        assert q["cap_mass_relative_error"] < 1e-7
        assert q["pressure_work_relative_error"] < 1e-7
    dc = r["solid_dc"]
    assert dc["voltage_drop_V"] == .001 and dc["conductivity_S_per_m"] == 1000.
    assert .0008 < dc["relative_resistance_change"] < .0013
    assert math.isclose(dc["log_resistance_change"], dc["log_resistance_linear_prediction"], rel_tol=.005)
    for case in (dc["before"], dc["after"]):
        assert case["terminal_current_relative_error"] < 1e-8
        assert case["terminal_power_relative_error"] < 1e-8
        assert math.isclose(case["resistance_ohm"] * case["current_A"], .001, rel_tol=1e-10)
