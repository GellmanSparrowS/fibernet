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
    example.main(["--dc", "--match-reference-flow"])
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
    equal_flow = r["matched_reference_flow"]
    assert equal_flow["target_axial_flow_m3_s"] == a["flow_m3_s"]
    assert equal_flow["loaded"]["pressure_drop_Pa"] > r["pressure_drop_Pa"]
    assert equal_flow["loaded"]["pumping_power_W"] > equal_flow["reference"]["pumping_power_W"]
    assert math.isclose(equal_flow["relative_pumping_power_change"],
                        a["flow_m3_s"] / b["flow_m3_s"] - 1., rel_tol=1e-10)
    for q in (a,b):
        assert q["cap_outward_flow_m3_s"][0] < 0. < q["cap_outward_flow_m3_s"][1]
        assert q["cap_mass_relative_error"] < 1e-7
        assert q["pressure_work_relative_error"] < 1e-7
    dc = r["solid_dc"]
    assert "finite_geometry_power" not in dc
    assert dc["voltage_drop_V"] == .001 and dc["conductivity_S_per_m"] == 1000.
    assert .0008 < dc["relative_resistance_change"] < .0013
    assert math.isclose(dc["log_resistance_change"], dc["log_resistance_linear_prediction"], rel_tol=.005)
    for case in (dc["before"], dc["after"]):
        assert case["terminal_current_relative_error"] < 1e-8
        assert case["terminal_power_relative_error"] < 1e-8
        assert math.isclose(case["resistance_ohm"] * case["current_A"], .001, rel_tol=1e-10)


def test_round_field_archive_path_preflight(tmp_path, monkeypatch):
    monkeypatch.setattr(example, "_make_domains", lambda *a, **k: pytest.fail("invalid output meshed"))
    with pytest.raises(ValueError, match=r"\.zip"):
        example.compare_round_pore(field_archive=tmp_path / "wrong.vtu")
    existing = tmp_path / "existing.zip"
    existing.write_bytes(b"already here")
    with pytest.raises(FileExistsError):
        example.compare_round_pore(field_archive=existing)
    assert existing.read_bytes() == b"already here"


def _quadratic_vtu_cap_flux(mesh, x, outward):
    """Integrate the exported P2 velocity on a planar x-cap in SI units."""
    import numpy as np

    cells = mesh.cells[0].data
    endpoints = np.array(((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)))
    mids = {frozenset(pair): i + 4 for i, pair in enumerate(endpoints)}
    velocity = mesh.point_data["velocity_m_s"]
    contributions = []
    for face in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        corner = cells[:, face]
        points = mesh.points[corner]
        on_cap = np.all(np.abs(points[:, :, 0] - x) <= 1e-13, axis=1)
        points = points[on_cap]
        midpoint_slots = (mids[frozenset(face[:2])], mids[frozenset(face[1:])],
                          mids[frozenset((face[0], face[2]))])
        tri_velocity = velocity[cells[on_cap][:, midpoint_slots], 0]
        area = np.linalg.norm(np.cross(points[:, 1] - points[:, 0],
                                       points[:, 2] - points[:, 0]), axis=1) / 2
        # P2 triangle corner basis functions integrate to zero; each edge
        # midpoint basis integrates to one third of the face area.
        contributions.extend(area * tri_velocity.mean(axis=1))
    assert contributions
    return outward * math.fsum(contributions)


def test_round_field_archive_native(tmp_path, capsys):
    import hashlib
    from zipfile import ZipFile

    import numpy as np

    for name in ("gmsh", "ngsolve", "pyamg", "meshio"):
        try:
            import_module(name)
        except (OSError, ImportError):
            pytest.skip(f"optional provider {name} required")
    meshio = import_module("meshio")
    target = tmp_path / "matched.zip"
    example.main(["--graph", "extra-crosslink", "--dc", "--attribute-dc",
                  "--reuse-initial-guess", "--attribute-flow", "--fields", str(target)])
    summary = json.loads(capsys.readouterr().out)
    work = summary["flow_geometry_power"]
    assert work["closure_relative_to_state_work"] < 1e-8
    expect = summary["pressure_drop_Pa"] * (summary["after"]["flow_m3_s"] - summary["before"]["flow_m3_s"])
    assert math.isclose(work["change_W"], expect, rel_tol=1e-7)
    assert math.isclose(work["viscous_operator_change_W"] + work["pressure_divergence_change_W"],
                        work["cell_sum_W"], rel_tol=1e-10)
    with ZipFile(target) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert (manifest["schema_version"], manifest["coordinate_unit"]) == (1, "m")
        assert manifest["summary"] == summary
        assert set(archive.namelist()) == {"manifest.json", *manifest["files"]}
        assert set(manifest["files"]) == {f"{state}-{domain}.vtu"
                                        for state in ("reference", "deformed")
                                        for domain in ("solid", "pore")}
        for name, meta in manifest["files"].items():
            data = archive.read(name)
            assert meta == dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            (tmp_path / name).write_bytes(data)
    for domain in ("solid", "pore"):
        a, b = [meshio.read(tmp_path / f"{state}-{domain}.vtu")
                for state in ("reference", "deformed")]
        np.testing.assert_array_equal(a.cells[0].data, b.cells[0].data)
        assert not np.array_equal(a.points, b.points)
        if domain == "solid":
            np.testing.assert_array_equal(a.point_data["node_id"], b.point_data["node_id"])
            np.testing.assert_array_equal(a.cell_data["cell_id"][0], b.cell_data["cell_id"][0])
            assert not np.any(a.point_data["displacement_m"])
            np.testing.assert_allclose(a.points + b.point_data["displacement_m"],
                                       b.points, rtol=0, atol=1e-18)
            assert "geometry_power_change_W" not in a.cell_data
            attribution = summary["solid_dc"]["finite_geometry_power"]
            watts = b.cell_data["geometry_power_change_W"][0]
            assert watts.shape == (summary["solid_tetrahedra"],)
            assert attribution["closure_relative_to_state_power"] < 1e-9
            assert math.isclose(watts.sum(), attribution["change_W"], rel_tol=1e-7)
            assert math.isclose(sum(q["change_W"] for q in attribution["by_material_W"]),
                                attribution["cell_sum_W"], rel_tol=1e-10)
            for mesh, state in ((a, "before"), (b, "after")):
                assert mesh.cells[0].type == "tetra"
                current = mesh.cell_data["current_density_A_per_m2"][0]
                assert current.shape == (summary["solid_tetrahedra"], 3)
                tet = mesh.points[mesh.cells[0].data]
                volume = np.abs(np.linalg.det(tet[:, 1:] - tet[:, :1])) / 6
                watts_from_current = np.sum(current * current, axis=1) * volume
                watts_from_current /= summary["solid_dc"]["conductivity_S_per_m"]
                np.testing.assert_allclose(watts_from_current, mesh.cell_data["joule_power_W"][0],
                                           rtol=1e-9, atol=1e-22)
                assert math.isclose(mesh.cell_data["joule_power_W"][0].sum(),
                                    summary["solid_dc"][state]["joule_power_W"], rel_tol=1e-10)
        else:
            for mesh, state in ((a, "before"), (b, "after")):
                assert mesh.cells[0].type == "tetra10"
                xmin, xmax = mesh.points[:, 0].min(), mesh.points[:, 0].max()
                fluxes = [_quadratic_vtu_cap_flux(mesh, x, sign)
                          for x, sign in ((xmin, -1.), (xmax, 1.))]
                np.testing.assert_allclose(fluxes, summary[state]["cap_outward_flow_m3_s"],
                                           rtol=1e-9, atol=0.)
                assert mesh.point_data["velocity_m_s"].shape == mesh.points.shape
                assert np.any(mesh.point_data["velocity_m_s"])
                pressure = mesh.point_data["pressure_Pa"]
                assert pressure.shape == (len(mesh.points),) and np.ptp(pressure) > 0.
                cells = mesh.cells[0].data
                pairs = np.array([[0,1], [1,2], [2,0], [0,3], [1,3], [2,3]])
                np.testing.assert_allclose(pressure[cells[:, 4:]],
                                           pressure[cells[:, pairs]].mean(axis=2),
                                           rtol=0, atol=1e-15)
            field_name = "geometry_pumping_power_change_W"
            assert field_name not in a.cell_data
            contributions = b.cell_data[field_name][0]
            assert contributions.shape == (summary["pore_tetrahedra"],)
            assert contributions.min() < 0. < contributions.max()
            assert math.isclose(math.fsum(contributions), work["cell_sum_W"], rel_tol=1e-10)
            from fibernet.analysis.stokes_cap_flux import audit_saved_stokes

            checked = audit_saved_stokes(tmp_path / "deformed-pore.vtu")
            assert math.isclose(checked["x_max"]["outward_flow_m3_s"],
                                summary["after"]["flow_m3_s"], rel_tol=1e-8)
            np.testing.assert_array_equal(a.point_data["source_node_ids"], b.point_data["source_node_ids"])
            np.testing.assert_array_equal(a.cell_data["source_cell_id"][0], b.cell_data["source_cell_id"][0])


def test_round_field_archive_failed_write_leaves_no_file(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from fibernet.examples._round_pore_fields import write_field_archive
    from fibernet.sim import tet4_open_stokes

    def stop(path, field, *, include_pressure=False, geometry_pumping_power_change_W=None):
        assert include_pressure
        path.write_bytes(b"incomplete output")
        raise OSError("injected write failure")

    monkeypatch.setattr(tet4_open_stokes, "write_open_stokes_velocity_vtu", stop)
    with pytest.raises(OSError, match="injected write failure"):
        write_field_archive(tmp_path / "lost.zip", None, None, None,
                            [SimpleNamespace(quadratic_velocity=None)], None, {})
    assert not list(tmp_path.iterdir())


def test_material_profile_is_validated_before_meshing(monkeypatch):
    monkeypatch.setattr(example, "_make_domains", lambda *a, **k: pytest.fail("invalid profile meshed"))
    for value in (True, ["uniform"], "arbitrary"):
        with pytest.raises(ValueError, match="material_profile"):
            example.compare_round_pore(material_profile=value)


def test_material_profile_uses_same_native_mesh_and_dc(capsys):
    for name in ("gmsh", "ngsolve", "pyamg"):
        try:
            import_module(name)
        except (OSError, ImportError):
            pytest.skip(f"optional provider {name} required")
    results = []
    for profile in ("uniform", "soft-left", "soft-right"):
        example.main(["--graph", "reference", "--materials", profile, "--dc", "--reuse-initial-guess"])
        results.append(json.loads(capsys.readouterr().out))
    u, l, r = results
    keys = ("solid_tetrahedra", "pore_tetrahedra", "shared_cad_surfaces", "solid_CAD_volume_mm3")
    assert all(v[k] == u[k] for k in keys for v in (l,r))
    for run, profile, expected in zip(results, ("uniform","soft-left","soft-right"),
                                      ((1e9,1e9),(.5e9,1e9),(1e9,.5e9))):
        materials = run["materials"]
        assert materials["profile"] == profile and materials["interface_x_m"] == .0015
        assert [q["material_id"] for q in materials["regions"]] == [1,2]
        assert tuple(q["young_modulus_Pa"] for q in materials["regions"]) == expected
        assert sum(q["tetrahedra"] for q in materials["regions"]) == run["solid_tetrahedra"]
        assert all(q["tetrahedra"] > 1000 for q in materials["regions"])
        assert math.isclose(run["solid_dc"]["before"]["resistance_ohm"],
                            u["solid_dc"]["before"]["resistance_ohm"], rel_tol=1e-9)
        for state in ("before","after"):
            assert run[state]["cap_mass_relative_error"] < 1e-8
            assert run[state]["pressure_work_relative_error"] < 1e-8
            assert run["solid_dc"][state]["terminal_current_relative_error"] < 1e-8
            assert run["solid_dc"][state]["terminal_power_relative_error"] < 1e-8
    assert all(.64 < v["grip_reaction_N"]/u["grip_reaction_N"] < .70 for v in (l,r))


def test_grip_force_input_validation(monkeypatch):
    monkeypatch.setattr(example, "_make_domains", lambda *a, **k: pytest.fail("invalid force meshed"))
    for x in (True, "0.06", []):
        with pytest.raises(TypeError, match="grip_force_N"):
            example.compare_round_pore(grip_force_N=x)
    for x in (0., -2., 2., float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="grip_force_N"):
            example.compare_round_pore(grip_force_N=x)


def test_grip_force_outside_small_motion(monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    ids = np.array([1, 2], dtype=np.uint64)
    held = np.array([True, False])
    pulled = np.logical_not(held)
    calls = []

    def solve(solid, **kw):
        calls.append(kw["prescribed_displacements_m_by_id"])
        return SimpleNamespace(node_ids=ids, reaction_N=np.array([[-.04, 0., 0.], [.04, 0., 0.]]))

    monkeypatch.setattr(example, "solve_static_tet4", solve)
    with pytest.raises(ValueError, match="stroke outside"):
        example._solve_grip(SimpleNamespace(node_ids=ids), held, pulled, .2)
    assert calls == [{2: {"x": 2e-6}}]


def test_grip_equal_force_native_profiles(capsys):
    for name in ("gmsh", "ngsolve", "pyamg"):
        try:
            import_module(name)
        except (OSError, ImportError):
            pytest.skip(f"optional provider {name} required")
    cases = []
    for profile in ("uniform", "soft-left"):
        example.main(["--graph", "reference", "--materials", profile, "--dc",
                      "--reuse-initial-guess", "--grip-force-n", ".06"])
        cases.append(json.loads(capsys.readouterr().out))
    a, b = cases
    for q in cases:
        assert q["target_grip_force_N"] == .06
        assert math.isclose(q["grip_reaction_N"], .06, rel_tol=1e-8)
        for state in ("before", "after"):
            assert q[state]["cap_mass_relative_error"] < 1e-8
            assert q[state]["pressure_work_relative_error"] < 1e-8
            assert q["solid_dc"][state]["terminal_current_relative_error"] < 1e-8
            assert q["solid_dc"][state]["terminal_power_relative_error"] < 1e-8
    assert 1.46 < b["grip_stroke_m"] / a["grip_stroke_m"] < 1.54
    assert 1.46 < b["solid_dc"]["relative_resistance_change"] / a["solid_dc"]["relative_resistance_change"] < 1.54


def test_attribution_requires_dc_without_meshing(monkeypatch, capsys):
    monkeypatch.setattr(example, "_make_domains", lambda *a, **k: pytest.fail("invalid request meshed"))
    with pytest.raises(ValueError, match="requires include_dc"):
        example.compare_round_pore(attribute_dc=True)
    with pytest.raises(SystemExit) as exc:
        example.main(["--attribute-dc"])
    assert exc.value.code == 2
    assert "--attribute-dc requires --dc" in capsys.readouterr().err


def test_conductivity_errors_do_not_mesh(monkeypatch):
    monkeypatch.setattr(example, "_make_domains", lambda *a, **kw: pytest.fail("invalid profile meshed"))
    with pytest.raises(ValueError, match="requires include_dc"):
        example.compare_round_pore(conductivity_S_per_m_by_material={1: 1000.})
    for table in ({1: 1000.}, {1: True, 2: 1000.}, {1: 0., 2: 1000.},
                  {1: 1000., 3: 1000.}, {1: float("nan"), 2: 1000.}):
        with pytest.raises(ValueError):
            example.compare_round_pore(include_dc=True, material_profile="uniform",
                                       conductivity_S_per_m_by_material=table)
    for args in (("--conductivity", "1=500"), ("--dc", "--conductivity", "500"),
                 ("--dc", "--conductivity", "1=500", "--conductivity", "1=1000")):
        with pytest.raises(SystemExit) as exc:
            example.main(args)
        assert exc.value.code == 2


def test_regional_joule_ratio_response():
    from types import SimpleNamespace
    import numpy as np

    solid = SimpleNamespace(materials={2: {}, 1: {}}, cell_ids=np.array([21, 19, 35]),
                            material_ids=np.array([1, 2, 1]))
    a = SimpleNamespace(cell_ids=solid.cell_ids, joule_power_W_by_cell=np.array([1., 2., 1.]),
                        total_joule_power_W=4.)
    b = SimpleNamespace(cell_ids=solid.cell_ids, joule_power_W_by_cell=np.array([2., 2., 1.]),
                        total_joule_power_W=5.)
    x,y = example._conductivity_response(solid,a,b)
    assert [x["material_id"], y["material_id"]] == [1,2]
    assert x["joule_power_after_W"] == 3. and x["joule_power_before_W"] == 2.
    assert x["dlog_resistance_ratio_dlog_conductivity"] == pytest.approx(-.1)
    assert y["dlog_resistance_ratio_dlog_conductivity"] == pytest.approx(+.1)
    with pytest.raises(ValueError, match="matched cell IDs"):
        example._conductivity_response(solid,a,SimpleNamespace(**{**vars(b),"cell_ids":b.cell_ids[::-1]}))
    with pytest.raises(ValueError, match="did not close"):
        example._conductivity_response(solid,a,SimpleNamespace(**{**vars(b),"total_joule_power_W":6.}))


def test_conductivity_response_requires_dc(monkeypatch):
    monkeypatch.setattr(example, "_make_domains", lambda *a, **kw: pytest.fail("invalid input meshed"))
    with pytest.raises(ValueError, match="requires include_dc"):
        example.compare_round_pore(conductivity_response=True)
    with pytest.raises(TypeError, match="must be a boolean"):
        example.compare_round_pore(include_dc=True, conductivity_response=1)
    with pytest.raises(SystemExit) as exc:
        example.main(["--conductivity-response"])
    assert exc.value.code == 2


def test_conductivity_response_matches_small_dc_perturbation_without_extra_solves(monkeypatch):
    from types import SimpleNamespace
    import numpy as np

    dc = import_module("fibernet.sim.tet4_dc")
    attribution = import_module("fibernet.sim.tet4_resistance_attribution")
    solid = example.Tet4Bundle(
        points=np.array([[-1., .2, .3], [0., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., .2, .3]]),
        tetrahedra=np.array([[0, 1, 2, 3], [4, 1, 3, 2]]),
        node_ids=np.array([71, 15, 61, 30, 94]),
        cell_ids=np.array([19, 37]),
        material_ids=np.array([2, 1]),
        materials={tag: dict(young_modulus_pa=1e9, poisson_ratio=.3) for tag in (1, 2)},
        length_unit="mm",
    )
    displacement = np.zeros_like(solid.points)
    displacement[-1, 0] = .00005
    motion = SimpleNamespace(displacement_m=displacement, node_ids=solid.node_ids)
    held = np.array([0])
    pulled = np.array([4])
    table = {1: 500., 2: 1000.}
    calls = []
    solve = dc.solve_dc_tet4

    def track(domain, **kwargs):
        calls.append(kwargs["conductivity_S_per_m_by_material"].copy())
        return solve(domain, **kwargs)

    monkeypatch.setattr(dc, "solve_dc_tet4", track)
    monkeypatch.setattr(attribution, "solve_dc_tet4", track)
    common = dict(conductivity_by_material=table)
    base = example._compare_dc(solid, motion, held, pulled, **common)
    unmodified_calls = calls.copy()
    calls.clear()
    opt_in = example._compare_dc(solid, motion, held, pulled, conductivity_response=True, **common)
    regions = opt_in.pop("regional_conductivity_response")
    assert opt_in == base
    assert len(calls) >= 2 and calls == unmodified_calls == [table] * len(calls)

    delta = .001
    for region in regions:
        tag = region["material_id"]
        values = [
            example._compare_dc(
                solid, motion, held, pulled,
                conductivity_by_material={**table, tag: table[tag] * math.exp(sign * delta)},
            )["log_resistance_change"]
            for sign in (-1, 1)
        ]
        slope = region["dlog_resistance_ratio_dlog_conductivity"]
        assert abs(slope) > .001
        assert slope == pytest.approx((values[1] - values[0]) / (2 * delta), abs=3e-9)
    assert sum(r["dlog_resistance_ratio_dlog_conductivity"] for r in regions) == pytest.approx(0., abs=1e-12)


def test_round_pore_fluid_conditions_before_meshing(monkeypatch, capsys):
    monkeypatch.setattr(example, "_make_domains", lambda *args, **kwargs: pytest.fail("invalid input meshed"))
    for invalid in (dict(pressure_drop_Pa=0.), dict(pressure_drop_Pa=float("inf")),
                    dict(viscosity_Pa_s=-1.), dict(viscosity_Pa_s=True)):
        with pytest.raises((TypeError, ValueError)):
            example.compare_round_pore(**invalid)
    for flags in (("--pressure-drop-pa", "0"), ("--viscosity-pa-s", "nan")):
        with pytest.raises(SystemExit) as exc:
            example.main(flags)
        assert exc.value.code == 2
        assert "error:" in capsys.readouterr().err



def test_flow_attribution_type_checked_before_meshing(monkeypatch):
    monkeypatch.setattr(example, "_make_domains", lambda *a, **kw: pytest.fail("invalid request meshed"))
    with pytest.raises(TypeError, match="attribute_flow"):
        example.compare_round_pore(attribute_flow=1)



def test_mismatched_flow_ids_fail_before_archive_write(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from fibernet.examples._round_pore_fields import write_field_archive
    from fibernet.sim import tet4_open_stokes

    monkeypatch.setattr(tet4_open_stokes, "write_open_stokes_velocity_vtu",
                        lambda *a, **kw: pytest.fail("mismatched fields attempted write"))
    field = SimpleNamespace(source_cell_ids=np.array([3, 1], dtype=np.uint64))
    flow = SimpleNamespace(quadratic_velocity=field)
    geometry = SimpleNamespace(cell_ids=np.array([1, 3], dtype=np.uint64), signed_W=np.array([0., 1.]))
    with pytest.raises(ValueError, match="IDs do not match"):
        write_field_archive(tmp_path / "wrong.zip", None, None, None, (flow, flow), None, {},
                            flow_geometry=geometry)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("sign", (1., -1.))
def test_match_reference_flow_preserves_sign_and_positive_power(sign):
    report = example._match_reference_flow(sign * .008, sign * 3e-12, sign * 2e-12)
    assert report["target_axial_flow_m3_s"] == sign * 3e-12
    assert report["reference"]["pressure_drop_Pa"] == sign * .008
    assert report["loaded"]["pressure_drop_Pa"] == pytest.approx(sign * .012)
    assert report["reference"]["pumping_power_W"] == pytest.approx(2.4e-14, abs=1e-24)
    assert report["loaded"]["pumping_power_W"] == pytest.approx(3.6e-14, abs=1e-24)
    assert report["reference"]["hydraulic_resistance_Pa_s_per_m3"] == pytest.approx(.008 / 3e-12)
    assert report["loaded"]["hydraulic_resistance_Pa_s_per_m3"] == pytest.approx(4e9)
    assert report["relative_pumping_power_change"] == pytest.approx(.5)


@pytest.mark.parametrize("dp,q0,q1", (
    (float("nan"), 1., 1.), (0., 1., 1.), (1., 0., 1.), (1., 1., 0.),
    (1., -1., 1.), (-1., -1., 1.), (1., 1., float("inf")),
    (1e308, 1e-308, 1e-308), (1e-308, 1e-308, 1e-308),
))
def test_match_reference_flow_rejects_out_of_range_response(dp, q0, q1):
    with pytest.raises(ValueError, match="Matched"):
        example._match_reference_flow(dp, q0, q1)


def test_match_reference_flow_cli_is_opt_in(capsys, monkeypatch):
    monkeypatch.setattr(example, "compare_round_pore", lambda **kw: kw)
    example.main([])
    assert json.loads(capsys.readouterr().out)["match_reference_flow"] is False
    example.main(["--match-reference-flow"])
    assert json.loads(capsys.readouterr().out)["match_reference_flow"] is True


def test_signed_grip_calibration_and_force_balance(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    ids = np.array([1, 2], dtype=np.uint64)
    held = np.array([True, False])
    pulled = ~held
    solid = SimpleNamespace(node_ids=ids)
    factor = [1.]

    def solve(solid, **kw):
        stroke = kw["prescribed_displacements_m_by_id"][2]["x"]
        reaction = 40000. * stroke
        opposing = -reaction if stroke > 0 else -reaction * factor[0]
        return SimpleNamespace(node_ids=ids, reaction_N=np.array([[opposing, 0, 0], [reaction, 0, 0]]))

    monkeypatch.setattr(example, "solve_static_tet4", solve)
    for load in (-.06, .06):
        _, stroke, actual = example._solve_grip(solid, held, pulled, load)
        assert math.isclose(stroke, load / 40000., rel_tol=1e-13)
        assert math.isclose(actual, load, rel_tol=1e-13)
    factor[0] = .9
    with pytest.raises(ValueError, match="unbalanced"):
        example._solve_grip(solid, held, pulled, -.06)


def test_signed_grip_round_network_native(capsys):
    for name in ("gmsh", "ngsolve", "pyamg"):
        try:
            import_module(name)
        except (OSError, ImportError):
            pytest.skip(f"optional provider {name} required")
    rows = []
    for force in ("-.06", ".06"):
        example.main(["--graph", "reference", "--dc", "--reuse-initial-guess",
                      "--pressure-drop-pa", ".0035", "--grip-force-n", force])
        row = json.loads(capsys.readouterr().out)
        assert math.isclose(row["grip_reaction_N"], float(force), rel_tol=1e-8)
        assert math.copysign(1., row["grip_stroke_m"]) == math.copysign(1., float(force))
        for state in ("before", "after"):
            assert row[state]["flow_m3_s"] > 0.
            assert row[state]["cap_mass_relative_error"] < 1e-8
            assert row[state]["pressure_work_relative_error"] < 1e-8
            assert row["solid_dc"][state]["terminal_current_relative_error"] < 1e-8
        rows.append(row)
    c, t = rows
    assert math.isclose(c["grip_stroke_m"], -t["grip_stroke_m"], rel_tol=1e-8)
    assert c["before"]["flow_m3_s"] == pytest.approx(t["before"]["flow_m3_s"], rel=1e-7)
    assert c["relative_flow_change"] > 0. > t["relative_flow_change"]
    assert c["solid_dc"]["relative_resistance_change"] < 0. < t["solid_dc"]["relative_resistance_change"]


def test_surface_force_validation_does_not_mesh(monkeypatch):
    monkeypatch.setattr(example, "_make_domains", lambda *a, **k: pytest.fail("invalid force meshed"))
    for value in (True, "0.3"):
        with pytest.raises(TypeError, match="surface_force_N"):
            example.compare_round_pore(surface_force_N=value)
    for value in (0., float("nan"), float("inf"), -.61, .61):
        with pytest.raises(ValueError, match="surface_force_N"):
            example.compare_round_pore(surface_force_N=value)
    with pytest.raises(ValueError, match="mutually exclusive"):
        example.compare_round_pore(grip_force_N=.1, surface_force_N=.1)
    for args in (["--surface-force-n", "0"], ["--surface-force-n", ".1", "--grip-force-n", ".1"]):
        with pytest.raises(SystemExit) as exc:
            example.main(args)
        assert exc.value.code == 2


@pytest.mark.parametrize("pressure_drop_pa", [.0035, -.0035], ids=["forward", "reverse"])
def test_native_surface_force_compression_flow_and_dc(capsys, monkeypatch, pressure_drop_pa):
    for name in ("gmsh", "ngsolve", "pyamg"):
        try:
            import_module(name)
        except (OSError, ImportError):
            pytest.skip("optional Gmsh, NGSolve and PyAMG providers required")
    stokes = import_module("fibernet.sim.tet4_open_stokes")
    solve = stokes.solve_open_pressure_stokes
    bundles = []

    def capture_bundle(bundle, **options):
        bundles.append(bundle)
        return solve(bundle, **options)

    monkeypatch.setattr(stokes, "solve_open_pressure_stokes", capture_bundle)
    example.main(["--graph", "reference", "--surface-force-n", "-.3", "--dc",
                  "--match-reference-flow", "--pressure-drop-pa", str(pressure_drop_pa)])
    result = json.loads(capsys.readouterr().out)
    direction = math.copysign(1., pressure_drop_pa)
    assert result["pressure_drop_Pa"] == pressure_drop_pa
    load = result["surface_traction"]
    assert "grip_stroke_m" not in result and "grip_reaction_N" not in result
    assert load["surface_force_N"] == -.3
    assert 8e-8 < load["loaded_surface_area_m2"] < 1.2e-7
    assert load["surface_traction_x_Pa"] * load["loaded_surface_area_m2"] == pytest.approx(-.3)
    assert load["loaded_surface_triangles"] > 10
    assert 0. < load["peak_abs_principal_strain"] < .01
    for key in ("force_balance_relative_error", "moment_balance_relative_error", "energy_work_relative_error"):
        assert load[key] < 1e-8
    assert 1e-3 < result["relative_flow_change"] < 2e-3
    for state in ("before", "after"):
        assert direction * result[state]["flow_m3_s"] > 0.
        left, right = result[state]["cap_outward_flow_m3_s"]
        assert direction * left < 0. < direction * right
        assert result[state]["cap_mass_relative_error"] < 1e-8
        assert result[state]["pressure_work_relative_error"] < 1e-8
        assert result["solid_dc"][state]["terminal_current_relative_error"] < 1e-8
        assert result["solid_dc"][state]["terminal_power_relative_error"] < 1e-8
    assert -.006 < result["solid_dc"]["relative_resistance_change"] < -.003

    # Re-solve on the actual displaced pore, rather than checking the same
    # pressure-scaling expression against itself.
    assert len(bundles) == 2
    matched = result["matched_reference_flow"]
    target = result["before"]["flow_m3_s"]
    assert 0. < direction * matched["loaded"]["pressure_drop_Pa"] < abs(pressure_drop_pa)
    assert 0. < matched["loaded"]["pumping_power_W"] < matched["reference"]["pumping_power_W"]
    restored = solve(bundles[1], viscosity_Pa_s=result["viscosity_Pa_s"],
                     pressure_drop_Pa=matched["loaded"]["pressure_drop_Pa"])
    assert restored.axial_flow_m3_s == pytest.approx(target, rel=1e-7, abs=0.0)
    assert restored.outward_cap_flow_m3_s == pytest.approx(
        result["before"]["cap_outward_flow_m3_s"], rel=1e-7, abs=0.0)
    assert restored.dissipated_power_W == pytest.approx(
        matched["loaded"]["pumping_power_W"], rel=1e-7, abs=0.0)
    assert restored.cap_mass_relative_error < 1e-8
    assert restored.dissipation_relative_error < 1e-8
