import math
from importlib import import_module

import pytest

from fibernet.examples import tet4_solid_to_pore_flow as example


def test_open_pressure_refinement_is_opt_in(capsys):
    with pytest.raises(SystemExit) as exit:
        example.main(['--refined'])
    assert exit.value.code == 2
    assert '--refined requires --open-pressure' in capsys.readouterr().err


def test_real_open_pressure_equal_grip_reaction(monkeypatch):
    try:
        import_module('ngsolve')
        import_module('pyamg')
    except (ImportError, OSError):
        pytest.skip('optional NGSolve and PyAMG runtimes required')
    from fibernet.sim.tet4_pore_interface import PoreWallMotion

    checked = PoreWallMotion.solve_static_and_deform
    walls = []

    def track(wall, solid, **kwargs):
        walls.append(wall)
        return checked(wall, solid, **kwargs)

    monkeypatch.setattr(PoreWallMotion, "solve_static_and_deform", track)
    response = example.compare_open_pressure()
    assert len(walls) == 2 and walls[0] is walls[1]
    assert response['solid_tetrahedra'] == 84
    assert response['pore_tetrahedra'] == 2268
    assert response['pressure_drop_Pa'] == .0035
    a, b = response['cases']
    assert [a['young_modulus_Pa'], b['young_modulus_Pa']] == [1e9, 2e9]
    assert math.isclose(a['grip_stroke_m'], 2*b['grip_stroke_m'], rel_tol=5e-10)
    assert a['relative_flow_change'] < b['relative_flow_change'] < 0.
    for case in (response['baseline'], a, b):
        assert case['cap_outward_flow_m3_s'][0] < 0 < case['cap_outward_flow_m3_s'][1]
        assert case['cap_mass_relative_error'] < 1e-8
        assert case['pressure_work_relative_error'] < 1e-8
    for case in (a,b):
        assert math.isclose(case['grip_reaction_N'], .6, rel_tol=2e-10)
        assert math.isclose(case['relative_flow_change'],
                            case['flow_m3_s']/response['baseline']['flow_m3_s']-1)


def test_velocity_export_requires_open_pressure(tmp_path, capsys):
    target = tmp_path / "fields"
    with pytest.raises(SystemExit) as exc:
        example.main(["--velocity-vtu-dir", str(target)])
    assert exc.value.code == 2
    assert "--velocity-vtu-dir requires --open-pressure" in capsys.readouterr().err
    assert not target.exists()


def test_velocity_export_rejects_existing_destination(tmp_path):
    preserved = tmp_path / "baseline.vtu"
    preserved.write_text("do not overwrite")
    with pytest.raises(FileExistsError):
        example.compare_open_pressure(velocity_vtu_dir=tmp_path)
    assert preserved.read_text() == "do not overwrite"
    assert tuple(tmp_path.iterdir()) == (preserved,)


def test_quadratic_velocity_exports_match_open_pressure_cases(tmp_path, capsys):
    import json
    import numpy as np

    try:
        import_module("ngsolve")
        import_module("pyamg")
        meshio = import_module("meshio")
    except (ImportError, OSError):
        pytest.skip("optional NGSolve, PyAMG and Meshio runtimes required")

    target = tmp_path / "fields"
    example.main(["--open-pressure", "--velocity-vtu-dir", str(target)])
    response = json.loads(capsys.readouterr().out)
    names = ["baseline", "loaded_1gpa", "loaded_2gpa"]
    assert response["velocity_vtu_files"] == {n: n + ".vtu" for n in names}
    assert sorted(p.name for p in target.iterdir()) == sorted(response["velocity_vtu_files"].values())
    meshes = [meshio.read(target / response["velocity_vtu_files"][n]) for n in names]
    base = meshes[0]
    for m in meshes:
        assert m.cells_dict["tetra10"].shape == (response["pore_tetrahedra"], 10)
        np.testing.assert_array_equal(m.point_data["source_node_ids"], base.point_data["source_node_ids"])
        np.testing.assert_array_equal(m.cell_data_dict["source_cell_id"]["tetra10"],
                                      base.cell_data_dict["source_cell_id"]["tetra10"])
        assert m.point_data["velocity_m_s"].shape == m.points.shape
        assert np.isfinite(m.point_data["velocity_m_s"]).all()
        assert np.max(m.point_data["velocity_m_s"][:, 0]) > 0.
        assert np.ptp(m.points[:, 0]) == pytest.approx(.0016)
    assert not np.array_equal(meshes[1].points, meshes[2].points)
    assert not np.array_equal(base.points, meshes[1].points)
    assert not np.array_equal(base.point_data["velocity_m_s"], meshes[1].point_data["velocity_m_s"])


def test_velocity_writer_failure_removes_only_completed_outputs(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fibernet.sim import tet4_open_stokes

    expected = OSError("simulated output failure")
    for leave_unknown in (False, True):
        target = tmp_path / f"fields-{leave_unknown}"
        attempted = []

        def simulate(reference, cases, **kwargs):
            assert len(cases) == 2
            assert kwargs["include_quadratic_velocity"]
            response = SimpleNamespace(axial_flow_m3_s=1., outward_cap_flow_m3_s=(-1., 1.),
                                   cap_mass_relative_error=0., dissipation_relative_error=0.,
                                   quadratic_velocity=object())
            return response, (response, response)

        def write(path, field):
            attempted.append(path.name)
            if len(attempted) == 1:
                path.write_bytes(b"new")
                return
            if leave_unknown:
                (target / "unrelated.txt").write_text("keep")
            raise expected

        monkeypatch.setattr(tet4_open_stokes, "solve_matched_open_pressure_stokes_cases", simulate)
        monkeypatch.setattr(tet4_open_stokes, "write_open_stokes_velocity_vtu", write)
        with pytest.raises(OSError) as exc:
            example.compare_open_pressure(velocity_vtu_dir=target)
        assert exc.value is expected
        assert attempted == ["baseline.vtu", "loaded_1gpa.vtu"]
        if leave_unknown:
            assert {x.name for x in target.iterdir()} == {"unrelated.txt"}
            assert (target / "unrelated.txt").read_text() == "keep"
        else:
            assert not target.exists()
