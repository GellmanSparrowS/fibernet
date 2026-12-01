"""Exact geometry binding and SI fields for the coupled Joule diagnostic."""
import numpy as np
import pytest

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.io.tet4_results import solve_dc_thermal_tet4_to_vtu
from fibernet.sim import tet4_dc_thermal as physics


def test_joule_export_has_resolvable_return_hint():
    from typing import get_type_hints

    assert get_type_hints(solve_dc_thermal_tet4_to_vtu)["return"] is physics.Tet4DCThermalResult


def options():
    return dict(conductivity_S_per_m_by_material={}, electrode_voltage_V_by_id={},
                conductivity_W_per_m_K_by_material={}, prescribed_K_by_id={})


def test_existing_joule_vtu_is_not_overwritten(tmp_path):
    path = tmp_path / "prior.vtu"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        solve_dc_thermal_tet4_to_vtu(path, None, **options())
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("solver", ["banded", "cg"])
def test_same_snapshot_joule_fields_and_ids(tmp_path, monkeypatch, solver):
    meshio = pytest.importorskip("meshio")
    points = np.vstack((np.zeros((1, 3)), np.diag([1.0, 2.0, 3.0])))
    ids = np.array([2**53 + 3, 5, 76, 2**64 - 3], dtype=np.uint64)
    mid = 2**64 - 1
    b = Tet4Bundle(points.copy(), np.array([[0, 1, 2, 3]]), ids.copy(),
                   np.array([2**53 + 19], dtype=np.uint64), np.array([mid], dtype=np.uint64),
                   {mid: dict(young_modulus_pa=1e9, poisson_ratio=.25)}, "mm")
    one = physics._snapshot
    calls = []

    def snapshot_and_change(bundle, method):
        mesh = one(bundle, method)
        calls.append(mesh)
        bundle.points[:] = 17.
        bundle.tetrahedra[:] = 0
        return mesh

    monkeypatch.setattr(physics, "_snapshot", snapshot_and_change)
    path = tmp_path / "heat.vtu"
    r = solve_dc_thermal_tet4_to_vtu(
        path, b, conductivity_S_per_m_by_material={mid: 1.},
        electrode_voltage_V_by_id=dict(zip(map(int, ids), [0., 1., 0., 0.])),
        conductivity_W_per_m_K_by_material={mid: .25},
        prescribed_K_by_id=dict.fromkeys(map(int, ids), 300.), solver=solver,
    )
    assert len(calls) == 1
    assert r.electrical.total_joule_power_W == pytest.approx(.001)
    f = meshio.read(path)
    np.testing.assert_array_equal(f.points, points*1e-3)
    np.testing.assert_array_equal(f.cells_dict["tetra"], [[0, 1, 2, 3]])
    for k, target in (("node_id", ids), ("voltage_V", r.electrical.voltage_V),
                      ("temperature_K", r.thermal.temperature_K)):
        np.testing.assert_array_equal(f.point_data[k], target)
    for k, target in (("cell_id", np.array([2**53+19], dtype=np.uint64)),
                      ("material_id", np.array([mid], dtype=np.uint64)),
                      ("joule_power_W", r.electrical.joule_power_W_by_cell)):
        np.testing.assert_array_equal(f.cell_data_dict[k]["tetra"], target)
    assert f.point_data["node_id"].dtype == f.cell_data_dict["material_id"]["tetra"].dtype == np.uint64
