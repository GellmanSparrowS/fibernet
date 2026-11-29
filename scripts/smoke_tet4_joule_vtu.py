"""Round-trip current, temperature and power on the installed wheel."""
import json
from pathlib import Path
import sys

import meshio
import numpy as np

from fibernet.io.tet4_meshio import read_tet4_vtu_bundle
from fibernet.io.tet4_results import solve_dc_thermal_tet4_to_vtu


def main(folder):
    bundle = read_tet4_vtu_bundle(folder / "tagged-solid.zip")
    assert 2_000 < len(bundle.cell_ids) < 15_000
    grips = json.loads((folder / "grips.json").read_text(encoding="utf-8"))
    voltage = {**dict.fromkeys(map(int, grips["hold_ids"]), 0.),
               **dict.fromkeys(map(int, grips["pull_ids"]), 1.)}
    target = folder / "joule.vtu"
    response = solve_dc_thermal_tet4_to_vtu(
        target, bundle, conductivity_S_per_m_by_material={7: 1., 19: 1.},
        conductivity_W_per_m_K_by_material={7: .25, 19: .50},
        electrode_voltage_V_by_id=voltage, prescribed_K_by_id=dict.fromkeys(voltage, 300.),
        solver="cg",
    )
    saved = meshio.read(target)
    np.testing.assert_array_equal(saved.points, bundle.points * 1e-3)
    np.testing.assert_array_equal(saved.cells_dict["tetra"], bundle.tetrahedra)
    np.testing.assert_array_equal(saved.point_data["node_id"], bundle.node_ids)
    np.testing.assert_array_equal(saved.point_data["voltage_V"], response.electrical.voltage_V)
    np.testing.assert_array_equal(saved.point_data["temperature_K"], response.thermal.temperature_K)
    np.testing.assert_array_equal(saved.cell_data_dict["cell_id"]["tetra"], bundle.cell_ids)
    np.testing.assert_array_equal(saved.cell_data_dict["material_id"]["tetra"], bundle.material_ids)
    np.testing.assert_array_equal(saved.cell_data_dict["joule_power_W"]["tetra"],
                                  response.thermal.integrated_source_W_by_cell)
    assert saved.point_data["node_id"].dtype == np.dtype("uint64")
    assert saved.point_data["temperature_K"].max() > 300.
    assert abs(response.thermal.balance_W) < 1e-8 * response.thermal.total_source_W


if __name__ == "__main__":
    main(Path(sys.argv[1]))
