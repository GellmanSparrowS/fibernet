"""Optional VTU diagnostic exports of bounded Tet4 snapshots."""
from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import numpy as np

from fibernet.io.tet4_meshio import Tet4Bundle, _meshio
from fibernet.sim.tet4 import (
    Tet4StaticResult, _LENGTH_TO_M, _solve_static_validated, _validate_static_mesh,
)

from fibernet.sim.tet4_dc_thermal import Tet4DCThermalResult
from fibernet.sim.tet4_thermoelastic import Tet4ThermoelasticResult

__all__ = ['solve_static_tet4_to_vtu', 'solve_prescribed_temperature_tet4_to_vtu',
           'solve_dc_thermal_tet4_to_vtu']

# At the existing solver size cap, the fixed arrays fit below this cap even
# with uncompressed, base64-encoded VTU data and XML overhead.
_MAX_RESULT_VTU_BYTES = 4 * 1024**2
_MAX_DC_THERMAL_VTU_BYTES = 8 * 1024**2


def solve_static_tet4_to_vtu(path, bundle: Tet4Bundle, *, forces_by_id: Mapping,
                            fixed_dofs_by_id: Mapping,
                            prescribed_displacements_m_by_id: Mapping | None = None
                            ) -> Tet4StaticResult:
    """Solve and write a new .vtu diagnostic; return the result with cell fields.

    The optional prescribed displacement mapping uses the same signed metres
    and stable IDs as the numerical solver.
    Requires optional Meshio. Points are undeformed coordinates in metres.
    Displacement is PointData and stress/strain are CellData, flattened to
    nine row-major components in global axes. IDs are exact UInt64. This
    is not an exchange bundle and cannot be loaded by its strict v1 reader.

    The target is never overwritten. The destination parent must support
    same-filesystem atomic hard links; otherwise writing fails explicitly.
    Use a trusted parent directory that remains stable during the export.
    """
    target, meshio = _prepare_tet4_result_export(path)
    mesh = _validate_static_mesh(bundle)
    result = _solve_static_validated(mesh, forces_by_id, fixed_dofs_by_id, True,
                                     prescribed_displacements_m_by_id)
    fields = result.cell_fields
    vtu_mesh = meshio.Mesh(
        mesh.points * _LENGTH_TO_M[mesh.length_unit], [('tetra', mesh.tetrahedra)],
        point_data={'node_id': np.asarray(result.node_ids, dtype=np.uint64),
                    'displacement_m': result.displacement_m},
        cell_data={'cell_id': [np.asarray(fields.cell_ids, dtype=np.uint64)],
                   'material_id': [np.asarray(fields.material_ids, dtype=np.uint64)],
                   'strain': [fields.strain.reshape(-1, 9)],
                   'stress_Pa': [fields.stress_Pa.reshape(-1, 9)],
                   'volume_m3': [fields.volume_m3]},
    )
    _publish_tet4_result(meshio, target, vtu_mesh)
    return result


def solve_prescribed_temperature_tet4_to_vtu(
    path, bundle: Tet4Bundle, *, temperature_K_by_id: Mapping,
    stress_free_temperature_K: float, alpha_per_K_by_material: Mapping,
    forces_by_id: Mapping, fixed_dofs_by_id: Mapping,
    prescribed_displacements_m_by_id: Optional[Mapping] = None,
) -> Tet4ThermoelasticResult:
    """Solve a prescribed-temperature Tet4 snapshot once and write a new .vtu.

    Uses the numerical solver's one-way, small-strain input contract.
    The optional Meshio diagnostic has undeformed coordinates in metres.
    Point fields are node_id (UInt64), temperature_K and displacement_m.
    Cell fields are cell_id and material_id (UInt64), mean_stress_Pa
    (nine row-major global tensor components), and elastic_energy_J
    (integrated per cell, not energy density). Data come from the same
    owned mesh and absolute temperatures used by this invocation. This
    diagnostic is not a restart file or a strict Tet4 interchange bundle.

    The destination is never overwritten. Use a trusted stable parent
    directory on a filesystem that supports atomic hard links.
    """
    from fibernet.sim.tet4_thermoelastic import _solve_prescribed_temperature_tet4_on_validated_mesh

    target, meshio = _prepare_tet4_result_export(path)
    mesh = _validate_static_mesh(bundle)
    result, temperature_K = _solve_prescribed_temperature_tet4_on_validated_mesh(
        mesh, temperature_K_by_id=temperature_K_by_id,
        stress_free_temperature_K=stress_free_temperature_K,
        alpha_per_K_by_material=alpha_per_K_by_material,
        forces_by_id=forces_by_id, fixed_dofs_by_id=fixed_dofs_by_id,
        prescribed_displacements_m_by_id=prescribed_displacements_m_by_id,
    )
    vtu_mesh = meshio.Mesh(
        mesh.points * _LENGTH_TO_M[mesh.length_unit], [('tetra', mesh.tetrahedra)],
        point_data={'node_id': np.asarray(result.node_ids, dtype=np.uint64),
                    'temperature_K': temperature_K, 'displacement_m': result.displacement_m},
        cell_data={'cell_id': [np.asarray(result.cell_ids, dtype=np.uint64)],
                   'material_id': [np.asarray(result.material_ids, dtype=np.uint64)],
                   'mean_stress_Pa': [result.mean_stress_Pa.reshape(-1, 9)],
                   'elastic_energy_J': [result.elastic_energy_J_by_cell]},
    )
    _publish_tet4_result(meshio, target, vtu_mesh)
    return result



def solve_dc_thermal_tet4_to_vtu(
    path, bundle: Tet4Bundle, *, conductivity_S_per_m_by_material: Mapping,
    electrode_voltage_V_by_id: Mapping, conductivity_W_per_m_K_by_material: Mapping,
    prescribed_K_by_id: Mapping, solver="banded",
) -> Tet4DCThermalResult:
    """Solve one-way DC-to-Joule heating and save the same solid as a new VTU.

    Points use metres; nodal fields are absolute voltage (V) and temperature
    (K). Cell data include integrated Joule watts and the material ID.
    Stable node/cell/material IDs are UInt64. Requires optional Meshio.
    This is a diagnostic, not a restart or strict Tet4 interchange bundle.
    The trusted destination directory must support atomic hard links.
    """
    from fibernet.sim.tet4_dc_thermal import _snapshot, _solve_dc_thermal_snapshot

    target, meshio = _prepare_tet4_result_export(path)
    mesh = _snapshot(bundle, solver)
    result = _solve_dc_thermal_snapshot(
        mesh, conductivity_S_per_m_by_material, electrode_voltage_V_by_id,
        conductivity_W_per_m_K_by_material, prescribed_K_by_id, solver=solver,
    )
    vtu_mesh = meshio.Mesh(
        mesh.points * _LENGTH_TO_M[mesh.length_unit], [('tetra', mesh.tetrahedra)],
        point_data={'node_id': np.asarray(mesh.node_ids, dtype=np.uint64),
                    'voltage_V': result.electrical.voltage_V,
                    'temperature_K': result.thermal.temperature_K},
        cell_data={'cell_id': [np.asarray(mesh.cell_ids, dtype=np.uint64)],
                   'material_id': [np.asarray(mesh.material_ids, dtype=np.uint64)],
                   'joule_power_W': [result.electrical.joule_power_W_by_cell]},
    )
    _publish_tet4_result(meshio, target, vtu_mesh, max_bytes=_MAX_DC_THERMAL_VTU_BYTES)
    return result


def _prepare_tet4_result_export(path):
    target = Path(path)
    if target.suffix.lower() != '.vtu':
        raise ValueError('Tet4 result destination must have a .vtu suffix')
    parent = target.parent.resolve(strict=True)
    if not parent.is_dir():
        raise NotADirectoryError(f'Tet4 result destination parent is not a directory: {parent}')
    # Pin ordinary relative paths for the operation, not the final basename.
    target = parent / target.name
    if os.path.lexists(target):
        raise FileExistsError(f'Tet4 result destination already exists: {target}')
    try:
        meshio = _meshio()
    except ImportError as exc:
        raise ImportError('Tet4 result export requires optional meshio; install meshio==5.3.5') from exc
    return target, meshio


def _publish_tet4_result(meshio, target, vtu_mesh, *, max_bytes=_MAX_RESULT_VTU_BYTES):
    with TemporaryDirectory(prefix='.tet4-results-', dir=target.parent) as staging:
        vtupath = Path(staging) / 'results.vtu'
        meshio.vtu.write(vtupath, vtu_mesh, binary=True, compression=None)
        if not 0 < vtupath.stat().st_size <= max_bytes:
            raise ValueError(f'Tet4 result VTU is empty or exceeds its {max_bytes // 1024**2} MiB size limit')
        try:
            os.link(vtupath, target)
        except FileExistsError:
            raise
        except OSError as exc:
            raise OSError('Tet4 result atomic publication requires a writable destination '
                          f'filesystem supporting hard links: {exc}') from exc
