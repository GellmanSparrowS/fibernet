# SPDX-License-Identifier: MIT
"""Visualization ZIP for the matched round-pore example; not a restart format."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

import numpy as np


def prepare_field_destination(path):
    target = Path(path)
    if target.suffix.lower() != ".zip":
        raise ValueError("Round-pore field output must use a .zip path")
    parent = target.parent.resolve(strict=True)
    if not parent.is_dir():
        raise NotADirectoryError(parent)
    target = parent / target.name
    if os.path.lexists(target):
        raise FileExistsError(f"Round-pore field output already exists: {target}")
    try:
        import meshio
    except ImportError as exc:
        raise ImportError("Round-pore field output needs optional Meshio") from exc
    return target, meshio


def write_field_archive(target, meshio, solid, motion, flows, electric, summary, *, geometry_power=None, flow_geometry=None):
    from fibernet.io.tet4_results import _publish_tet4_result
    from fibernet.sim.tet4_open_stokes import write_open_stokes_velocity_vtu

    if flow_geometry is not None and not np.array_equal(
            flow_geometry.cell_ids, flows[1].quadratic_velocity.source_cell_ids):
        raise ValueError("Flow pumping attribution IDs do not match the loaded pore")

    with TemporaryDirectory(prefix=".round-pore-fields-", dir=target.parent) as tmp:
        root = Path(tmp)
        files = []
        for i, label in enumerate(("reference", "deformed")):
            flow_path = root / f"{label}-pore.vtu"
            quadratic = flows[i].quadratic_velocity
            pore_work = flow_geometry.signed_W if i and flow_geometry is not None else None
            write_open_stokes_velocity_vtu(
                flow_path, quadratic, include_pressure=True, geometry_pumping_power_change_W=pore_work,
            )
            files.append(flow_path)

            displacement = motion.displacement_m if i else np.zeros_like(motion.displacement_m)
            point_fields = {"node_id": solid.node_ids, "displacement_m": displacement}
            cell_fields = {"cell_id": [solid.cell_ids], "material_id": [solid.material_ids]}
            if electric:
                dc = electric[i]  # ID order checked in _compare_dc.
                point_fields["voltage_V"] = dc.voltage_V
                cell_fields["current_density_A_per_m2"] = [dc.current_density_A_per_m2]
                cell_fields["joule_power_W"] = [dc.joule_power_W_by_cell]
            if i and geometry_power is not None:
                cell_fields["geometry_power_change_W"] = [geometry_power]
            mesh = meshio.Mesh((solid.points + 1000. * displacement) * .001, [("tetra", solid.tetrahedra)],
                                point_data=point_fields, cell_data=cell_fields)
            solid_path = root / f"{label}-solid.vtu"
            _publish_tet4_result(meshio, solid_path, mesh)
            files.append(solid_path)

        entries = {}
        stage = root / "results.zip"
        with ZipFile(stage, "w", compression=ZIP_STORED) as archive:
            for p in files:
                sha = hashlib.sha256()
                with p.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024**2), b""):
                        sha.update(chunk)
                entries[p.name] = dict(bytes=p.stat().st_size, sha256=sha.hexdigest())
                archive.write(p, p.name)
            manifest = dict(schema_version=1, coordinate_unit="m", files=entries, summary=summary)
            archive.writestr("manifest.json", json.dumps(manifest, allow_nan=False))
        if stage.stat().st_size > 64 * 1024**2:
            raise ValueError("Round-pore field ZIP exceeds 64 MiB")
        try:
            os.link(stage, target)
        except FileExistsError:
            raise
        except OSError as exc:
            raise OSError("Round-pore field publication needs a filesystem supporting hard links") from exc
