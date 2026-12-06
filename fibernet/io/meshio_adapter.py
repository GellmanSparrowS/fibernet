"""Optional line VTU interoperability; not a solver or project format.

Import directly from this module. ``meshio`` is loaded only when exporting.
Geometric units are declared, never inferred or rescaled. Material properties
retain the SI conventions documented by :class:`Material`.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence

import hashlib
import json
from math import hypot
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np


_RESERVED = {'node_id', 'edge_id', 'radius', 'material_index'}
_UNITS = {'m', 'mm', 'um', 'nm', 'cm'}
_POLYLINE_SEGMENT_LIMIT = 100_000


def _json_copy(value):
    """Reject lossy or non-JSON provenance and detach nested dictionaries."""
    def check_keys(item):
        if isinstance(item, dict):
            if any(not isinstance(k, str) for k in item):
                raise ValueError('JSON provenance object keys must be strings')
            for child in item.values():
                check_keys(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check_keys(child)
    check_keys(value)
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError('provenance and materials must be finite JSON data') from exc


def _ids(values, label):
    _unmasked_field(values, label)
    values = list(values)
    for value in values:
        if (isinstance(value, (bool, np.bool_)) or
                not isinstance(value, (int, np.integer)) or
                value < 0 or value > np.iinfo(np.int64).max):
            raise ValueError(f'{label} must be nonnegative int64 identifiers')
    return np.asarray(values, dtype=np.int64)


def _unmasked_field(value, label):
    """Reject masks before coercion, including empty and nested containers."""
    pending, seen = [value], set()
    while pending:
        item = pending.pop()
        if np.ma.isMaskedArray(item):
            raise ValueError(f'{label}: masked arrays/scalars are unsupported, including all-false masks')
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, Mapping):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                pending.extend(item.flat)
        elif isinstance(item, (Sequence, deque)) and not isinstance(item, (str, bytes, bytearray, memoryview)):
            pending.extend(item)


def _source_inputs(graph, node_ids, edge_ids, *, validate_curves=True):
    """Validate raw observations before numeric/bool/JSON conversion."""
    _unmasked_field(graph.dimension, 'geometry dimension')
    _unmasked_field(graph.box_size, 'box_size')
    for nid in node_ids:
        node = graph.nodes[int(nid)]
        record_id = _ids([node.node_id], 'node record ID')[0]
        if record_id != nid:
            raise ValueError('node record ID must match its dictionary key')
        _unmasked_field(node.position, f'node {int(nid)} position')
        _unmasked_field(node.boundary, f'node {int(nid)} boundary')
    for eid in edge_ids:
        edge = graph.edges[int(eid)]
        record_id = _ids([edge.edge_id], 'edge record ID')[0]
        if record_id != eid:
            raise ValueError('edge record ID must match its dictionary key')
        _unmasked_field(edge.node_i, f'edge {int(eid)} endpoint')
        _unmasked_field(edge.node_j, f'edge {int(eid)} endpoint')
        _unmasked_field(edge.radius, f'edge {int(eid)} radius')
        if validate_curves:
            _unmasked_field(edge.internal_points, f'edge {int(eid)} internal points')


def _field_array(value, label):
    """Preserve exact integers if NumPy promoted a sequence to floats."""
    array = np.asarray(value)
    if array.dtype.kind != 'f' or not isinstance(value, Sequence):
        return array
    # Object boxing inspects the source sequence, not its already rounded
    # common dtype. This includes integer vectors with differing row dtypes.
    raw = (item[()] if isinstance(item, np.ndarray) and item.ndim == 0 else item
           for item in np.asarray(value, dtype=object).flat)
    integers = [(i, int(item)) for i, item in enumerate(raw)
                if isinstance(item, (int, np.integer))
                and not isinstance(item, (bool, np.bool_, np.timedelta64))]
    if not integers:
        return array
    if len(integers) == array.size:
        values = [item for _, item in integers]
        low, high = min(values), max(values)
        if np.iinfo(np.int64).min <= low and high <= np.iinfo(np.int64).max:
            dtype = np.int64
        elif 0 <= low and high <= np.iinfo(np.uint64).max:
            dtype = np.uint64
        else:
            raise ValueError(f'{label} integers must fit a common signed or unsigned 64-bit type')
        return np.array(values, dtype=dtype).reshape(array.shape)
    for i, item in integers:
        converted = array.flat[i]
        if not np.isfinite(converted) or int(converted) != item:
            raise ValueError(f'{label} mixed floating data cannot represent this integer exactly')
    return array


def _fields(values, count, specs, location):
    result = {}
    if values is not None and not isinstance(values, dict):
        raise ValueError(f'{location} data must be a dictionary')
    if not isinstance(specs.get(location, {}), dict):
        raise ValueError(f'{location} field metadata must be a dictionary')
    for name, value in (values or {}).items():
        if not isinstance(name, str) or not name or name in _RESERVED:
            raise ValueError('field names must be nonempty and not reserved')
        _unmasked_field(value, f'{location} field {name}')
        arr = _field_array(value, f'{location} field {name}')
        if arr.shape not in ((count,), (count, 3)) or arr.dtype.kind not in 'fiu':
            raise ValueError(f'{location} field {name} must be numeric scalar or 3-vector data')
        if not np.isfinite(arr).all():
            raise ValueError(f'{location} field {name} must be finite')
        spec = specs.get(location, {}).get(name)
        if not isinstance(spec, dict) or not all(
                isinstance(spec.get(k), str) and spec[k] for k in ('units', 'meaning')):
            raise ValueError(f'{location} field {name} needs units and meaning')
        result[name] = arr.copy()
    return result


def _fields_by_id(values, ids, location):
    """Align complete ID mappings; never infer or fill unavailable values."""
    if not isinstance(values, Mapping):
        raise ValueError(f'{location} data by ID must be a mapping')
    result = {}
    expected = set(map(int, ids))
    for name, field in values.items():
        if not isinstance(field, Mapping):
            raise ValueError(f'{location} field {name} must be an ID mapping')
        aligned = {}
        for key, value in field.items():
            identifier = int(_ids([key], f'{location} field {name} IDs')[0])
            if identifier in aligned:
                raise ValueError(f'{location} field {name} has duplicate IDs')
            aligned[identifier] = value
        actual = set(aligned)
        if actual != expected:
            raise ValueError(f'{location} field {name} requires exact ID coverage; '
                             f'missing IDs: {sorted(expected - actual)}; '
                             f'foreign IDs: {sorted(actual - expected)}')
        result[name] = [aligned[int(identifier)] for identifier in ids]
    return result


def to_meshio(graph, *, length_unit, point_data=None, cell_data=None,
              field_metadata=None, provenance=None, point_data_by_id=None,
              cell_data_by_id=None):
    """Return ``(meshio.Mesh, manifest)`` without changing the graph.

    Points follow sorted node IDs. Cells follow graph edge insertion order.
    Field arrays must already follow those orders; ID mappings are aligned here.
    Each location accepts arrays or complete ID mappings, never both. Integer
    fields must fit a common signed or unsigned dtype without loss. Mixed
    integer/float fields must represent their integer values exactly.
    Masked arrays/scalars in geometry, boundaries or fields are unsupported,
    including empty and all-false masks. Record IDs must be nonnegative int64
    values matching their dictionary keys. Only edges without internal
    points are accepted. Parallel edges and isolated nodes are retained.
    Units are one of m, cm, mm, um, nm; no conversion is performed.
    """
    return _to_meshio(graph, length_unit=length_unit, point_data=point_data,
                      cell_data=cell_data, field_metadata=field_metadata,
                      provenance=provenance, point_data_by_id=point_data_by_id,
                      cell_data_by_id=cell_data_by_id)


def _sample_count(samples):
    """Inspect only the outer shape without walking or converting rows."""
    if samples is None:
        return 0
    if np.ma.isMaskedArray(samples):
        raise ValueError('polyline internal points: masked arrays are unsupported')
    if isinstance(samples, np.ndarray):
        if samples.shape != (0,) and (samples.ndim != 2 or samples.shape[1] != 3):
            raise ValueError('polyline internal points must have shape (N, 3)')
    elif not isinstance(samples, (list, tuple)):
        raise ValueError('polyline internal points must have shape (N, 3)')
    return len(samples)


def _exact_coordinate_row(row, label):
    """Preserve raw vector components before a common dtype can round them."""
    if np.ma.isMaskedArray(row):
        raise ValueError(f'{label}: masked coordinates are unsupported')
    if (not isinstance(row, (list, tuple, np.ndarray)) or
            (isinstance(row, np.ndarray) and row.shape != (3,)) or len(row) != 3):
        raise ValueError(f'{label} must have shape (N, 3)')
    converted = []
    for number in row:
        if np.ma.isMaskedArray(number):
            raise ValueError(f'{label}: masked coordinates are unsupported')
        if (isinstance(number, (bool, np.bool_, np.timedelta64)) or
                not isinstance(number, (float, int, np.floating, np.integer))):
            raise ValueError(f'{label} must contain finite real coordinates')
        try:
            scalar = float(number)
        except OverflowError as exc:
            raise ValueError(f'{label} cannot be represented as finite float64') from exc
        if not np.isfinite(scalar):
            raise ValueError(f'{label} cannot be represented as finite float64')
        if isinstance(number, (int, np.integer)):
            exact = int(scalar) == int(number)
        else:
            exact = scalar == number
        if not exact:
            raise ValueError(f'{label} cannot be represented exactly as float64')
        converted.append(scalar)
    return converted


def to_polyline_meshio(graph, *, length_unit, provenance=None):
    """Export the original ordered samples as line cells with source lineage.

    Stored samples are neither fitted nor welded. New mesh-local IDs are
    assigned above the respective existing ID maxima; source nodes and
    straight edge IDs stay unchanged. Fields `parent_edge_id` and
    `subsegment_index` identify the source edge and segment within its path.
    Curved children retain radius and material but not edge metadata or
    solver fields. This geometry export does not change the input graph.
    Coordinates must be exactly representable as VTU float64 values.
    At most 100,000 line cells may be emitted from sampled edges.
    """
    return _to_meshio(graph, length_unit=length_unit, provenance=provenance, polylines=True)


def _to_meshio(graph, *, length_unit, point_data=None, cell_data=None,
               field_metadata=None, provenance=None, point_data_by_id=None,
               cell_data_by_id=None, polylines=False):
    if point_data is not None and point_data_by_id is not None:
        raise ValueError('point_data and point_data_by_id are mutually exclusive')
    if cell_data is not None and cell_data_by_id is not None:
        raise ValueError('cell_data and cell_data_by_id are mutually exclusive')
    if length_unit not in _UNITS:
        raise ValueError('length_unit must be explicitly declared: m, cm, mm, um, nm')
    node_ids = _ids(graph.nodes, 'node IDs')
    node_ids.sort()
    edge_ids = _ids(graph.edges, 'edge IDs')
    if polylines:
        expanded_segments = 0
        for edge in graph.edges.values():
            count = _sample_count(edge.internal_points)
            if count:
                expanded_segments += count + 1
                if expanded_segments > _POLYLINE_SEGMENT_LIMIT:
                    raise ValueError('polyline export exceeds expanded segment limit')
    _source_inputs(graph, node_ids, edge_ids, validate_curves=not polylines)
    if not len(node_ids) or not len(edge_ids):
        raise ValueError('line export requires at least one edge and its nodes')
    rows = {int(nid): i for i, nid in enumerate(node_ids)}
    original_positions = [graph.nodes[int(nid)].position for nid in node_ids]
    if polylines:
        original_positions = [_exact_coordinate_row(row, 'node positions') for row in original_positions]
    positions = np.array(original_positions, dtype=np.float64)
    if positions.shape != (len(node_ids), 3) or not np.isfinite(positions).all():
        raise ValueError('node positions must be finite (N,3) coordinates')
    connectivity, radii, materials, material_indices = [], [], [], []
    material_lookup = {}
    if polylines:
        point_ids, output_edge_ids = node_ids.tolist(), []
        next_node_id, next_edge_id = int(node_ids[-1]) + 1, int(max(edge_ids)) + 1
        int64_max = np.iinfo(np.int64).max
        extra_positions, parents, ordinals, output_edges = [], [], [], []
    for eid in edge_ids:
        edge = graph.edges[int(eid)]
        if polylines:
            samples = edge.internal_points
        elif edge.internal_points is not None and np.asarray(edge.internal_points).size:
            raise ValueError('unsupported geometry: internal-point edges require explicit subdivision')
        else:
            samples = None
        curved = samples is not None and len(samples) != 0
        ends = _ids([edge.node_i, edge.node_j], 'edge endpoints')
        if any(int(nid) not in rows for nid in ends):
            raise ValueError('edge endpoints must reference existing nodes')
        a, b = [rows[int(nid)] for nid in ends]
        if a == b or (not curved and np.linalg.norm(positions[b] - positions[a]) == 0):
            raise ValueError('line edges must have nonzero length')
        radius = float(edge.radius)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('edge radii must be finite and positive')
        material = _json_copy(edge.material.to_dict())
        key = json.dumps(material, sort_keys=True, allow_nan=False)
        if key not in material_lookup:
            material_lookup[key] = len(materials)
            materials.append(material)
        if curved:
            count = len(samples) + 1
            if next_node_id + len(samples) - 1 > int64_max or next_edge_id + count - 1 > int64_max:
                raise ValueError('polyline subdivision exceeds signed int64 VTU ID domain')
            samples = [_exact_coordinate_row(row, 'polyline internal points') for row in samples]
            path = np.vstack((positions[a], samples, positions[b]))
            if any(not 0 < hypot(*(float(u) - float(v) for u, v in zip(left, right))) < float('inf')
                   for left, right in zip(path, path[1:])):
                raise ValueError('each original polyline segment must have finite positive length')
            start = len(node_ids) + len(extra_positions)
            chain = [a, *range(start, start + len(samples)), b]
            connectivity.extend(zip(chain, chain[1:]))
            extra_positions.extend(samples)
            point_ids.extend(range(next_node_id, next_node_id + len(samples)))
            output_edge_ids.extend(range(next_edge_id, next_edge_id + count))
            next_node_id += len(samples)
            next_edge_id += count
            parents.extend([int(eid)] * count)
            ordinals.extend(range(count))
            output_edges.extend([None] * count)
        else:
            connectivity.append([a, b])
            if polylines:
                output_edge_ids.append(int(eid))
                parents.append(int(eid))
                ordinals.append(0)
                output_edges.append(edge)
            count = 1
        radii.extend([radius] * count)
        material_indices.extend([material_lookup[key]] * count)
    specs = _json_copy(field_metadata or {})
    if not isinstance(specs, dict):
        raise ValueError('field_metadata must be a dictionary')
    if point_data_by_id is not None:
        point_data = _fields_by_id(point_data_by_id, node_ids, 'point')
    if cell_data_by_id is not None:
        cell_data = _fields_by_id(cell_data_by_id, edge_ids, 'cell')
    pd = _fields(point_data, len(node_ids), specs, 'point')
    cd = _fields(cell_data, len(edge_ids), specs, 'cell')
    if polylines:
        specs['cell'] = {
            'parent_edge_id': {'units': '1', 'meaning': 'stable source graph edge ID'},
            'subsegment_index': {'units': '1', 'meaning': 'zero-based order along source edge'},
        }
        cd['parent_edge_id'] = np.asarray(parents, dtype=np.int64)
        cd['subsegment_index'] = np.asarray(ordinals, dtype=np.int64)
        if extra_positions:
            positions = np.vstack((positions, extra_positions))
        exported_nodes = np.asarray(point_ids, dtype=np.int64)
        exported_edges = np.asarray(output_edge_ids, dtype=np.int64)
    else:
        exported_nodes, exported_edges = node_ids, edge_ids
    pd['node_id'] = exported_nodes.copy()
    cd.update(edge_id=exported_edges.copy(), radius=np.array(radii, dtype=np.float64),
              material_index=np.array(material_indices, dtype=np.int64))
    manifest = _json_copy({
        'schema': 'fibernet-line-vtu-1', 'geometry_dimension': graph.dimension,
        'length_unit': length_unit, 'coordinate_conversion': 'none',
        'material_units': 'SI per fibernet.core.material.Material; extra fields user-defined',
        'node_ids': exported_nodes.tolist(), 'edge_ids': exported_edges.tolist(),
        'cell_type': 'line', 'materials': materials, 'field_metadata': specs,
        'graph_metadata': graph.metadata,
        'node_metadata': [graph.nodes[int(i)].metadata for i in node_ids] +
                         ([{}] * len(extra_positions) if polylines else []),
        'node_boundary': [[bool(v) for v in graph.nodes[int(i)].boundary] for i in node_ids] +
                         ([[False] * 6] * len(extra_positions) if polylines else []),
        'edge_metadata': ([edge.metadata if edge is not None else {} for edge in output_edges]
                          if polylines else [graph.edges[int(i)].metadata for i in edge_ids]),
        'edge_segments': ([edge.segments if edge is not None else 1 for edge in output_edges]
                          if polylines else [graph.edges[int(i)].segments for i in edge_ids]),
        'box_size': None if graph.box_size is None else graph.box_size.tolist(),
        'provenance': provenance or {},
        'scope': ('original polyline segment interchange; no beam law, joint law or volume mesh'
                  if polylines else 'straight line interchange; no beam law, joint law or volume mesh'),
    })
    try:
        import meshio
    except ImportError as exc:
        raise ImportError('Optional line export requires meshio; install meshio==5.3.5') from exc
    manifest['meshio_version'] = meshio.__version__
    mesh = meshio.Mesh(positions, [('line', np.array(connectivity, dtype=np.int64))],
                       point_data=pd, cell_data={k: [v] for k, v in cd.items()})
    return mesh, manifest


def write_vtu_bundle(directory, graph, **kwargs):
    """Publish a new directory containing network.vtu and manifest.json.

    Existing destinations are never overwritten. A sibling staging directory is
    removed on failure. Directory publication assumes ordinary local filesystem
    rename semantics; concurrent writers to the same destination are unsupported.
    """
    return _write_bundle(directory, lambda: to_meshio(graph, **kwargs))


def write_polyline_vtu_bundle(directory, graph, *, length_unit, provenance=None):
    """Write ordered original polyline geometry and lineage to a new VTU bundle.

    See :func:`to_polyline_meshio` for field semantics and :func:`write_vtu_bundle`
    for the publication contract. Neither function overwrites an existing bundle.
    """
    return _write_bundle(directory, lambda: to_polyline_meshio(
        graph, length_unit=length_unit, provenance=provenance))


def _write_bundle(directory, prepare):
    target = Path(directory)
    if target.exists():
        raise FileExistsError(f'export destination already exists: {target}')
    mesh, manifest = prepare()
    staging = Path(tempfile.mkdtemp(prefix=f'.{target.name}-', dir=target.parent))
    try:
        vtu = staging / 'network.vtu'
        mesh.write(vtu, file_format='vtu')
        manifest['mesh_sha256'] = hashlib.sha256(vtu.read_bytes()).hexdigest()
        (staging / 'manifest.json').write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        if target.exists():
            raise FileExistsError(f'export destination already exists: {target}')
        os.rename(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target
