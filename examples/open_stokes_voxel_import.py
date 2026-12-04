"""Source example: a true-pore boolean grid as a fixed-geometry Stokes duct.

From the source checkout, run `python -m examples.open_stokes_voxel_import`
to inspect a 4×2×2 synthetic duct (2, 3, 5 µm pitches). Add `--solve` only
with the supported optional native open-Stokes runtime installed. No image
reading, thresholding, periodic wrapping, smoothing or repair is performed.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, permutations, product
import json
from numbers import Real

import numpy as np

from fibernet.io.tet4_meshio import Tet4Bundle


_MAX_GRID = 1_000_000
_MAX_OCCUPIED = 50_000
_MAX_TETS = 22_000
_MAX_POINTS = 8_000
_MAX_DOFS = 125_000


def _spanning(voxels, stop):
    """Consume the set, selecting exactly one face-connected spanning body."""
    span = None
    discarded = 0
    while voxels:
        start = voxels.pop()
        body, queue = {start}, [start]
        low = high = False
        while queue:
            point = queue.pop()
            low |= point[0] == 0
            high |= point[0] == stop
            for axis in range(3):
                for shift in (-1, 1):
                    peer = tuple(v + (shift if i == axis else 0)
                                 for i, v in enumerate(point))
                    if peer in voxels:
                        voxels.remove(peer)
                        body.add(peer)
                        queue.append(peer)
        if low and high:
            if span is not None:
                raise ValueError('Multiple face-connected spanning pore bodies are unsupported')
            span = body
        else:
            discarded += len(body)
    if span is None:
        raise ValueError('No face-connected pore body spans the original end planes')
    return span, discarded


def _closed_boundary(faces):
    """Closed edge and vertex links on the exposed triangular boundary."""
    edges = Counter()
    links = defaultdict(lambda: defaultdict(set))
    for a, b, c in faces:
        edges.update(((a, b), (a, c), (b, c)))
        for v, p, q in ((a, b, c), (b, c, a), (c, a, b)):
            links[v][p].add(q)
            links[v][q].add(p)
    if any(count != 2 for count in edges.values()):
        raise ValueError('Nonmanifold pore boundary edge (possible pure-edge contact)')
    for link in links.values():
        if any(len(adjacent) != 2 for adjacent in link.values()):
            raise ValueError('Nonmanifold pore boundary vertex link')
        start = next(iter(link))
        seen, queue = {start}, [start]
        while queue:
            fresh = link[queue.pop()] - seen
            seen.update(fresh)
            queue.extend(fresh)
        if len(seen) != len(link):
            raise ValueError('Disconnected pore boundary vertex link (possible pure-corner contact)')


def prepare_voxel_duct(pore, *, pitch_m, flow_axis):
    """Return (Tet4Bundle, accounting) for one straight-cut, voxel-faithful pore domain.

    `pore` is a nonempty rank-three bool ndarray with True=pore. Positive
    metre-valued `pitch_m` is a scalar or triplet in original array order.
    The positive `flow_axis` index direction maps to solver +x by a cyclic
    permutation. Zero is the grid corner, not a scanner/world origin.
    Only a unique six-neighbor spanning body is meshed. Disconnected
    nonspanning pockets are counted and omitted; branches attached to the
    spanning component remain. This is not periodic or a permeability fit.
    """
    if (not isinstance(pore, np.ndarray) or np.ma.isMaskedArray(pore)
            or pore.ndim != 3 or pore.dtype != np.dtype(bool) or not pore.size):
        raise ValueError('pore must be a nonempty rank-three bool ndarray (True=pore)')
    if pore.size > _MAX_GRID:
        raise ValueError('Input voxel grid exceeds the example budget')
    if type(flow_axis) is not int or not 0 <= flow_axis < 3:
        raise ValueError('flow_axis must be an integer array axis 0, 1 or 2')
    if pore.shape[flow_axis] < 2:
        raise ValueError('At least two voxel layers are needed along the flow axis')
    if isinstance(pitch_m, Real):
        pitch_m = (pitch_m,) * 3
    if (not isinstance(pitch_m, (tuple, list, np.ndarray))
            or np.shape(pitch_m) != (3,)
            or any(not isinstance(x, Real) or isinstance(x, (bool, np.bool_))
                   for x in pitch_m)):
        raise ValueError('pitch_m must contain three positive finite real lengths in metres')
    try:
        pitches = tuple(float(x) for x in pitch_m)
    except (OverflowError, ValueError) as exc:
        raise ValueError('pitch_m must contain representable metre lengths') from exc
    if any(not np.isfinite(x) or x <= 0. for x in pitches):
        raise ValueError('pitch_m must contain three positive finite real lengths in metres')
    axes = tuple((flow_axis + i) % 3 for i in range(3))
    oriented = pore.transpose(axes)
    dx, dy, dz = (pitches[i] for i in axes)
    extent = tuple(n * h for n, h in zip(oriented.shape, (dx, dy, dz)))
    if (not 1e-10 <= extent[0] <= 1. or not all(np.isfinite(extent))
            or max(extent) / extent[0] > 20. or max(dx, dy, dz) / min(dx, dy, dz) > 1e5):
        raise ValueError('Physical span, aspect or cell anisotropy exceeds the example limits')
    n_occupied = int(np.count_nonzero(oriented))
    if n_occupied > _MAX_OCCUPIED:
        raise ValueError('Occupied voxel count exceeds the example labeling budget')
    occupied = {tuple(map(int, v)) for v in np.argwhere(oriented)}
    stop = oriented.shape[0] - 1
    body, discarded = _spanning(occupied, stop)
    if 6 * len(body) > _MAX_TETS:
        raise ValueError('Retained pore exceeds the open-Stokes tetrahedron budget')

    corner_offsets = tuple(product((0, 1), repeat=3))
    corners = set()
    for cell in body:
        corners.update(tuple(a + b for a, b in zip(cell, off)) for off in corner_offsets)
        if len(corners) > _MAX_POINTS:
            raise ValueError('Retained pore exceeds the open-Stokes vertex budget')
    lattice = np.asarray(sorted(corners), dtype=np.int64)
    index = {tuple(v): i for i, v in enumerate(lattice)}
    patterns = []
    for order in permutations(range(3)):
        step = np.vstack(([0, 0, 0], np.cumsum(np.eye(3, dtype=int)[list(order)], axis=0)))
        if sum(a > b for a, b in combinations(order, 2)) % 2:
            step[[1, 2]] = step[[2, 1]]
        patterns.append(step)
    tets = np.asarray([[index[tuple(v)] for v in step + cell]
                       for cell in sorted(body) for step in patterns], dtype=np.int64)
    faces, edges = Counter(), set()
    for row in tets:
        v = sorted(map(int, row))
        edges.update(combinations(v, 2))
        faces.update(combinations(v, 3))
        if 4 * len(lattice) + 3 * len(edges) > _MAX_DOFS:
            raise ValueError('Retained pore exceeds the open-Stokes P2/P1 DOF budget')
    if any(count not in (1, 2) for count in faces.values()):
        raise ValueError('Nonconforming pore tetrahedral faces')
    boundary = [face for face, count in faces.items() if count == 1]
    _closed_boundary(boundary)
    caps = tuple(sum(all(lattice[v, 0] == plane for v in face) for face in boundary)
                 for plane in (0, stop + 1))
    expected = tuple(2 * sum(v[0] == layer for v in body) for layer in (0, stop))
    if caps != expected or not all(caps) or sum(caps) == len(boundary):
        raise ValueError('Pore boundary must have two complete original end caps and walls')

    points = lattice * np.asarray((dx, dy, dz))
    bundle = Tet4Bundle(points, tets, np.arange(len(points)), np.arange(len(tets)),
                        np.ones(len(tets), dtype=int),
                        {1: dict(young_modulus_pa=1., poisson_ratio=.3)}, 'm')
    # Interchange metadata requires these elastic placeholders; Stokes ignores them.
    accounting = dict(array_shape=pore.shape, solver_axes_from_array=axes,
                      array_origin_corner_m=(0., 0., 0.),
                      array_pitch_m=pitches, solver_box_extent_m=extent,
                      occupied_voxels=n_occupied, retained_voxels=len(body),
                      discarded_nonspanning_voxels=discarded,
                      pore_volume_m3=len(body) * dx * dy * dz,
                      inlet_triangles=caps[0], outlet_triangles=caps[1],
                      inlet_area_m2=caps[0] * dy * dz / 2,
                      outlet_area_m2=caps[1] * dy * dz / 2,
                      wall_triangles=len(boundary) - sum(caps),
                      nodes=len(points), tetrahedra=len(tets),
                      raw_p2_p1_dofs=4 * len(lattice) + 3 * len(edges))
    return bundle, accounting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solve', action='store_true', help='use the optional native Stokes runtime')
    args = parser.parse_args()
    bundle, accounting = prepare_voxel_duct(
        np.ones((4, 2, 2), dtype=bool), pitch_m=(2e-6, 3e-6, 5e-6), flow_axis=0)
    if args.solve:
        from fibernet.sim.tet4_open_stokes import solve_open_pressure_stokes
        answer = solve_open_pressure_stokes(bundle, viscosity_Pa_s=1e-3, pressure_drop_Pa=.01)
        accounting['flow_m3_s'] = answer.axial_flow_m3_s
    print(json.dumps(accounting, sort_keys=True))


if __name__ == '__main__':
    main()
