"""Synthetic handoff of periodic welded-frame kinematics to DC conductivity."""
import numpy as np

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import homogenize_periodic_frame
from fibernet.sim.linear_transport import solve_periodic_linear_transport
from fibernet.sim.tet4_dc import solve_dc_tet4
from test_tet4_dc_tensor import fixture, voltages


def test_heterogeneous_periodic_frame_to_solid_dc_tangent():
    rng = np.random.default_rng(19)
    n = 3
    lattice = np.indices((n, n, n)).reshape(3, -1).T
    node_ids = np.arange(len(lattice), dtype=np.int64) + 2**54
    row = np.arange(len(lattice)).reshape(n, n, n)
    cell = np.array([[1., .2, .1], [.03, 1.1, .2], [.02, .1, .9]]) * 1e-3
    points = ((lattice + rng.uniform(-.08, .08, lattice.shape)) / n) @ cell.T
    ends, shifts = [], []
    for i, q in enumerate(lattice):
        for step in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]):
            dest = q + step
            ends.append([i, row[tuple(dest % n)]])
            shifts.append(dest // n)
    ends, shifts = np.asarray(ends), np.asarray(shifts)
    ids = np.arange(len(ends), dtype=np.int64) + 2**55
    radii = rng.uniform(7e-6, 12e-6, len(ends))
    d = points[ends[:, 1]] - points[ends[:, 0]] + shifts @ cell.T
    lengths = np.linalg.norm(d, axis=1)
    g = rng.uniform(8e3, 2e4, len(ends)) * np.pi * radii**2 / lengths
    image = dict(zip(map(int, ids), shifts))
    materials = {int(e): Material(youngs_modulus=float(v), poissons_ratio=.3)
                 for e, v in zip(ids, rng.uniform(3e7, 1e8, len(ids)))}

    def graph(position):
        return StructureGraph.from_dict(dict(dimension=3,
            nodes=[dict(id=int(i), position=p.tolist()) for i, p in zip(node_ids, position)],
            edges=[dict(id=int(e), node_i=int(node_ids[i]), node_j=int(node_ids[j]),
                        radius=float(r)) for e, (i, j), r in zip(ids, ends, radii)]))

    base = graph(points)
    frame = homogenize_periodic_frame(base, cell, image, length_unit="m",
                                     material_override=materials)
    assert frame.fluctuation_node_ids == tuple(node_ids)
    fluctuation = frame.translation_fluctuation_m[:, :, 0]
    H = np.diag([1., 0., 0.])
    du = fluctuation[ends[:, 1]] - fluctuation[ends[:, 0]]
    dl = np.einsum("ij,ij->i", d, d @ H.T + du) / lengths**2

    def conduction(F, u, g_values):
        return solve_periodic_linear_transport(graph(points @ F.T + u),
            F @ cell, image, dict(zip(map(int, ids), g_values)), length_unit="m")

    electrical = conduction(np.eye(3), np.zeros_like(points), g)
    K = electrical.conductivity_S_per_m
    assert electrical.winding_rank == 3
    assert electrical.edge_ids == tuple(ids)
    I = electrical.edge_current_A_per_lattice_V @ cell.T
    Q = np.einsum("mi,mj,m->mij", I, I, 1/g) / np.linalg.det(cell)
    np.testing.assert_allclose(Q.sum(axis=0), K, rtol=1e-10, atol=1e-10)
    # Explicit constant-volume, constant-resistivity fiber law.
    derivative = H @ K + K @ H.T - np.trace(H) * K - 2*np.einsum("m,mij->ij", dl, Q)
    b = fixture()
    electrodes = voltages(b)

    def solid(tensor):
        return solve_dc_tet4(b, conductivity_S_per_m_by_material={1: tensor},
                             electrode_voltage_V_by_id=electrodes)

    result = solid(K)
    xyz = b.points * 1e-3
    V = np.abs(np.linalg.det(xyz[b.tetrahedra[:, 1:]] -
                              xyz[b.tetrahedra[:, 0, None]])) / 6
    grad = -np.linalg.solve(K, result.current_density_A_per_m2.T).T
    power_derivative = np.einsum("m,mi,ij,mj", V, grad, derivative, grad)
    h = 1e-5
    tensors = []
    for sign in (-1, 1):
        F = np.eye(3) + sign*h*H
        current_lengths = np.linalg.norm(d @ F.T + sign*h*du, axis=1)
        tensors.append(conduction(F, sign*h*fluctuation,
                                  g*(lengths/current_lengths)**2).conductivity_S_per_m)
    finite = (tensors[1] - tensors[0]) / (2*h)
    np.testing.assert_allclose(finite, derivative, rtol=2e-6, atol=1e-7)
    power_fd = (solid(tensors[1]).total_joule_power_W -
                solid(tensors[0]).total_joule_power_W)/(2*h)
    np.testing.assert_allclose(power_fd, power_derivative, rtol=2e-6, atol=1e-11)
