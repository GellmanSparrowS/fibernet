"""Prescribed harmonic motion of a welded 3-D Euler–Bernoulli frame.

This is a bounded example, not a new solver API. No inertia or numerical
damping. Axial and bending use E, torsion uses G; no transverse shear.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.sim.fem import BeamFrameFEM
from fibernet.units import LENGTH_FACTORS


@dataclass(frozen=True)
class HarmonicFrame:
    node_ids: tuple
    edge_ids: tuple
    angular_frequency_rad_s: float
    displacement_m_and_rad: np.ndarray
    reaction_N_and_Nm: np.ndarray
    loss_per_cycle_J: float
    edge_loss_per_cycle_J: np.ndarray


def solve(graph, *, length_unit, angular_frequency_rad_s, materials_by_id, prescribed_by_id):
    """Example workflow for amplitudes with exp(+i omega t).

    materials_by_id provides (E law, G law) per stable edge ID. Each law is a
    LinearViscoelasticMaterial. These are section moduli, not an arbitrary
    three-dimensional continuum with a complex Poisson ratio. Motion values
    give all six components in SI, irrespective of graph geometry units.
    Clamp a node with six zeros. Prescribed reactions act on the frame.
    """
    if not isinstance(graph, StructureGraph) or graph.dimension != 3:
        raise ValueError("a three-dimensional StructureGraph is required")
    if not isinstance(length_unit, str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("an explicit geometry length unit is required")
    if (isinstance(angular_frequency_rad_s, (bool, np.bool_))
            or not isinstance(angular_frequency_rad_s, Real)
            or not np.isfinite(angular_frequency_rad_s) or angular_frequency_rad_s < 0):
        raise ValueError("angular frequency must be finite and nonnegative")
    if not isinstance(materials_by_id, Mapping) or not isinstance(prescribed_by_id, Mapping):
        raise ValueError("materials and prescribed motion must map stable IDs to values")
    ids = tuple(sorted(graph.nodes))
    keys = tuple(sorted(graph.edges))
    if not 2 <= len(ids) <= 48 or not 1 <= len(keys) <= 96:
        raise ValueError("example is limited to 48 nodes and 96 beams")
    def valid_ids(mapping, keys):
        return all(isinstance(k, Integral) and not isinstance(k, (bool, np.bool_))
                   and k in keys for k in mapping)
    if not valid_ids(materials_by_id, keys) or set(materials_by_id) != set(keys):
        raise ValueError("supply E and G material laws for every stable edge ID")
    if not prescribed_by_id or not valid_ids(prescribed_by_id, ids):
        raise ValueError("prescribed motion requires known stable node IDs")
    scale = LENGTH_FACTORS[length_unit]
    raw = np.asarray([graph.nodes[k].position for k in ids], dtype=float)
    xyz = (raw - raw[0]) * scale
    idx = {k: i for i, k in enumerate(ids)}
    connected = [set() for _ in ids]
    radii = []
    connectivity = []
    E = []
    G = []
    for edge_id in keys:
        edge = graph.edges[edge_id]
        if edge.internal_points is not None and np.size(edge.internal_points):
            raise ValueError("provide straight two-node beams; curves are not approximated")
        i, j = idx[edge.node_i], idx[edge.node_j]
        connected[i].add(j)
        connected[j].add(i)
        connectivity.append((i, j))
        radii.append(edge.radius * scale)
        laws = materials_by_id[edge_id]
        if (not isinstance(laws, (tuple, list)) or len(laws) != 2
                or not all(isinstance(law, LinearViscoelasticMaterial) for law in laws)):
            raise ValueError("each edge requires a pair of E and G material laws")
        E.append(laws[0].complex_modulus(angular_frequency_rad_s))
        G.append(laws[1].complex_modulus(angular_frequency_rad_s))
    endpoints = np.asarray(connectivity)
    radii = np.asarray(radii)
    length = np.linalg.norm(xyz[endpoints[:, 1]] - xyz[endpoints[:, 0]], axis=1)
    if (not np.isfinite(length).all() or not np.isfinite(radii).all()
            or np.any(length <= 1e-12) or np.any(radii <= 0)
            or np.any(radii > length / 10)):
        raise ValueError("unresolved straight slender circular beam geometry")
    # Do not certify disconnected floating mechanisms, including at zero frequency.
    anchored = {idx[k] for k in prescribed_by_id}
    done = set(anchored)
    frontier = list(anchored)
    for i in frontier:
        new = connected[i] - done
        frontier.extend(new)
        done.update(new)
    if len(done) != len(ids) or any(not nbr for nbr in connected):
        raise ValueError("every connected component must be supported; no isolated nodes")
    q = np.zeros((len(ids), 6), dtype=complex)
    for k, value in prescribed_by_id.items():
        value = np.asarray(value)
        if value.shape != (6,) or value.dtype.kind not in "fiuc" or not np.isfinite(value).all():
            raise ValueError("prescribed motion must contain six finite amplitudes")
        q[idx[k]] = value
    C = np.concatenate([6*i + np.arange(6) for i in sorted(anchored)])
    free = np.setdiff1d(np.arange(q.size), C)
    L = float(np.median(length))
    t = np.tile([L, L, L, 1., 1., 1.], len(ids))
    q = q.ravel() / t
    owner = BeamFrameFEM(1., .3)
    unit_e = [SimpleNamespace(youngs_modulus=1., shear_modulus=0.)] * len(keys)
    unit_g = [SimpleNamespace(youngs_modulus=0., shear_modulus=1.)] * len(keys)
    K = np.zeros((len(q), len(q)), dtype=complex)
    parts = []
    for row, (i, j) in enumerate(endpoints):
        dof = np.r_[6*i+np.arange(6), 6*j+np.arange(6)]
        def unit(materials):
            return owner._assemble_3d_physical_stiffness(
                endpoints.T, xyz, radii, materials, [row], len(q))[dof, :][:, dof].toarray()
        I = np.ix_(dof, dof)
        S = (E[row]*unit(unit_e) + G[row]*unit(unit_g)) * (t[dof, None]*t[dof])
        K[I] += S
        parts.append((dof, S.imag))
    if not np.isfinite(K).all():
        raise ValueError("unrepresentable complex section stiffness")
    if len(free):
        A = K[np.ix_(free, free)]
        # For passive storage/loss operators, their sum certifies shared nullity.
        H = A.real + A.imag
        magnitude = np.max(abs(H))
        if not np.isfinite(magnitude) or magnitude == 0:
            raise ValueError("unsupported zero stiffness at this frequency")
        H = H / magnitude
        eigen = np.linalg.eigvalsh((H+H.T)*.5)
        if eigen[0] <= 128 * np.finfo(float).eps * len(free) * eigen[-1]:
            raise ValueError("unresolved stiffness or mechanism at this frequency")
        q[free] = np.linalg.solve(A/magnitude, -(K[np.ix_(free,C)]/magnitude) @ q[C])
    force = K @ q
    amplitude = abs(K) @ abs(q)
    if (not np.isfinite(q).all() or not np.isfinite(force).all() or not np.isfinite(amplitude).all()
            or np.any(abs(force[free]) > 1e-10 * amplitude[free])):
        raise ValueError("unresolved force and moment balance")
    loss = []
    for dof, D in parts:
        y = q[dof]
        value = np.pi * np.vdot(y, D @ y).real
        bound = np.pi * (abs(y) @ abs(D) @ abs(y))
        if not np.isfinite([value, bound]).all() or value < -1e-12 * bound:
            raise ValueError("nonpassive or unresolved edge dissipation")
        loss.append(max(0.,value))
    loss = np.asarray(loss, dtype=float)
    boundary = np.pi * np.vdot(q[C], force[C]).imag
    total = float(loss.sum())
    # Boundary work can subtract large reversible terms; reject unresolved loss.
    work_resolution = np.pi * np.linalg.norm(abs(q[C])) * np.linalg.norm(amplitude[C])
    if (not np.isfinite([boundary,total,work_resolution]).all()
            or abs(boundary-total) > 1e-8*total + 256*np.finfo(float).eps*work_resolution):
        raise ValueError("unresolved boundary work and material loss")
    displacement = q*t
    reaction = force/t
    if not np.isfinite(displacement).all() or not np.isfinite(reaction).all():
        raise ValueError("unrepresentable SI displacement or reaction")
    return HarmonicFrame(ids,keys,float(angular_frequency_rad_s),displacement.reshape(-1,6),
                         reaction.reshape(-1,6),total,loss)


def main():
    graph = StructureGraph(dimension=3)
    a = graph.add_node([0, 0, 0])
    b = graph.add_node([10, 0, 0])
    c = graph.add_node([17, 4, 3])
    keys = [graph.add_edge(i,j,radius=.15) for i,j in ((a,b),(b,c),(a,c))]
    E = LinearViscoelasticMaterial(120e6, ((180e6,.2),))
    G = LinearViscoelasticMaterial(48e6, ((72e6,.2),))
    for omega in (.1, 5., 50.):
        result = solve(graph, length_unit="mm", angular_frequency_rad_s=omega,
                       materials_by_id={k:(E,G) for k in keys},
                       prescribed_by_id={a:np.zeros(6),c:[3e-6,1e-6,0.,0.,1e-4,0.]})
        print(f"{omega:g} rad/s: {result.loss_per_cycle_J:.4g} J dissipated per cycle")


if __name__ == "__main__":
    main()
