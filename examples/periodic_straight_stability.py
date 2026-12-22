"""A converged straight periodic equilibrium can have a downhill mode.

The example uses a fixed-cell admissible displacement and rotation of one
beam's interior stations. Negative analytical curvature rules out a local
minimum of this discrete energy; it does not determine continuum stability
or provide a critical-load or postbuckling solver.
Requires the optional native Exudyn backend, but not the optional tangent.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import solve_periodic_frame_response


CELL_LENGTH_M = 4e-3
RADIUS_M = 22e-6
YOUNG_PA = 9e8
POISSON = .31
AMPLITUDES_M = (1e-6, .5e-6, .25e-6)


def make_frame():
    """Three winding loops welded at their origin, with an oblique link."""
    base = 2**54 + 20
    xyz = CELL_LENGTH_M * np.array([
        [0, 0, 0], [.5, 0, 0], [0, 1/3, 0], [0, 2/3, 0],
        [0, 0, 1/3], [0, 0, 2/3],
    ])
    members = [
        (0, 1, (0, 0, 0)), (1, 0, (1, 0, 0)),
        (0, 2, (0, 0, 0)), (2, 3, (0, 0, 0)), (3, 0, (0, 1, 0)),
        (0, 4, (0, 0, 0)), (4, 5, (0, 0, 0)), (5, 0, (0, 0, 1)),
        (3, 5, (0, 0, 0)),
    ]
    nodes = [dict(id=base+i, position=x.tolist()) for i, x in enumerate(xyz)]
    edges = [dict(id=base+200+i, node_i=base+a, node_j=base+b,
                  radius=RADIUS_M*(.8 if i == 8 else 1.))
             for i, (a, b, _) in enumerate(members)]
    shifts = {e["id"]: shift for e, (_, _, shift) in zip(edges, members)}
    return StructureGraph.from_dict(dict(dimension=3, nodes=nodes, edges=edges)), shifts


def _left_jacobian(w):
    x, y, z = w
    K = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    t = np.linalg.norm(w)
    if t < 1e-4:
        a, b = .5-t*t/24, 1/6-t*t/120
    else:
        a, b = (1-np.cos(t))/t**2, (t-np.sin(t))/t**3
    return np.eye(3) + a*K + b*(K@K)


def _beam_energy(x, Q, lengths, radius):
    area, I = np.pi*radius**2, np.pi*radius**4/4
    E, G = YOUNG_PA, YOUNG_PA/(2*(1+POISSON))
    section = np.array([E*area, .9*G*area, .9*G*area, 2*G*I, E*I, E*I])
    U = 0.
    for i, ell in enumerate(lengths):
        w = Rotation.from_matrix(Q[i].T@Q[i+1]).as_rotvec()
        v = np.linalg.solve(_left_jacobian(w), Q[i].T@(x[i+1]-x[i]))
        strain_length = np.r_[v-[ell, 0., 0.], w]
        U += .5 * (section @ strain_length**2) / ell
    return float(U)


def evaluate(axial_strain, subdivisions, amplitudes_m=AMPLITUDES_M):
    graph, shifts = make_frame()
    q = solve_periodic_frame_response(
        graph, CELL_LENGTH_M*np.eye(3), shifts, np.diag([1+axial_strain, 1., 1.]),
        length_unit="m", material_override=Material(youngs_modulus=YOUNG_PA, poissons_ratio=POISSON),
        subdivisions=subdivisions, load_steps=32,
    )
    a, b = tuple(sorted(q.edge_geometry))[:2]
    members = (q.edge_geometry[a], q.edge_geometry[b])
    poses = [(s.centerline_nodes_relative_m, s.station_director_matrices,
              s.initial_segment_arc_lengths_m) for s in members]
    U0 = _beam_energy(*poses[0], RADIUS_M)
    # The other axis loops and brace are unchanged by pure axial X compression.
    U = U0 + _beam_energy(*poses[1], RADIUS_M)
    x, Q, lens = poses[0]
    t = np.linspace(0., 1., len(x))
    ell_current = np.linalg.norm(x[-1] - x[0])
    deltas = []
    for h in amplitudes_m:
        pair = []
        for amp in (h, -h):
            y = x.copy()
            y[:, 2] += amp*np.sin(np.pi*t)**2
            y[[0, -1]] = x[[0, -1]]
            r = np.zeros_like(x)
            r[:, 1] = -np.arctan(amp*np.pi*np.sin(2*np.pi*t)/ell_current)
            r[[0, -1]] = 0.
            pair.append(_beam_energy(y, Rotation.from_rotvec(r).as_matrix()@Q, lens, RADIUS_M)-U0)
        deltas.append(tuple(pair))
    return q, float(U), np.asarray(deltas)


def straight_direction_curvature(station, radius=RADIUS_M):
    """Analytical d²U/dh² in N/m for this +X straight branch and sin² mode."""
    x = station.centerline_nodes_relative_m
    Q = station.station_director_matrices
    ell = station.initial_segment_arc_lengths_m
    chords = np.diff(x, axis=0)
    if (len(x) < 3 or x.shape != (len(ell)+1, 3) or Q.shape != (len(x), 3, 3)
            or not (np.isfinite(x).all() and np.isfinite(Q).all() and np.isfinite(ell).all())
            or np.any(ell <= 0) or np.any(chords[:, 0] <= 0)
            or np.max(abs(chords[:, 1:])) > 1e-13 or np.max(abs(Q-Q[0])) > 1e-11
            or np.linalg.norm(Q[0, :, 0]-[1., 0., 0.]) > 1e-11
            or np.linalg.norm(Q[0].T@Q[0]-np.eye(3)) > 1e-11
            or abs(np.linalg.det(Q[0])-1.) > 1e-11):
        raise ValueError("expected a straight +X member with constant proper directors")

    t = np.linspace(0., 1., len(x))
    f = np.sin(np.pi*t)**2
    g = np.pi*np.sin(2*np.pi*t)/(x[-1, 0]-x[0, 0])
    f[[0, -1]] = g[[0, -1]] = 0.
    df, dg = np.diff(f), np.diff(g)
    mid = .5*(g[1:]+g[:-1])
    d0 = chords[:, 0]
    # The axial screw displacement is d0 + a2*h² + O(h⁴).
    # The transverse magnitude at first order is |h*(df-d0*mid)|.
    a2 = mid*df-d0*(.5*mid**2-dg**2/24)
    area, I = np.pi*radius**2, np.pi*radius**4/4
    E, G = YOUNG_PA, YOUNG_PA/(2*(1+POISSON))
    geometric = 2*E*area*(d0-ell)*a2
    shear = .9*G*area*(df-d0*mid)**2
    bending = E*I*dg**2
    return float(np.sum((geometric+shear+bending)/ell))


if __name__ == "__main__":
    for n in (4, 8):
        for strain in (-.0001, -.02):
            result, energy, changes = evaluate(strain, n)
            print(f"{n} elements/member, strain {strain:+.2%}, Pxx {result.first_piola_Pa[0, 0]:+.6g} Pa")
            print(f"  native / independent U {result.strain_energy_J:.6g} / {energy:.6g} J")
            station = result.edge_geometry[min(result.edge_geometry)]
            curvature = straight_direction_curvature(station)
            centered = changes[-1].sum()/AMPLITUDES_M[-1]**2
            print(f"  analytical / finite-difference curvature {curvature:+.6g} / {centered:+.6g} N/m")
