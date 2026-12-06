# SPDX-License-Identifier: MIT
"""Compare fracture-onset sensitivity to lateral grip restraint.

Run from the source checkout: python -m examples.fracture_grip_onset --seed 11
"""
import argparse
import json
import math

import numpy as np
from scipy.sparse import diags

from fibernet.sim.fracture import FractureConfig, FractureSolver, _engine, _sparse
from .fracture_scan import FULL_UM, POISSON, SEEDS, SPACING_M, STRENGTH_PA, YOUNG_PA, make_network


SPRING_RATIOS = (0., .03, .1, .3, 1., 100.)


def _threshold(K, forecast, beam_terms, g, p, k):
    """Analyze one pre-onset stiffness matrix; None denotes locked lateral DOFs."""
    order = g['order']
    index = {node: i for i, node in enumerate(order)}
    points = np.array([g['positions'][i] for i in order])
    held, loaded = set(g['fixed']), set(g['loaded'])
    grip = held | loaded
    diagonal = np.zeros(K.shape[0])
    if k:
        diagonal[[6 * index[i] for i in grip]] = k
    operator = K + diags(diagonal, format='csr') if k else K
    axes = range(6) if k is None else (1, 2, 3, 4, 5)
    constrained = {6 * index[i] + d: float(i in loaded and d == 1)
                   for i in sorted(grip) for d in axes}
    if k == 0.:
        # Fix only the global X-translation gauge in the laterally free limit.
        center = g['fixed'][len(g['fixed']) // 2]
        constrained[6 * index[center]] = 0.

    def solve(stroke):
        prescribed = {d: stroke * value for d, value in constrained.items()}
        u, reactions, _, _ = _sparse.solve_sparse(
            operator, prescribed, omitted_dofs=[], characteristic_length_m=p['characteristic_length_m'],
            profile_name=_sparse.LARGE_PROFILE, factorization_forecast=forecast)
        external = -diagonal * u
        dofs = list(prescribed)
        external[dofs] += reactions[dofs]
        external_forces = external.reshape(-1, 6)[:, :3]
        external_moments = external.reshape(-1, 6)[:, 3:] + np.cross(points, external_forces)
        normalizer = np.linalg.norm(external_forces, axis=1).sum()
        spring_energy = .5 * float(u @ (diagonal * u))
        work = .5 * math.fsum(float(reactions[i]) * x for i, x in prescribed.items())
        if work <= 0. or normalizer <= 0.:
            raise ValueError('Expected positive grip work and a nonzero reaction')
        residual = max(
            np.linalg.norm(K @ u - external) / normalizer,
            np.linalg.norm(external_forces.sum(axis=0)) / normalizer,
            np.linalg.norm(external_moments.sum(axis=0)) / (normalizer * p['characteristic_length_m']),
            abs(.5 * float(u @ (K @ u)) + spring_energy - work) / work,
        )
        if not math.isfinite(residual) or residual > 1e-8:
            raise ValueError('Grip force, moment, or work balance failed')
        criteria = []
        for e, R in beam_terms:
            glob = e['stiffness'] @ u[e['dofs']]
            local = np.concatenate([R @ glob[j:j + 3] for j in (0, 3, 6, 9)]).tolist()
            criteria.append(_engine.stress_envelope(local, p)['criterion'])
        reaction = math.fsum(float(reactions[6 * index[i] + 1]) for i in sorted(loaded))
        return reaction, criteria, float(residual), spring_energy

    reference = p['reference_displacement_m']
    force, criteria, residual, _ = solve(reference)
    maximum = max(criteria)
    if not math.isfinite(maximum) or maximum <= 0.:
        raise ValueError('Expected a finite positive failure criterion')
    threshold = reference / maximum * (1. + 1e-12)
    if not 0. < threshold <= p['maximum_displacement_m']:
        raise ValueError('The predicted onset is outside this example\'s loading range')
    onset_force, criteria, checked, spring_energy = solve(threshold)
    if abs(max(criteria) - 1.) > 1e-8 or not math.isclose(onset_force, force * threshold / reference, rel_tol=1e-8):
        raise ValueError('The independent solve did not confirm the onset threshold')
    members = []
    for (e, _), criterion in zip(beam_terms, criteria):
        if criterion >= 1. - p['numerics']['event_tol']:
            a, b = e['node_ids']
            members.append(dict(edge_id=int(e['id']), endpoint_node_ids=[int(a), int(b)],
                                reference_endpoints_m=[g['positions'][a], g['positions'][b]],
                                touches_grip=bool({a, b} & grip), criterion=criterion))
    return dict(lateral_stiffness_N_per_m_per_node=k, initial_axial_stiffness_N_per_m=force / reference,
                onset_displacement_m=threshold, onset_reaction_N=onset_force,
                onset_members=members, spring_energy_at_onset_J=spring_energy,
                equilibrium_and_work_relative_error=max(residual, checked))


def compare_grips(seed=11):
    """Sweep one lateral grip stiffness on the same notched reference frame."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError('Choose an existing fracture-scan seed: 11, 23 or 37')
    graph, low, high, notch = make_network(seed)
    config = FractureConfig(YOUNG_PA, POISSON, STRENGTH_PA, STRENGTH_PA, axis=1,
                            maximum_displacement_m=FULL_UM * 1e-6, reference_displacement_m=1e-6)
    solver = FractureSolver(graph, config, fixed_nodes=low, loaded_nodes=high,
                            length_unit='m', initially_broken_edges=notch)
    g, p = solver.geometry, solver.parameters
    order = g['order']
    network = dict(nodes=[dict(id=i, position=g['positions'][i]) for i in order],
                   segments=[dict(id=e, node_i=a, node_j=b)
                             for (e, a, b), active in zip(g['original_edges'], g['initial_mask']) if active])
    K, actual, elements, forecast = _sparse.assemble_sparse(
        network, diameter_m=p['diameter_m'], young_modulus_Pa=p['young_modulus_Pa'],
        poisson_ratio=p['poisson_ratio'], model='timoshenko', kappa=p['shear_coefficient'],
        profile_name=_sparse.LARGE_PROFILE)
    if list(actual) != order:
        raise ValueError('The stiffness order must match the reference node IDs')
    ref = _sparse.numeric_modules()[3]
    terms = [(e, ref.triad(*(g['positions'][i] for i in e['node_ids']))[1]) for e in elements]
    axial = YOUNG_PA * math.pi * (p['diameter_m'] / 2.) ** 2 / SPACING_M
    clamped = _threshold(K, forecast, terms, g, p, None)
    sweeps = [dict(stiffness_over_reference_EA_per_L=r, **_threshold(K, forecast, terms, g, p, r * axial))
              for r in SPRING_RATIOS]
    return dict(seed=seed, geometry_sha256=solver.binding['geometry_sha256'],
                initially_broken_edge_ids=sorted(notch), reference_strut_axial_stiffness_N_per_m=axial,
                scope='first threshold only; fixed rotations; no damage propagation or grip calibration',
                laterally_locked=clamped, lateral_spring_cases=sweeps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=11, choices=SEEDS)
    args = parser.parse_args(argv)
    print(json.dumps(compare_grips(args.seed), allow_nan=False))


if __name__ == '__main__':
    main()
