"""Residual charge and normal reactions after a prescribed leak starts.

Run from a source checkout: python -m examples.electrostatic_charge_decay

Three synthetic charged fibers are above an ideal grounded plane. The field is
evaluated on a fixed reference graph; raised point stops measure the static
normal response. The explicit leakage path is distinct from the field boundary.
The positive isolated self term and the conductance are illustrative inputs;
this is not a capacitance extraction, contact detector, or deposition model.
"""

import json

import numpy as np

from examples.electrostatic_contact_feedback import _fixture, _normal_reactions
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim._charge_relaxation import advance_passive_charge
from fibernet.sim.electrostatics import GroundedPlanarCollector, evaluate_electrostatic_loads
from scipy.linalg import cho_factor, cho_solve


_CHARGE_C = 1e-13


def _interaction_matrix(probe_energy):
    """Recover the interaction term only, for three prescribed fiber modes."""
    unit = np.eye(3)
    single = np.array([probe_energy(q) for q in unit])
    interaction = np.diag(2 * single)
    for i in range(3):
        for j in range(i):
            interaction[i, j] = interaction[j, i] = (
                probe_energy(unit[i] + unit[j]) - single[i] - single[j]
            )
    return interaction / _CHARGE_C**2


def run_example():
    subdivisions = 8
    graph, xyz, edges, radii, _, parents, ids, fixed, free, stops = _fixture(subdivisions, -1)
    collector = GroundedPlanarCollector()
    stiffness = BeamFrameFEM(230e6, 0.3).solve_3d(
        edges, xyz, radii, fixed_nodes=fixed, damping=0.0
    )["K"]
    reduced = cho_factor(stiffness[free, :][:, free].toarray())
    normal = (stops[:, None] == free[None, :]).astype(float)
    compliance = normal @ cho_solve(reduced, normal.T)
    clearance = np.array([0.095, 0.075, 0.14]) * 1e-6

    def field(q):
        charges = {
            edge: q[parent] / subdivisions if parent < 3 else 0.0
            for edge, parent in parents.items()
        }
        return evaluate_electrostatic_loads(
            graph, charges, parents, length_unit="m", collector=collector
        )

    inverse = _interaction_matrix(lambda unit: field(_CHARGE_C * unit).potential_J)
    # An independent positive self term represents the isolated-mode contribution
    # omitted by the public interaction kernel. It is fixed, not solved here.
    inverse += np.diag([3.0e14, 3.5e14, 3.2e14])
    charge = _CHARGE_C * np.array([1.6, -1.2, 0.9])
    branches = np.zeros((3, 3))

    def snapshot(q, grounded, elapsed):
        q1, heat = advance_passive_charge(q, inverse, branches, grounded, elapsed)
        loads = field(q1)
        order = {node: row for row, node in enumerate(loads.node_ids)}
        force = np.zeros((len(ids), 6))
        force[:, :3] = loads.forces_N[[order[node] for node in ids]]
        gap = clearance + normal @ cho_solve(reduced, force.ravel()[free])
        reactions = _normal_reactions(compliance, gap)
        return {
            "charge_C": q1.tolist(),
            "heat_J": heat,
            "total_vertical_field_force_N": float(np.sum(force[:, 2])),
            "stop_reactions_N": reactions.tolist(),
            "stop_gaps_m": (gap + compliance @ reactions).tolist(),
        }

    leakage = np.array([2e-11, 0.0, 0.0])
    elapsed = 0.002
    return {
        "elapsed_after_switch_s": elapsed,
        "inverse_capacitance_V_per_C": inverse.tolist(),
        "leakage_S": leakage.tolist(),
        "isolated": snapshot(charge, np.zeros(3), elapsed),
        "leakage": snapshot(charge, leakage, elapsed),
        "discharged_control": snapshot(np.zeros(3), leakage, elapsed),
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))

