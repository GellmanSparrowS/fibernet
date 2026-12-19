"""Follow two nominated junctions from thermal conditioning to pull-off.

Run with python -m examples.charge_conditioned_pull_off. This is a
controlled, synthetic benchmark: fixed-charge loads are evaluated at the
reference geometry, both patches are supported during conditioning, and
pull-off starts fully discharged and without preload. It does not model
a moving jet, any contacts outside its two prescribed patches, or a
calibrated polymer. The release and electrical discharge are separate
experimental controls, not integrated dynamics.
"""
import json

import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import expm

from fibernet.core.structure_graph import StructureGraph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim._cohesive_junction import BilinearPointJunction
from fibernet.sim._electrostatic_loads import electrostatic_loads

INTERFACES = ("fiber_collector", "fiber_fiber")


def _fixture(segments, *, charge_scale=(1., 1.)):
    """Return two contact-port compliances and a common fixed-geometry load."""
    radius, length = 2.2e-6, 20e-6
    nominal = np.linspace(0., length, segments + 1)
    centers = ((0., 0., radius + .5e-9), (7.42e-6, -9.1e-6, 3 * radius + 1e-9))
    stations = ((3.37e-6, 7.42e-6), (9.1e-6,))
    graph = StructureGraph(dimension=3, tolerance=1e-13)
    charges, families, clamps, patches = {}, {}, [], []
    for owner, (center, sites) in enumerate(zip(centers, stations)):
        # The contact sites are actual mesh nodes, not nearest-index proxies.
        grid = np.unique(np.r_[nominal, sites])
        xyz = np.asarray(center) + grid[:, None] * np.eye(3)[owner]
        ids = [graph.add_node(point, merge=False) for point in xyz]
        clamps.append(ids[0])
        patches.append([ids[int(np.searchsorted(grid, site))] for site in sites])
        for a, b, span in zip(ids[:-1], ids[1:], np.diff(grid)):
            edge_id = graph.add_edge(a, b, radius=radius)
            charges[edge_id] = (-1.)**owner * 2e-10 * span * charge_scale[owner]
            families[edge_id] = owner
    field = electrostatic_loads(
        graph, charges, families, length_unit="m", grounded_slab=(0., 1.)
    )
    row = {key: i for i, key in enumerate(field.node_ids)}
    xyz = np.asarray([graph.nodes[key].position for key in field.node_ids])
    edges = list(graph.edges.values())
    connectivity = np.array([(row[e.node_i], row[e.node_j]) for e in edges]).T
    radii = np.array([e.radius for e in edges])
    boundary = [row[key] for key in clamps]
    port = np.zeros((2, len(xyz), 3))
    port[0, row[patches[0][0]], 2] = 1.
    port[1, row[patches[0][1]], 2] = -1.
    port[1, row[patches[1][0]], 2] = 1.
    beam = BeamFrameFEM(85e6, .32)

    def solve(force):
        return beam.solve_3d(
            connectivity, xyz, radii, forces=force, fixed_nodes=boundary, damping=0
        )["u"][:, :3]

    compliance = np.einsum("ijk,ljk->il", port, np.stack([solve(p) for p in port]))
    displacement_nm = 1e9 * np.einsum("ijk,jk->i", port, solve(field.forces_N))
    np.testing.assert_allclose(compliance, compliance.T, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(
        field.forces_N.sum(axis=0) + field.collector_reaction_N, 0., atol=1e-19
    )
    return compliance, displacement_nm


def _condition(normal_force_nN, upper_C, steps):
    """Integrate temperature and two separate, illustrative formation doses."""
    capacity = np.array([.6, .14, .14, .16, .6, .36])  # nJ/K
    area_ratio = np.sqrt(np.asarray(normal_force_nN) / [4., 9.])
    fp, ff = np.array([.22, .12]) + np.array([.40, .25]) * area_ratio
    # Fiber A interior, its two interfaces, fiber B interface/interior, plate skin.
    # Two more states count heat to air and plate bath; final state is constant.
    operator = np.zeros((9, 9))
    # Conductances are in nJ/(ms K); the holding time is in ms.
    for i, j, k in ((0, 1, .8), (0, 2, .55), (3, 4, .75), (1, 5, fp), (2, 3, ff)):
        operator[i, i] -= k / capacity[i]
        operator[i, j] += k / capacity[i]
        operator[j, j] -= k / capacity[j]
        operator[j, i] += k / capacity[j]
    for i, k, bath, sink in ((0, .05, 23., 6), (4, .05, 23., 6), (5, 1.2, 26., 7)):
        operator[i, i] -= k / capacity[i]
        operator[i, 8] += k * bath / capacity[i]
        operator[sink, i] += k
        operator[sink, 8] -= k * bath
    propagate = expm(operator / steps)  # normalized reference hold: 1 ms
    state = np.array([95., 89., 89., upper_C - 2., upper_C, 26., 0., 0., 1.])
    heat0 = capacity @ state[:6]

    def rate(s):
        temperature = np.array([s[1], min(s[2], s[3])])
        return area_ratio * np.maximum((temperature - 55.) / 30., 0.)

    exposure = np.zeros(2)
    for _ in range(steps):
        new = propagate @ state
        exposure += (rate(state) + rate(new)) / (2 * steps)
        state = new
    heat_defect = float(capacity @ state[:6] + state[6] + state[7] - heat0)
    return -np.expm1(-2 * exposure), heat_defect


def _pull(compliance, fractions, steps):
    """Use the same contact locations, and state only from the thermal hold."""
    stiffness = np.array([.55, .65])
    onset_nm = np.array([6., 8.])
    failure_nm = np.array([19., 31.])
    laws = [
        BilinearPointJunction(k, 1e-9 * k * start, .5e-18 * k * start * fail)
        for k, start, fail in zip(stiffness, onset_nm, failure_nm)
    ]
    # Keep the original unrelaxed step on its known contractive path.
    # A stiffer interface can break that iteration even when the physical
    # equilibrium is unique. In Cholesky coordinates the residual Jacobian
    # is I + factor.T @ diag(tangent) @ factor, with symmetric bounds.
    elastic = stiffness * fractions
    softening = elastic * onset_nm / (failure_nm - onset_nm)
    relaxation, iterations = 1., 256
    if np.linalg.norm(compliance, np.inf) * np.max(np.maximum(elastic, softening)) >= .85:
        if not np.allclose(compliance, compliance.T, rtol=1.e-9, atol=1.e-10):
            raise ValueError("pull-off contact compliance must be symmetric")
        compliance = .5 * (compliance + compliance.T)
        factor = np.linalg.cholesky(compliance)
        identity = np.eye(2)
        lower = np.linalg.eigvalsh(identity - factor.T @ (softening[:, None] * factor))[0]
        upper = np.linalg.eigvalsh(identity + factor.T @ (elastic[:, None] * factor))[-1]
        if lower <= 1.e-12:
            raise ValueError("pull-off example cannot certify positive tangent stiffness")
        relaxation, iterations = 2. / (lower + upper), 4096

    def trial(gap, prev):
        maxima, forces, stored, spent = np.zeros((4, 2))
        for i, law in enumerate(laws):
            if fractions[i]:
                maximum, secant, energy, work = law.trial(
                    max(gap[i], 0.) * 1e-9, prev[i] * 1e-9, formation_fraction=fractions[i]
                )
                maxima[i] = maximum * 1e9
                forces[i] = secant * gap[i]
                stored[i] = energy * 1e15
                spent[i] = work * 1e15
        return maxima, forces, stored, spent

    max_opening = np.zeros(2)
    previous = np.zeros(2)
    first_failure = []
    response, end_spent = [], np.zeros(2)
    drive = np.r_[np.linspace(0., 45., steps + 1),
                  np.linspace(45., 0., steps + 1)[1:], np.linspace(0., 45., steps + 1)[1:]]
    for i, d in enumerate(drive):
        gap = previous
        for _ in range(iterations):
            updated = d - compliance @ trial(gap, max_opening)[1]
            residual = updated - gap
            if np.max(np.abs(residual)) <= 1e-12:
                break
            gap = updated if relaxation == 1. else gap + relaxation * residual
        else:
            raise RuntimeError("pull-off equilibrium did not converge")
        np.testing.assert_allclose(updated + compliance @ trial(updated, max_opening)[1],
                                   d, atol=5e-11, rtol=0.)
        if np.min(updated) < -1e-9:
            raise ValueError("pull-off example requires nonnegative equilibrium openings")
        previous = updated
        update, force, _, end_spent = trial(previous, max_opening)
        for j, limit in enumerate(failure_nm):
            if fractions[j] and max_opening[j] < limit <= update[j]:
                first_failure.append(INTERFACES[j])
        max_opening = update
        response.append(force.copy())
    response = np.asarray(response)
    np.testing.assert_allclose(response[2 * steps:], 0., atol=1e-12, rtol=0.)
    work = float(trapezoid(response.sum(axis=1), drive)) * 1e-3  # nN nm -> fJ
    return {
        "peak_nN": dict(zip(INTERFACES, response.max(axis=0).tolist())),
        "fracture_fJ": dict(zip(INTERFACES, end_spent.tolist())),
        "failure_order": first_failure,
        "pull_work_error_fJ": work - float(end_spent.sum()),
    }


def run_example(segments=12, steps=320):
    """Compare charge during conditioning and temperature of the second fiber."""
    if type(segments) is not int or not 6 <= segments <= 24:
        raise ValueError("segments must be an integer in 6..24 for this example")
    if type(steps) is not int or not 120 <= steps <= 960:
        raise ValueError("steps must be an integer in 120..960 for this example")
    compliance, field_displacement_nm = _fixture(segments)
    neutral_preload_nN = np.array([.45, 9.])  # Both fibers carry zero charge in neutral cases.
    out = {}
    for label, charged, upper_C in (
        ("neutral_warm", False, 95.), ("charged_warm", True, 95.),
        ("neutral_cool", False, 36.), ("charged_cool", True, 36.),
    ):
        displacement = field_displacement_nm if charged else np.zeros(2)
        normal_force = neutral_preload_nN - np.linalg.solve(compliance, displacement)
        assert min(normal_force) > 0.  # The two nominated patches remain supported.
        np.testing.assert_allclose(
            compliance @ (normal_force - neutral_preload_nN) + displacement, 0., atol=1e-11
        )
        fractions, heat_defect = _condition(normal_force, upper_C, steps)
        out[label] = {
            "conditioning_normal_force_nN": dict(zip(INTERFACES, normal_force.tolist())),
            "formed_fraction": dict(zip(INTERFACES, fractions.tolist())),
            "thermal_balance_error_nJ": heat_defect,
            **_pull(compliance, fractions, steps),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
