"""Historical P0 113 and 124: geometry and electrical gauge invariance."""
from pathlib import Path
import json
import numpy as np
import pytest

from fibernet import StructureGraph
from fibernet.sim import ReducedBeamSolver, ReducedBeamConfig
from fibernet.sim.linear_transport import solve_linear_transport, TransportSolveError
from fibernet.sim.joule_heating import _assemble_payload


@pytest.mark.parametrize('shift', [[0.,0.], [.2,0.], [10.2,-.37], [-2.8,3.]])
def test_initial_contact_exclusion_uses_full_cutoff_under_translation(shift):
    points = np.array([[.95,0.], [.95,4.], [2.05,0.], [2.05,4.]]) + shift
    graph = StructureGraph.from_numpy(points, [[0,1],[2,3]], [.05,.05])
    solver = ReducedBeamSolver(graph, ReducedBeamConfig(
        r_contact=1., use_contact=True, use_bending=False, contact_rebuild=1))
    assert solver._rest_close == {(0,2),(1,3)}
    close = solver.pos0.copy()
    close[2:,0] -= .6
    candidates = solver._contact_candidates(close, fresh=True)
    assert not len(candidates)
    forces, _ = solver._forces(close, candidates, 1)
    np.testing.assert_allclose(forces, 0., atol=1e-10)


def test_initial_contact_exclusion_matches_independent_pair_distances():
    rng = np.random.default_rng(12)
    points = rng.uniform(0,10,(60,2))
    edges = np.arange(60).reshape(-1,2)
    r = .8
    oracle = {(a,b) for a in range(60) for b in range(a+1,60)
              if a//2 != b//2 and np.linalg.norm(points[a]-points[b]) < 1.2*r}
    for shift in (0., 10.2, -50.77):
        graph = StructureGraph.from_numpy(points+shift, edges, np.full(len(edges),.01))
        solver = ReducedBeamSolver(graph,ReducedBeamConfig(r_contact=r,use_contact=True))
        assert solver._rest_close == oracle


def _series():
    return StructureGraph.from_numpy([[0,0],[1,0],[2,0]], [[0,1],[1,2]], [.05,.05])


def test_common_mode_cannot_accept_unrepresentable_series_solution():
    graph = _series()
    result = solve_linear_transport(graph, {0:2.,1:1.}, {0:0.,2:2.}, length_unit='m')
    np.testing.assert_allclose(result.current_A, [-4/3,-4/3], rtol=1e-14)
    assert result.dissipated_power_W == pytest.approx(8/3, rel=1e-14)
    offset=2.**53
    with pytest.raises(TransportSolveError, match='component-local'):
        solve_linear_transport(graph, {0:2.,1:1.}, {0:offset,2:offset+2.}, length_unit='m')
    # A binary64-representable high-common-mode voltage profile remains valid.
    good = solve_linear_transport(graph, {0:1.,1:1.}, {0:offset,2:offset+4.}, length_unit='m')
    np.testing.assert_array_equal(good.current_A, [-2.,-2.])
    assert good.dissipated_power_W == good.boundary_power_W == 8.


def test_legacy_bad_common_mode_cannot_be_used_as_joule_heat():
    graph = _series()
    payload = json.loads((Path(__file__).parent/'data'/'legacy_transport_common_mode_124.json').read_text())
    assert payload['status'] == 'converged'
    assert payload['current_A'] == [0.,-2.] and payload['dissipated_power_W'] == 4.
    weights={0:{0:.5,1:.5},1:{1:.5,2:.5}}
    with pytest.raises(ValueError, match='independent component-local KCL'):
        _assemble_payload(graph, payload, endpoint_weights=weights, length_unit='m')
    clean = solve_linear_transport(graph, {0:2.,1:1.}, {0:0.,2:2.}, length_unit='m')
    valid = _assemble_payload(graph, clean.to_dict(), endpoint_weights=weights, length_unit='m')
    assert valid.total_joule_power_W == pytest.approx(8/3)
    # Valid archived roundoff-2 provenance is still accepted; the consumer
    # independently checks rather than trusting the historical field below.
    archived = clean.to_dict()
    archived['provenance']['achieved_limits']['roundoff_coordinates'] = 'absolute returned voltage'
    valid_old = _assemble_payload(graph, archived, endpoint_weights=weights, length_unit='m')
    assert valid_old.total_joule_power_W == valid.total_joule_power_W
