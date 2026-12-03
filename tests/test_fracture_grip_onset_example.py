"""Check the notch fixture's pre-onset analysis against the fracture engine."""
import json

import pytest

from examples import fracture_grip_onset as demo
from examples import fracture_scan as scan
from fibernet.sim.fracture import FractureConfig, FractureSolver


@pytest.mark.parametrize('seed', scan.SEEDS)
def test_grip_onset_matches_clamped_engine_and_resolves_grip_effect(seed):
    result = demo.compare_grips(seed)
    graph, fixed, loaded, initial = scan.make_network(seed)
    cfg = FractureConfig(scan.YOUNG_PA, scan.POISSON, scan.STRENGTH_PA, scan.STRENGTH_PA, axis=1,
                         reference_displacement_m=1e-6, maximum_displacement_m=scan.FULL_UM * 1e-6)
    source = FractureSolver(graph, cfg, fixed_nodes=fixed, loaded_nodes=loaded,
                            length_unit='m', initially_broken_edges=initial)
    pre = next(obs for obs in source.run().observations if obs['phase'] == 'event_pre')
    base = result['laterally_locked']
    assert result['geometry_sha256'] == source.binding['geometry_sha256']
    assert result['initially_broken_edge_ids'] == sorted(initial)
    assert base['lateral_stiffness_N_per_m_per_node'] is None
    assert base['onset_displacement_m'] == pytest.approx(pre['displacement_m'], rel=1e-10)
    assert base['onset_reaction_N'] == pytest.approx(pre['loaded_reaction_force_N'], rel=1e-10)
    assert [e['edge_id'] for e in base['onset_members']] == pre['pending_failed_ids']
    assert all(e['touches_grip'] for e in base['onset_members'])
    cases = result['lateral_spring_cases']
    assert [q['stiffness_over_reference_EA_per_L'] for q in cases] == list(demo.SPRING_RATIOS)
    assert cases[0]['spring_energy_at_onset_J'] == 0.
    assert all(q['spring_energy_at_onset_J'] > 0 for q in cases[1:])
    assert [e['edge_id'] for e in cases[0]['onset_members']] == [85]
    assert [e['edge_id'] for e in cases[1]['onset_members']] == [85]
    assert [e['edge_id'] for e in cases[-1]['onset_members']] == [149]
    assert all(not e['touches_grip'] for e in cases[0]['onset_members'])
    assert all(e['touches_grip'] for e in cases[-1]['onset_members'])
    rates = [q['initial_axial_stiffness_N_per_m'] for q in cases] + [base['initial_axial_stiffness_N_per_m']]
    assert rates == sorted(rates)
    for case in [base, *cases]:
        assert case['equilibrium_and_work_relative_error'] < 1e-8
        assert case['onset_members']
        for e in case['onset_members']:
            assert e['edge_id'] not in initial
            edge = graph.edges[e['edge_id']]
            assert e['endpoint_node_ids'] == [edge.node_i, edge.node_j]
            assert e['reference_endpoints_m'] == [
                graph.nodes[edge.node_i].position.tolist(), graph.nodes[edge.node_j].position.tolist()
            ]


def test_grip_onset_cli_captures_scope_and_rejects_unknown_seed(capsys):
    demo.main(['--seed', '11'])
    data = json.loads(capsys.readouterr().out)
    assert data['seed'] == 11 and 'first threshold only' in data['scope']
    with pytest.raises(SystemExit) as exc:
        demo.main(['--seed', '2'])
    assert exc.value.code == 2
