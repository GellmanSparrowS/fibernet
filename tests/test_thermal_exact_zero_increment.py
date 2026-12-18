import json

import numpy as np
import pytest

from fibernet import StructureGraph
from fibernet.sim import transient_thermal as thermal


def _mirror_graph():
    ids = [2**53 + 7, 2**53 + 17, 2**53 + 27]
    edges = [2**53 + 57, 2**53 + 97]
    graph = StructureGraph.from_dict({
        "dimension": 3,
        "nodes": [{"id": v, "position": [float(j), 0., 0.]} for j, v in enumerate(ids)],
        "edges": [{"id": e, "node_i": i, "node_j": ids[2]}
                  for e, i in zip(edges, ids[:2])],
    })
    return graph, ids, edges


def _inject_lost_center(monkeypatch):
    """Exercise the exact proof even on solvers that round the center to zero."""
    sparse = thermal.spsolve

    def simulated_roundoff(matrix, rhs, *args, **kwargs):
        inc = sparse(matrix, rhs, *args, **kwargs)
        inc[-1] = 1e-18
        return inc

    monkeypatch.setattr(thermal, "spsolve", simulated_roundoff)


def test_cancelled_center_increment_does_not_refuse_balanced_heat(monkeypatch):
    graph, ids, edges = _mirror_graph()
    _inject_lost_center(monkeypatch)
    a, b = 2e-11, 1.6e-7
    dt = 1e-6
    ret = thermal.solve_transient_thermal(
        graph, dict.fromkeys(ids, a), dict.fromkeys(edges, b),
        dict(zip(ids, [300., 340., 320.])), [0., dt], length_unit="m",
    )
    np.testing.assert_array_equal(ret.node_ids, ids)
    assert ret.temperature_K[-1, 2] == 320.
    excursion = 20. / (1. + dt * b / a)
    np.testing.assert_allclose(ret.temperature_K[-1],
                               [320. - excursion, 320. + excursion, 320.],
                               atol=1e-13, rtol=0.)
    assert abs(ret.edge_heat_rate_W[-1, 0]) > 0.
    assert ret.edge_heat_rate_W[-1, 0] == -ret.edge_heat_rate_W[-1, 1]


@pytest.mark.parametrize("perturb", ["conductance", "capacity", "temperature"])
def test_genuine_sub_ulp_center_change_keeps_precision_refusal(monkeypatch, perturb):
    graph, ids, edges = _mirror_graph()
    _inject_lost_center(monkeypatch)
    caps = dict.fromkeys(ids, 2e-11)
    cond = dict.fromkeys(edges, 1.6e-7)
    temps = dict(zip(ids, [300., 340., 320.]))
    fields = {"conductance": (cond, edges[1]), "capacity": (caps, ids[1]),
              "temperature": (temps, ids[1])}
    vec, key = fields[perturb]
    vec[key] = np.nextafter(vec[key], np.inf)
    with pytest.raises(thermal.ThermalSolveError, match="increment lost to absolute temperature precision"):
        thermal.solve_transient_thermal(graph, caps, cond, temps, [0., 1e-6], length_unit="m")


def test_fixed_reservoir_and_balanced_source_need_exact_proof(monkeypatch):
    graph, ids, edges = _mirror_graph()
    sparse = thermal.spsolve

    def simulated_roundoff(matrix, rhs, *args, **kwargs):
        inc = sparse(matrix, rhs, *args, **kwargs)
        inc[0] = 1e-16
        return inc

    monkeypatch.setattr(thermal, "spsolve", simulated_roundoff)
    def solve(source):
        return thermal.solve_transient_thermal(
            graph, dict.fromkeys(ids, 1.), dict.fromkeys(edges, .25),
            dict(zip(ids, [320., 330., 300.])), [0., .125], length_unit="m",
            source_W=dict(zip(ids, [source, 0., 0.])), fixed_temperature_K={ids[2]: 300.},
        )

    result = solve(5.)
    assert result.temperature_K[-1, 0] == 320.
    assert result.temperature_K[-1, 1] < 330.
    assert result.edge_heat_rate_W[-1, 0] == 5.
    assert json.loads(result.provenance_json)["lost_increment_certificate"] == {
        "method": "bounded-exact-zero-1", "accepted_increments": 1,
    }
    with pytest.raises(thermal.ThermalSolveError, match="increment lost to absolute"):
        solve(np.nextafter(5., np.inf))


def _joined_mirrors(extra_inactive_links):
    nodes = list(range(6))
    points = [[float(j), 0., 0.] for j in nodes]
    pairs = [(0, 2), (1, 2), (3, 5), (4, 5)] + [(1, 3)] * extra_inactive_links
    graph = StructureGraph.from_dict({
        "dimension": 3,
        "nodes": [{"id": n, "position": p} for n, p in zip(nodes, points)],
        "edges": [{"id": i, "node_i": u, "node_j": v, "radius": .01}
                  for i, (u, v) in enumerate(pairs)],
    })
    return graph


@pytest.mark.parametrize("extra,perturb", [(1, False), (1, True), (32, False)])
def test_lost_certification_is_bounded_and_atomic(monkeypatch, extra, perturb):
    g = _joined_mirrors(extra)
    sparse = thermal.spsolve

    def simulated_roundoff(matrix, rhs, *args, **kwargs):
        inc = sparse(matrix, rhs, *args, **kwargs)
        inc[[2, 5]] = 2e-18
        return inc

    monkeypatch.setattr(thermal, "spsolve", simulated_roundoff)
    C = dict.fromkeys(g.nodes, 2e-11)
    cond = {e: 1.6e-7 if e < 4 else 0. for e in g.edges}
    if perturb:
        cond[2] = np.nextafter(cond[2], np.inf)
    init = dict(zip(g.nodes, [300., 340., 320.] * 2))
    if perturb or extra == 32:
        with pytest.raises(thermal.ThermalSolveError, match="increment lost to absolute") as failure:
            thermal.solve_transient_thermal(g, C, cond, init, [0., 1e-6], length_unit="m")
        partial = failure.value.partial_result
        assert not partial.completed and len(partial.times_s) == 1
        assert "lost_increment_certificate" not in json.loads(partial.provenance_json)
    else:
        ret = thermal.solve_transient_thermal(g, C, cond, init, [0., 1e-6], length_unit="m")
        np.testing.assert_array_equal(ret.temperature_K[-1, [2, 5]], [320., 320.])
        assert json.loads(ret.provenance_json)["lost_increment_certificate"]["accepted_increments"] == 2


@pytest.mark.parametrize("failed_step", [1, 2])
def test_certificate_counts_only_committed_result_frames(monkeypatch, failed_step):
    graph, ids, edges = _mirror_graph()
    _inject_lost_center(monkeypatch)
    received = []

    def observe(inc):
        received.append(inc.copy())
        if len(received) == failed_step:
            raise ValueError("test observer rejected frame")

    dt = 1e-6
    with pytest.raises(thermal.ThermalSolveError, match="test observer rejected frame") as error:
        thermal._solve_transient_thermal(
            graph, dict.fromkeys(ids, 2e-11), dict.fromkeys(edges, 1.6e-7),
            dict(zip(ids, [300., 340., 320.])), [0., dt, 2.*dt], length_unit="m",
            accepted_step_observer=observe,
        )
    assert error.value.attempted_step == failed_step
    assert received[-1][-1] == 0.
    partial = error.value.partial_result
    assert not partial.completed
    np.testing.assert_array_equal(partial.times_s, np.arange(failed_step) * dt)
    info = json.loads(partial.provenance_json)
    if failed_step == 2:
        assert info["lost_increment_certificate"]["accepted_increments"] == 1
        assert partial.temperature_K[-1, -1] == 320.
    else:
        assert "lost_increment_certificate" not in info
