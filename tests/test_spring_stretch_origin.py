"""FN-AUD-140: translated specimens must use the same actual loading history."""
import numpy as np
import pytest

from fibernet import StructureGraph, SimResult, simulate


def _specimen(points, edges, dim=3):
    graph = StructureGraph(dim, tolerance=1e-12)
    for p in points:
        graph.add_node(p)
    for i, j in edges:
        graph.add_edge(i, j, radius=.01)
    return graph


def _run(points, edges, stiffness, num_steps):
    g = _specimen(points, edges)
    result = simulate(g, stretch_ratio=1.01, backend='spring', num_threads=1,
                      stiffness=stiffness, num_steps=num_steps, save_interval=1)
    protocol = result.metadata["stretch_protocol"]
    steps = protocol["num_steps"]
    assert steps == result.metadata["num_steps"]
    assert protocol["dt"] == result.metadata["dt"] == 1e-5
    assert protocol["ramp_end_step"] == int(.2 * steps)
    assert protocol["graph_dimension"] == g.dimension
    frames = np.asarray(result.positions_trajectory)
    assert frames.shape[0] == steps + 1
    delta = frames - points
    fractions = np.minimum(np.arange(steps+1) / protocol["ramp_end_step"], 1.)
    for nid in protocol["loaded_node_ids"]:
        row = result.metadata["node_ids"].index(nid)
        np.testing.assert_allclose(delta[:, row], fractions[:, None]*protocol["target_displacement"],
                                   atol=1e-12, rtol=1e-11)
    for nid in set(protocol["fixed_node_ids"]) - set(protocol["loaded_node_ids"]):
        row = result.metadata["node_ids"].index(nid)
        np.testing.assert_allclose(delta[:, row], 0., atol=1e-12)
    edge = np.asarray(edges)
    rest = np.linalg.norm(points[edge[:, 1]]-points[edge[:, 0]], axis=1)
    lengths = np.linalg.norm(frames[:, edge[:, 1]]-frames[:, edge[:, 0]], axis=2)
    strain = lengths/rest - 1.
    forces = stiffness * strain
    energies = 0.5 * stiffness * np.sum(strain**2 * rest, axis=1)
    np.testing.assert_allclose(result.edge_forces, forces[-1], rtol=1e-10, atol=1e-8)
    assert result.energy == pytest.approx(energies[-1], rel=1e-10, abs=1e-11)
    return result, protocol, delta, forces, energies


@pytest.mark.parametrize("points,edges", [
    ([(0.,0.,0.),(1.,0.,0.),(2.,0.,0.)],[(0,1),(1,2)]),
    ([(0.,0.,0.),(.5,.3,.15),(1.4,-.3,.2),(2.,.1,-.1)],[(0,1),(0,2),(1,2),(1,3),(2,3)]),
])
@pytest.mark.parametrize("num_steps", [None, 2300])
@pytest.mark.parametrize("stiffness", [80000., 100000.])
def test_translation_preserves_full_stretch_history(points, edges, num_steps, stiffness, tmp_path):
    pytest.importorskip("taichi")
    points = np.asarray(points, float)
    reference = _run(points, edges, stiffness, num_steps)
    assert reference[1]["num_steps"] == (3600 if num_steps is None else num_steps)
    assert reference[1]["step_selection"] == ("auto" if num_steps is None else "explicit")
    for z in (-1., 1.):
        translated = _run(points + [0.,0.,z], edges, stiffness, num_steps)
        assert translated[1] == reference[1]
        for a, b, atol in zip(reference[2:], translated[2:], (1e-12, 1e-8, 1e-10)):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=atol)
        assert translated[0].max_force == pytest.approx(reference[0].max_force, abs=1e-8)
    path = tmp_path/"protocol.json"
    reference[0].save(path, detailed=True)
    loaded = SimResult.load(path)
    assert loaded.metadata["stretch_protocol"] == reference[1]


def test_declared_2d_keeps_existing_auto_rule():
    pytest.importorskip("taichi")
    g = _specimen([(0.,0.),(1.,0.),(2.,0.)], [(0,1),(1,2)], dim=2)
    result = simulate(g, stretch_ratio=1.01, stiffness=8e4, num_threads=1, save_interval=1)
    assert result.metadata["stretch_protocol"]["graph_dimension"] == 2
    assert result.metadata["num_steps"] == 2300
