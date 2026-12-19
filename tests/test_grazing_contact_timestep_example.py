import json
import math
import os
from pathlib import Path
import subprocess
import sys


def test_grazing_fixture_preserves_stable_node_ids():
    from examples.grazing_contact_timestep import _fixture

    graph, fixed, target = _fixture()
    start = 2**53 + 33
    assert set(graph.nodes) == set(range(start, start + 24))
    assert fixed == tuple(range(start + 16, start + 24))
    edge = graph.edges[target]
    assert (edge.node_i, edge.node_j) == fixed[:2]
    assert all("node_id" not in node.metadata for node in graph.nodes.values())


def test_grazing_contact_timestep_on_connected_graph(tmp_path):
    # Run the public example in a clean process: unrelated native test
    # backends can change the parent's floating-point underflow mode.
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    result = subprocess.run(
        [sys.executable, "-B", "-m", "examples.grazing_contact_timestep"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(result.stdout)
    assert (data["node_count"], data["edge_count"]) == (24, 48)
    assert [(c["work_per_length_J_per_m"], c["near_miss"]) for c in data["cases"]] == [
        (work, miss) for work in (0., 1e-6, 3e-6) for miss in (False, True)
    ]
    fine_attraction = []
    for case in data["cases"]:
        entries = case["prescribed_path_entries"]
        coarse, medium, fine = case["runs"]
        assert (coarse["steps"], medium["steps"], fine["steps"]) == (1, 16, 64)
        assert coarse["peak_force_N"] == coarse["normal_impulse_N_s"] == 0.
        assert not any(row["unresolved_drifts"] for row in case["runs"])
        assert not medium["sampled_outside_witnesses"] and not fine["sampled_outside_witnesses"]
        if case["near_miss"]:
            assert not entries and not coarse["sampled_outside_witnesses"]
            assert all(r["peak_force_N"] == r["normal_impulse_N_s"] == 0.
                       for r in case["runs"])
            continue
        assert len(entries) == 1 and entries[0]["edge_id"] == data["target_edge_id"]
        assert .00014 < entries[0]["entry_time_s"] < .00016
        witness, = coarse["sampled_outside_witnesses"]
        assert witness["edge_id"] == data["target_edge_id"] and witness["step"] == 0
        assert .0004 < witness["witness_time_s"] < .0006 and witness["witness_gap_m"] < 0.
        assert 0. < fine["peak_force_N"]
        assert math.isclose(medium["normal_impulse_N_s"], fine["normal_impulse_N_s"],
                            rel_tol=.002)
        if case["force_component"] == "cohesive":
            assert fine["normal_impulse_N_s"] < 0.
            fine_attraction.append(fine["peak_force_N"])
        else:
            assert fine["normal_impulse_N_s"] > 0.
    assert len(fine_attraction) == 2
    assert math.isclose(fine_attraction[1] / fine_attraction[0], 3., rel_tol=.001)



def test_affine_drift_probe_distinguishes_tangency_and_witness():
    import numpy as np

    from examples.grazing_contact_timestep import _drift_gap_probe

    radius = 1e-3
    # A rigid edge translates laterally; its exact closest approach is at t=0.4.
    first = np.array([[-2., -.8, 1.], [2., -.8, 1.]]) * radius
    last = first + np.array([0., 2., 0.])*radius
    assert _drift_gap_probe(first, last, radius)[0] == "unresolved"
    offset = np.array([0., 0., 2e-7])
    assert _drift_gap_probe(first+offset, last+offset, radius)[0] == "clear"
    status, (time, gap) = _drift_gap_probe(first-offset, last-offset, radius)
    assert status == "witness"
    assert math.isclose(time, .4, rel_tol=0., abs_tol=1e-12)
    assert math.isclose(gap, -2e-7, rel_tol=0., abs_tol=1e-15)

