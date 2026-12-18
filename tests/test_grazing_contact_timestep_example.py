import math

from examples.grazing_contact_timestep import run_example


def test_grazing_contact_timestep_on_connected_graph():
    data = run_example()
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
        if case["near_miss"]:
            assert not entries
            assert all(r["peak_force_N"] == r["normal_impulse_N_s"] == 0.
                       for r in case["runs"])
            continue
        assert len(entries) == 1 and entries[0]["edge_id"] == data["target_edge_id"]
        assert .00014 < entries[0]["entry_time_s"] < .00016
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
