import csv
import json
import pytest
import fibernet as fn
import numpy as np

BASE = dict(unit="square", grid=(2, 1), box=(10., 10.), seed=23)

@pytest.mark.parametrize("reporting", [False, True])
def test_batch_effective_radius_and_rejected_physical_inputs(tmp_path, reporting):
    csv_path, report = tmp_path / "r.csv", tmp_path / "r.json"
    cases = [dict(BASE, radius=.05), dict(BASE, radius=.1),
             dict(BASE, kwargs={"radius": .05}), dict(BASE, radius=-1.),
             dict(BASE, kwargs={"radius": .05}, E=5e9),
             dict(BASE, grip_node_ids={"left": [999], "right": [998]}),
             dict(BASE, raduis=.05), dict(BASE, kwargs={"raduis": .05}),
             dict(BASE, radius=.05, kwargs={"radius": .1}),
             dict(BASE, kwargs={"unit_kwargs": {"radius": .1}})]
    kw = {"report_path": str(report)} if reporting else {}
    fn.batch_simulate(cases, str(csv_path), strain=1.01, grip_policy="extreme_faces", **kw)
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["id"]) for r in rows] == [0, 1, 2]
    for r, radius in zip(rows, (.05, .1, .05)):
        g = fn.pattern_2d(**BASE, radius=radius)
        x = {nid: node.position[0] for nid, node in g.nodes.items()}
        grips = {"left": [nid for nid,v in x.items() if v == min(x.values())],
                 "right": [nid for nid,v in x.items() if v == max(x.values())]}
        single = fn.simulate(g, backend="fem", stretch_ratio=1.01,
                             nonlinear=False, grip_node_ids=grips)
        assert float(r["max_force"]) == pytest.approx(single.max_force, rel=1e-12)
    if reporting:
        d = json.loads(report.read_text())
        assert d["success_indices"] == [0, 1, 2]
        for i, rad in enumerate((.05,.1,.05)):
            ex = d["cases"][i]["execution"]
            assert ex["generation"]["radius"] == rad
            assert ex["backend"] == "fem" and ex["stretch_ratio"] == 1.01
            assert ex["material_mode"] == "uniform" and ex["E"] == 1e9
            assert ex["grip_node_ids"] == {"left":[0,3], "right":[4,5]}
            assert ex["grip_selection"] == "explicit"
        for i in range(3, len(cases)):
            assert d["cases"][i]["stage"] == "configuration"
            assert f"configs[{i}]" in d["cases"][i]["message"]
    else:
        assert not report.exists()

@pytest.mark.parametrize("reporting", [False, True])
def test_all_rejected_preserves_existing_csv(tmp_path, reporting):
    csv_path, report = tmp_path / "r.csv", tmp_path / "r.json"
    csv_path.write_text("prior\n")
    kw = {"report_path": str(report)} if reporting else {}
    with pytest.raises(RuntimeError, match="All batch"):
        fn.batch_simulate([dict(BASE, radius=-1.)], str(csv_path), strain=1.01, grip_policy="extreme_faces", **kw)
    assert csv_path.read_text() == "prior\n"
    if reporting:
        d = json.loads(report.read_text())
        assert d["status"] == "all_failed" and d["csv_written"] is False

def test_si_reference_two_parallel_bars():
    g = fn.pattern_2d(unit="square", grid=(2,1), box=(.02,.01),
                      radius=.0001, seed=23,
                      material=fn.Material(youngs_modulus=1e9, poissons_ratio=.3))
    ids = {"left":[0,3], "right":[4,5]}
    q = fn.simulate(g, backend="fem", stretch_ratio=1.01, nonlinear=False,
                    material_mode="graph", length_unit="m", grip_node_ids=ids)
    mask = np.isin(q.metadata["node_ids"], ids["right"])
    f = 1e9*np.pi*.0001**2*.01
    assert q.max_force == pytest.approx(f, rel=1e-5)
    assert np.asarray(q.metadata["reactions"])[mask,0].sum() == pytest.approx(2*f, rel=1e-5)
