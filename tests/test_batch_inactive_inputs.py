import csv
import json
import pytest
import fibernet as fn
import fibernet.easy as easy

BASE = dict(unit="square", grid=(2, 1), box=(10., 10.), seed=23)

@pytest.mark.parametrize("reporting", [False, True])
def test_inactive_factory_and_shape_inputs(tmp_path, reporting):
    cases = [dict(BASE, unit="reentrant", kwargs={"unit_kwargs": {"angle": 20}}),
             dict(BASE, kwargs={"unit_kwargs": {"angle": 20}}),
             dict(BASE, unit=None, kwargs={"points": [[0,0],[10,0],[10,10],[0,10]],
                                          "unit_kwargs": {"bogus": 3}}),
             dict(BASE, kwargs={"closed": False}),
             dict(BASE, kwargs={"fit_to_box": True}),
             dict(BASE, kwargs={"perturbation": .4}),
             dict(BASE, kwargs={"point_displacements": [[1., 2.]]}),
             dict(BASE, unit="reentrant", kwargs={"unit_kwargs": {"angle": 50}}),
             dict(BASE, kwargs={"n_pts_per_side": 1, "point_displacements": []}),
             dict(BASE, kwargs={"n_pts_per_side": -1}),
             dict(BASE, kwargs={"unit_kwargs": {"material": {"youngs_modulus": 4.}}}),
             dict(BASE, kwargs={"material": {"youngs_modulus": 4.}})]
    out, report = tmp_path / "r.csv", tmp_path / "r.json"
    fn.batch_simulate(cases, str(out), strain=1.01, grip_policy="extreme_faces",
                      **({"report_path": str(report)} if reporting else {}))
    with out.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["id"]) for r in rows] == [0]
    graph = fn.pattern_2d(**dict(BASE, unit="reentrant"), unit_kwargs={"angle":20})
    coords = {nid: node.position[0] for nid,node in graph.nodes.items()}
    grips = {"left":[nid for nid,v in coords.items() if v==min(coords.values())],
             "right":[nid for nid,v in coords.items() if v==max(coords.values())]}
    x = fn.simulate(graph, backend="fem", stretch_ratio=1.01, grip_node_ids=grips)
    assert float(rows[0]["max_force"]) == pytest.approx(x.max_force, rel=1e-12)
    if reporting:
        d = json.loads(report.read_text())
        assert d["success_indices"] == [0]
        assert d["cases"][0]["execution"]["generation_contract"] == "pattern_2d_call_arguments"
        assert d["cases"][0]["execution"]["generation"]["unit_kwargs"] == {"angle": 20}
        for i in range(1, len(cases)):
            assert d["cases"][i]["stage"] == "configuration"
            assert f"configs[{i}]" in d["cases"][i]["message"]
    else:
        assert not report.exists()

@pytest.mark.parametrize("reporting", [False, True])
@pytest.mark.parametrize("mode,strain", [("stretch", -.01), ("stretch", 0.),
                                         ("stretch", True), ("stretch", "1.01"),
                                         ("history", None), ("strech", 1.01)])
def test_invalid_batch_schedule_never_generates(tmp_path, monkeypatch, reporting, mode, strain):
    def not_called(**kw):
        raise AssertionError("generation must not run")
    monkeypatch.setattr(easy, "pattern_2d", not_called)
    out, report = tmp_path / "r.csv", tmp_path / "r.json"
    out.write_text("old")
    with pytest.raises(RuntimeError, match="All batch"):
        fn.batch_simulate([BASE], str(out), mode=mode, strain=strain,
                          **({"report_path": str(report)} if reporting else {}))
    assert out.read_text() == "old"
    if reporting:
        assert json.loads(report.read_text())["cases"][0]["stage"] == "configuration"

@pytest.mark.parametrize("ratio", [None, 2.0])
def test_legacy_default_or_large_ratio_never_creates_label(tmp_path, ratio):
    out, report = tmp_path / "r.csv", tmp_path / "r.json"
    with pytest.raises(RuntimeError, match="All batch"):
        fn.batch_simulate([BASE], str(out), strain=ratio, report_path=str(report))
    assert not out.exists()
    d = json.loads(report.read_text())
    assert d["strain"] == ratio and d["cases"][0]["stage"] == "configuration"
    assert d["success_indices"] == []
