"""Actual native Taichi original tied-cutoff high-level safety replay."""
import csv
import warnings
import numpy as np
import pytest
pytest.importorskip("taichi")
pytest.importorskip("networkx")
from fibernet import StructureGraph
from fibernet.easy import batch_simulate_from_json
from fibernet.ml.dataset import FiberNetDataset
from fibernet.sim._taichi_geometry import GeometryPolicyError
from fibernet.gen import pattern
from test_audit_risk018_grips import specimen, historical_orders


def test_n4_permutation_batch_refuses_silent_result(tmp_path):
    src=tmp_path/"inputs";src.mkdir()
    out=tmp_path/"out"
    for i,order in enumerate(historical_orders()):
        specimen(order).save_json(src/f"case{i}.json")
    csv_path=batch_simulate_from_json(str(src),str(out),target_stretch=1.01,stiffness=80000.,num_steps=2300)
    with open(csv_path) as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==2
    assert all(row["success"]=="False" and "unambiguous automatic spring grips" in row["error"] for row in rows)
    assert not list(out.glob("*_result.json"))


def test_n4_permutation_dataset_refuses_before_label_publication(monkeypatch,tmp_path):
    graphs=[specimen(order) for order in historical_orders()]
    for i,g in enumerate(graphs):
        monkeypatch.setattr(pattern,"pattern_2d",lambda **kw:g)
        dest=tmp_path/f"out{i}"
        with pytest.raises(GeometryPolicyError,match="unambiguous automatic spring grips"):
            FiberNetDataset.generate(units=["square"],grid_range=[(1,1)],radius_range=[.1],
                n_internal_range=[0],target_stretch=1.01,stiffness=80000.,num_steps=2300,
                save_dir=dest,verbose=False)
        assert not dest.exists()


def test_nontied_graph_still_usable(monkeypatch,tmp_path):
    points=np.array([[0.,0.,0.],[1.,.2,0.],[2.,.4,0.],[3.,.6,0.]])
    g=StructureGraph.from_numpy(points,[[0,1],[1,2],[2,3]],.1,dimension=2)
    monkeypatch.setattr(pattern,"pattern_2d",lambda **kw:g)
    ds=FiberNetDataset.generate(units=["square"],grid_range=[(1,1)],radius_range=[.1],
                n_internal_range=[0],target_stretch=1.01,stiffness=80000.,num_steps=100,
                verbose=False)
    assert ds.n_samples==1
    p=ds.samples[0].metadata["stretch_protocol"]
    assert p["partial_boundary_ties"]==[] and p["fixed_node_ids"]==[0] and p["loaded_node_ids"]==[3]


@pytest.mark.parametrize("metadata",[None,{}, {"stretch_protocol":{}}])
def test_missing_protocol_is_not_a_label(monkeypatch,tmp_path,metadata):
    from types import SimpleNamespace
    from fibernet.sim import accelerated
    class Engine:
        def stretch_test(self,g,**kw):
            return SimpleNamespace(metadata=metadata)
    monkeypatch.setattr(accelerated,"TaichiEngine",Engine)
    with pytest.raises(GeometryPolicyError,match="recorded stretch_protocol"):
        FiberNetDataset.generate(units=["square"],grid_range=[(1,1)],radius_range=[.1],
            n_internal_range=[0],target_stretch=1.01,stiffness=80000.,num_steps=2,
            save_dir=tmp_path/"out",verbose=False)
    assert not (tmp_path/"out").exists()
