"""Public learning scope/physical-edge identity regressions."""
import math

import numpy as np
import pytest

t = pytest.importorskip("torch")
from fibernet.core.structure_graph import StructureGraph, SNode, SEdge
from fibernet.ml import PhysicsInformedGNN, PhysicsGNNTrainer, DifferentiableSpringNetwork
from fibernet.ml.gnn import graph_from_structure


def _rod():
    # IDs above the exact range of binary64 are kept as integer identities.
    a,b,e=2**54+1,2**54+3,2**54+5
    g=StructureGraph(2)
    g.nodes[b]=SNode(np.array([1.,0.,0.]),node_id=b)
    g.nodes[a]=SNode(np.array([0.,0.,0.]),node_id=a)
    g.edges[e]=SEdge(a,b,edge_id=e,radius=.1)
    return g,a,b,e


def test_physical_edges_keep_old_messages_and_exact_identity():
    g,a,b,e = _rod()
    d=graph_from_structure(g)
    assert d["node_ids"] == (a,b)
    assert d["physical_edge_ids"] == (e,)
    assert d["edge_index"].tolist() == [[0,1],[1,0]]
    assert d["physical_edge_index"].tolist() == [[0],[1]]
    assert d["n_edges"] == 1
    assert d["physical_edge_index"].data_ptr() == d["edge_index"].data_ptr()
    assert d["edge_features"].shape == (2,2)
    assert (d["edge_features"][0] == d["edge_features"][1]).all()
    force=t.tensor([[0.,0.],[1.,0.]])
    m=DifferentiableSpringNetwork(1e9)
    x=d["node_features"][:,:2]
    u,_=m.solve(d["physical_edge_index"],x,t.tensor([.1]),force,t.tensor([0]))
    assert u[-1,0].item() == pytest.approx(1/(1e9*math.pi*.1**2), rel=1e-6)


def test_parallel_rods_not_deduplicated():
    g,a,b,e=_rod()
    g.edges[e+2]=SEdge(b,a,edge_id=e+2,radius=.2)
    d=graph_from_structure(g)
    assert d["physical_edge_ids"] == (e,e+2)
    assert d["physical_edge_index"].tolist() == [[0,1],[1,0]]
    assert d["edge_index"].tolist() == [[0,1,1,0],[1,0,0,1]]
    assert d["edge_features"][:,1].tolist() == pytest.approx([.1,.1,.2,.2])


def test_unverified_physical_loss_refuses_without_mutation():
    d=graph_from_structure(_rod()[0])
    model=PhysicsInformedGNN(hidden=8,n_layers=1)
    force=t.tensor([[0.,0.],[1.,0.]])
    with pytest.raises(NotImplementedError,match="unverified"):
        model.compute_physics_loss(d,force,t.tensor([False,True]))
    assert all(p.grad is None for p in model.parameters())
    before={k:v.clone() for k,v in model.state_dict().items()}
    trainer=PhysicsGNNTrainer(model)
    with pytest.raises(NotImplementedError,match="unverified"):
        trainer.fit([d],[1.],epochs=1,verbose=False)
    assert all(t.equal(before[k],v) for k,v in model.state_dict().items())
    assert not trainer.optimizer.state


def test_data_only_training_never_calls_invalid_loss(monkeypatch):
    d=graph_from_structure(_rod()[0])
    model=PhysicsInformedGNN(hidden=8,n_layers=1)
    def forbidden(*args,**kwargs):
        pytest.fail("unverified physical loss was evaluated")
    monkeypatch.setattr(model,"compute_physics_loss",forbidden)
    trainer=PhysicsGNNTrainer(model,physics_loss_weight=0.)
    with pytest.raises(ValueError,match="does not consume"):
        trainer.fit([d],[1.],external_forces_list=[None],epochs=1,verbose=False)
    result=trainer.fit([d,d,d,d],[1.,2.,1.,2.],epochs=2,verbose=False)
    assert result["training_scope"] == "supervised_data_only"
    assert result["final_physics_loss"] is None
    assert model([d]).shape == (1,1)
    assert trainer.optimizer.state


@pytest.mark.parametrize("bad", [
    np.ma.array([1.,2.,3.,4.],mask=[False,True,False,False]),
    np.array([1.,float("nan"),3.,4.]),
    np.array([1.,float("inf"),3.,4.]),
    np.array([1.,1e100,3.,4.]),
    np.array([1.,1e-100,3.,4.]),
    np.array([1.,2.,3.]),
    np.ones((4,2)),
    np.array(["1","2","3","4"]),
])
def test_supervised_invalid_labels_before_mutation(bad):
    d=graph_from_structure(_rod()[0])
    model=PhysicsInformedGNN(hidden=8,n_layers=1)
    trainer=PhysicsGNNTrainer(model,physics_loss_weight=0.)
    before={k:v.clone() for k,v in model.state_dict().items()}
    with pytest.raises(ValueError,match="labels"):
        trainer.fit([d]*4,bad,epochs=1,verbose=False)
    assert all(t.equal(before[k],v) for k,v in model.state_dict().items())
    assert not trainer.optimizer.state


def test_masked_hidden_values_reject_and_scalar_column_equivalence():
    d=graph_from_structure(_rod()[0])
    outcomes=[]
    for as_column in (False,True):
        t.manual_seed(123)
        model=PhysicsInformedGNN(hidden=8,n_layers=1)
        trainer=PhysicsGNNTrainer(model,physics_loss_weight=0.)
        for hidden in (6.,1000.):
            values=np.ma.array(np.arange(10.),mask=np.arange(10)==3)
            values.data[3]=hidden
            with pytest.raises(ValueError,match="masked"):
                trainer.fit([d]*10,values,epochs=1,verbose=False)
        labels=np.arange(10.,dtype=np.float32)
        if as_column:
            labels=labels[:,None]
        result=trainer.fit([d]*10,labels,epochs=2,verbose=False)
        outcomes.append((result["history"].train_losses,model([d]).detach()))
    assert outcomes[0][0] == outcomes[1][0]
    assert t.equal(outcomes[0][1],outcomes[1][1])


def test_multioutput_exact_shape_and_preflight_later_batch(monkeypatch):
    d=graph_from_structure(_rod()[0])
    g=StructureGraph.from_numpy(np.array([[0.,0,0],[2.,0,0]]),[[0,1]],.1,dimension=2)
    d2=graph_from_structure(g)
    model=PhysicsInformedGNN(hidden=8,n_layers=1,n_outputs=2)
    trainer=PhysicsGNNTrainer(model,physics_loss_weight=0.)
    labels=np.array([[1.,2.],[2.,4.],[1.,2.],[2.,4.]])
    original=model.forward
    before={k:v.clone() for k,v in model.state_dict().items()}
    def malformed(batch):
        pred=original(batch)
        return pred[:,0] if batch[0] is d2 else pred
    monkeypatch.setattr(model,"forward",malformed)
    with pytest.raises(ValueError,match="exact graph/output shape"):
        trainer.fit([d,d,d2,d2],labels,batch_size=2,epochs=1,verbose=False)
    assert not trainer.optimizer.state
    assert all(t.equal(before[k],v) for k,v in model.state_dict().items())
    monkeypatch.setattr(model,"forward",original)
    result=trainer.fit([d,d,d2,d2],labels,batch_size=2,epochs=2,verbose=False)
    assert result["training_scope"]=="supervised_data_only"
    assert model([d,d2]).shape==(2,2)
    assert trainer.optimizer.state
