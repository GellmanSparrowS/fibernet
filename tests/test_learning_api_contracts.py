"""Small independent numerical controls for data/model API boundaries."""
import numpy as np
import pytest


def test_small_eigenvector_centrality_is_normalized_or_unavailable():
    nx = pytest.importorskip("networkx")
    from fibernet import Fiber, FiberNetwork
    from fibernet.integrations.networkx_integration import NetworkXBridge
    bridge = NetworkXBridge(FiberNetwork([Fiber.straight([0,0,0],[1,0,0],radius=.1)]))
    for n in (2,3):
        graph = nx.path_graph(n)
        values = np.array(list(bridge.centrality_analysis(graph,"eigenvector").values()))
        assert np.linalg.norm(values) == pytest.approx(1)
        mat = nx.to_numpy_array(graph)
        np.testing.assert_allclose(mat@values, max(np.linalg.eigvalsh(mat))*values, atol=1e-10)
    with pytest.raises(ValueError, match="connected"):
        bridge.centrality_analysis(nx.disjoint_union(nx.path_graph(2),nx.path_graph(2)),"eigenvector")
    assert bridge.centrality_analysis(nx.Graph(),"eigenvector") == {}


def test_multitask_loss_identity_and_gradient():
    torch = pytest.importorskip("torch")
    from fibernet.ml.models import multi_task_loss
    a = torch.tensor([1.,2.],requires_grad=True,dtype=torch.float64)
    b = torch.tensor([3.,4.],requires_grad=True,dtype=torch.float64)
    outputs = {"force":a,"mass":b}
    targets = {"force":torch.zeros_like(a),"mass":torch.zeros_like(b)}
    for labels in ({"F":targets["force"]}, {"force":targets["force"]},
                   {**targets,"extra":targets["mass"]}, {**targets,"mass":targets["mass"][:,None]}):
        with pytest.raises(ValueError):
            multi_task_loss(outputs,labels)
    loss=multi_task_loss(outputs,targets,{"force":2.,"mass":3.})
    assert loss.item() == pytest.approx((2*2.5+3*12.5)/2)
    loss.backward()
    torch.testing.assert_close(a.grad,a.detach())
    torch.testing.assert_close(b.grad,b.detach()*1.5)


@pytest.mark.parametrize("precision", ["float32","float64"])
@pytest.mark.parametrize("variant", ["gat1","gat3","mean","sum","max"])
def test_gnn_dtype_isolated_node_gradients(precision,variant):
    torch = pytest.importorskip("torch")
    from fibernet.ml.gnn import GraphAttentionLayer,GraphSAGELayer
    torch.manual_seed(6)
    dtype=getattr(torch,precision)
    if variant.startswith("gat"):
        model=GraphAttentionLayer(2,3,n_heads=int(variant[-1]),dropout=0.)
    else:
        model=GraphSAGELayer(2,3,aggregator=variant)
    model=model.to(dtype=dtype)
    x=torch.tensor([[1.,2.],[2.,1.],[3.,4.]],dtype=dtype,requires_grad=True)
    edge=torch.tensor([[0,1],[1,0]])
    output=model(x,edge)
    assert output.dtype==dtype and torch.isfinite(output).all()
    output.square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_dataset_tensor_range_and_label_count():
    pytest.importorskip("torch")
    from fibernet.ml.dataset import FiberNetDataset, DatasetSample
    from fibernet.ml.features import GNNFeatureExtractor
    from fibernet import FiberNetwork
    def dataset(a,b):
        return FiberNetDataset([DatasetSample(sample_id=1,unit="s",grid=(1,1),params={},
                                features={"a":a},labels={"f":b})],feature_names=["a"],target_names=["f"])
    for a,b in ((1e40,1.),(1.,1e-50)):
        with pytest.raises(ValueError, match="float32"):
            dataset(a,b).to_pytorch()
    X,y=dataset(2.,3.).to_pytorch()
    assert X.shape==y.shape==(1,1) and X.item()==2. and y.item()==3.
    for labels in ([],[1.,2.]):
        with pytest.raises(ValueError,match="one entry"):
            GNNFeatureExtractor().create_dataset([FiberNetwork()],labels=labels)


def test_permutation_unit_invariance_and_partial_dependence():
    from fibernet.ml.xai import permutation_importance, partial_dependence, explain_model
    class Predictor:
        def __init__(self,s): self.s=s
        def predict(self,x): return self.s*np.asarray(x).sum(axis=1)
    X=np.array([[0,0],[0,1],[1,0],[1,1]]*10)
    y=X.sum(1)
    a=permutation_importance(Predictor(1),X,y)
    b=permutation_importance(Predictor(1e-9),X,y*1e-9)
    np.testing.assert_allclose(a["importances_mean"], b["importances_mean"],rtol=1e-14)
    with pytest.raises(ValueError,match="scalar target"):
        permutation_importance(Predictor(1),X,y[:,None])
    pd=partial_dependence(Predictor(1),X,0,n_grid=3)
    np.testing.assert_allclose(pd["pd_values"], [.5,1.,1.5])
    result=explain_model(Predictor(1),X,y,feature_names=["a","b"],methods=["partial_dependence"],verbose=False)
    assert "error" not in result["partial_dependence"]


def test_explanation_no_head_cancellation_or_model_state_mutation():
    torch=pytest.importorskip("torch")
    from fibernet.ml.xai import explain_torch_model
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear=torch.nn.Linear(1,2,bias=False)
            with torch.no_grad(): self.linear.weight[:]=torch.tensor([[2.],[-2.]])
        def forward(self,x): return self.linear(x)
    model=Model()
    model.train()
    model.linear.eval()
    model.linear.weight.grad=torch.ones_like(model.linear.weight)
    for method in ("saliency","gradient","integrated_gradients"):
        result=explain_torch_model(model,np.ones((4,1)),method=method)
        np.testing.assert_allclose(result["importance"],[2.])
        np.testing.assert_allclose(result["importance_by_output"],[[2.],[2.]])
        assert model.training and not model.linear.training
        torch.testing.assert_close(model.linear.weight.grad,torch.ones_like(model.linear.weight))
