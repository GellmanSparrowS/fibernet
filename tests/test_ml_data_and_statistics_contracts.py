"""General-purpose numerical/physical regressions for data and measurement contracts."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from fibernet.ml import utils
from fibernet.ml.physical_surrogate import MLP, light_features, r2_score
from fibernet.utils.ensemble import EnsembleResult, ensemble_analysis, convergence_study


@pytest.mark.parametrize("hidden", [6., 1000.])
def test_masked_observation_excluded_before_estimators_or_plots(hidden):
    pytest.importorskip("sklearn")
    x = np.arange(30.).reshape(-1, 1)
    y = 2*x[:, 0]
    mask = np.arange(30) == 3
    damaged = np.ma.array(y, mask=mask)
    damaged.data[3] = hidden
    for call in (
        lambda: utils.train_predictor(x, damaged, model_type="ridge"),
        lambda: utils.cross_validate(x, damaged, model_type="ridge"),
        lambda: utils.compare_models(x, damaged, model_types=["ridge"]),
        lambda: utils.plot_predictions(damaged, y),
        lambda: utils.plot_residuals(y, damaged),
        lambda: utils.plot_learning_curve(x, damaged, model_type="ridge"),
        lambda: MLP().train(x, np.ma.column_stack([damaged]*3), epochs=1),
    ):
        with pytest.raises(ValueError, match="masked"):
            call()
    model, _ = utils.train_predictor(x, y, model_type="ridge")
    clean = np.ma.array(y, mask=False)
    same, _ = utils.train_predictor(x, clean, model_type="ridge")
    np.testing.assert_array_equal(model.predict(x), same.predict(x))


def test_masked_features_and_checkpoint_labels_rejected(tmp_path):
    from fibernet.analysis.snapshot_features import SnapshotFeatureExtractor
    from fibernet.ml.physical_dataset import DatasetStream
    from fibernet.rl.utils import plot_reward_curve, plot_convergence
    pos = np.ma.array([[0., 0.], [1., 0.], [0., 1.]], mask=[[0,0],[1,0],[0,0]])
    edges = np.array([[0,1],[1,2],[2,0]])
    with pytest.raises(ValueError, match="masked"):
        SnapshotFeatureExtractor().extract(pos, edges)
    with pytest.raises(ValueError, match="masked"):
        light_features(pos, edges)
    for f in (plot_reward_curve, plot_convergence):
        with pytest.raises(ValueError, match="masked"):
            f(np.ma.array([1., 1000.], mask=[0,1]))
    graph = SimpleNamespace(node_positions=lambda: pos.data, edge_array=lambda: edges)
    labels = np.ma.array([1., 1000., 3.], mask=[0,1,0])
    path = tmp_path / "test.npz"
    stream = DatasetStream(
        dict(seed0=0, mode="physics", acquisition="random"), path=path,
        factory_builder=lambda seed, cfg, rng: SimpleNamespace(seed=seed, build=lambda: graph),
        feature_fn=lambda *a: np.ones(14),
        sample_fn=lambda factory: (np.ones(14), labels),
        spec_fn=lambda factory: dict(seed=factory.seed),
    )
    with pytest.raises(ValueError, match="too many rejected"):
        stream.generate(1)
    with np.load(path, allow_pickle=False) as data:
        assert data["Y"].shape == (0, 3)
        assert "masked" in str(data["meta"])


@pytest.mark.parametrize("content", [
    "feat_x,max_force\n1,2,3\n",
    "feat_x,max_force\n1,2\n3,4,5\n",
    "feat_x,max_force\n1\n",
    "feat_x,feat_x,max_force\n1,2,3\n",
    "feat_x,max_force,max_force\n1,2,3\n",
])
def test_csv_rejects_malformed_before_writes(tmp_path, content):
    pytest.importorskip("pandas")
    source = tmp_path / "source.csv"
    source.write_text(content)
    output = tmp_path/"out"
    with pytest.raises(ValueError, match="CSV"):
        utils.predict_from_csv(source, output_dir=output)
    assert not output.exists()


def test_csv_units_and_quoted_fields(tmp_path):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(9)
    area = rng.uniform(1, 10, 60)
    length = rng.uniform(1, 10, 60)
    # Axial load P = stress * A, here sigma = 3 in original input units.
    y = 3*area
    results = []
    for factor in (1., 1e-12):
        path = tmp_path/f"{factor}.csv"
        pd.DataFrame({"feat_area": area * factor, "feat_length": length,
                      "feat_constant": 1, "max_force": y, "comment": 'quoted,\nvalid'}).to_csv(path,index=False)
        with pytest.warns(UserWarning, match="constant"):
            result = utils.predict_from_csv(path, model_type="ridge")
        assert result["feature_names"] == ["feat_area", "feat_length"]
        results.append(result["model"].predict([[5*factor, 3]]).item())
    assert results[0] == pytest.approx(results[1], rel=1e-12)


def test_ensemble_valid_denominator_and_async_identity():
    import fibernet as fn
    def generate(seed):
        f = fn.Fiber.straight([0., 0., 0.], [seed+1., 0., 0.], radius=.1)
        return fn.FiberNetwork(fibers=[f])
    def measure(n):
        length = n.fibers[0].length
        return {"mean_length": length} if length <= 4 else {}
    result = convergence_study(generate, measure, ensemble_sizes=[4,16,64], base_seed=0)
    for n, row in result.items():
        assert row["num_valid"] == 4 and row["num_missing"] == n-4
        assert row["error"] == pytest.approx(np.std([1,2,3,4])/2)
        assert row["seeds"] == [0,1,2,3]
    rows = EnsembleResult(networks=[0,1,2,3], seeds=[10,11,12,13])
    def completion(i):
        time.sleep(.001*(4-i))
        if i == 1:
            raise ValueError("failed")
        return {"a": np.nan if i == 2 else i, "empty": np.ma.masked}
    with pytest.warns(UserWarning):
        s = ensemble_analysis(rows, completion, parallel=True, show_progress=False)
    np.testing.assert_array_equal(s["a"]["values"], [0,3])
    assert s["a"]["indices"] == [0,3] and s["a"]["seeds"] == [10,13]
    assert s["empty"]["num_valid"] == 0 and s["empty"]["mean"] is None
    missing = convergence_study(generate, lambda n: {}, ensemble_sizes=[2], base_seed=0)
    assert missing[2]["error"] is None and missing[2]["num_missing"] == 2


def test_r2_scaling_shape_and_independent_multioutput_baselines():
    y = np.arange(1., 5)
    assert r2_score(y, y) == r2_score(y*1e-9, y*1e-9) == 1.
    assert r2_score(y[:, None], y) == 1.
    a = np.column_stack([y, y+1e9])
    b = np.broadcast_to(a.mean(0), a.shape)
    assert r2_score(a, b) == pytest.approx(0., abs=1e-15)
    assert r2_score(y+10, y+11) == pytest.approx(1 - 4/5)
    assert np.isnan(r2_score(np.ones(4), np.ones(4)))
    with pytest.raises(ValueError, match="matching"):
        r2_score(a, y)


def test_unsigned_residuals_have_physical_sign():
    fig = utils.plot_residuals(np.array([1,2], np.uint8), np.array([3,1], np.uint8))
    np.testing.assert_array_equal(fig.axes[0].collections[0].get_offsets()[:, 1], [-2,1])


def test_deeponet_explicit_paired_points_and_history():
    torch = pytest.importorskip("torch")
    from fibernet.ml.neural_operator import FiberDeepONet, NeuralOperatorTrainer
    torch.manual_seed(32)
    model = FiberDeepONet(branch_dim=2, trunk_dim=2, hidden=[8])
    trainer = NeuralOperatorTrainer(model)
    x = np.zeros((8, 2))
    coords = np.broadcast_to([[0.,0.],[1.,.5],[.25,.75]], (8,3,2)).copy()
    # x+2y is the known spatial label, independent of branch parameters.
    y = coords[:,:,0] + 2*coords[:,:,1]
    for kwargs in ({}, {"coords": coords, "X_val": x, "y_val": y},
                   {"coords": coords[:, :2]}):
        with pytest.raises(ValueError, match="coordinates"):
            trainer.fit(x, y, epochs=1, **kwargs)
    with pytest.raises(ValueError, match="coordinates"):
        trainer.predict(x)
    seen = []
    def inspect(module, args):
        seen.append(args[1].detach().numpy().copy())
    hook = model.register_forward_pre_hook(inspect)
    result = trainer.fit(x,y,coords, X_val=x,y_val=y,coords_val=coords,
                         epochs=2,batch_size=8,verbose=False)
    hook.remove()
    assert len(result["history"].train_losses) == len(result["history"].val_losses) == 2
    assert len(seen) == 4
    for c in seen:
        np.testing.assert_array_equal(c, coords)
    pred = trainer.predict(x, coords)
    np.testing.assert_array_equal(pred, trainer.predict(x, coords))
    assert pred.shape == (8,3,1)
    np.testing.assert_allclose(pred[:, ::-1], trainer.predict(x, coords[:, ::-1].copy()), atol=1e-7)


def test_torch_train_mask_preflight():
    torch = pytest.importorskip("torch")
    from fibernet.ml.training import train_model, cross_validate_torch
    x = np.arange(10.).reshape(-1,1)
    y = np.ma.array(x.copy(), mask=x==2)
    model = torch.nn.Linear(1,1)
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(ValueError, match="masked"):
        train_model(model,x,y,epochs=1,verbose=False)
    for p, original in zip(model.parameters(),before):
        assert torch.equal(p, original)
    with pytest.raises(ValueError, match="masked"):
        cross_validate_torch(lambda: torch.nn.Linear(1,1), x, y, epochs=1,verbose=False)
