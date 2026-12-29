"""Synthetic named-inference, scoring and versioned raster acceptance."""
import json
import pickle

import numpy as np
import pytest

import fibernet as fn


def test_fitted_feature_identity_and_artifact_named_replay(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from fibernet.ml.utils import train_predictor, plot_feature_importance, predict_from_csv
    x = np.tile([[1.,1.],[1.,2.],[2.,1.],[2.,2.]], (20,1))
    y = 30*x[:,0]
    for names in (["area"], ["area","area"], ["area","","x"], ["area",1]):
        with pytest.raises(ValueError, match="feature_names"):
            train_predictor(x,y,model_type="ridge",feature_names=names)
    names = ["area","length"]
    model,_ = train_predictor(x,y,model_type="ridge",alpha=0.,feature_names=names)
    names.reverse()
    fig=plot_feature_importance(model)
    assert fig.axes[0].get_yticklabels()[0].get_text() == "area"
    with pytest.raises(ValueError,match="fitted predictor"):
        plot_feature_importance(model,names)
    path=tmp_path/"dataset.csv"
    pd.DataFrame({"feat_area":x[:,0],"feat_length":x[:,1],"max_force":y}).to_csv(path,index=False)
    # RF with two area levels predicts the independently known force 30 N.
    result=predict_from_csv(path,model_type="rf",output_dir=tmp_path/"out")
    with (tmp_path/"out/model.pkl").open("rb") as stream:
        saved=pickle.load(stream)
    for artifact in (result,saved):
        value=fn.predict_named(artifact,{"feat_length":2.,"feat_area":1.})
        assert value["predictions"] == pytest.approx([30.])
        assert value["target"] == "max_force"
        assert value["features"] == ["feat_area","feat_length"]
    # Historical unversioned CSV artifact lacked target and canonical features.
    old={"model":saved["model"],"feature_names":saved["features"]}
    assert fn.predict_named(old,{"feat_length":2.,"feat_area":1.})["predictions"] == pytest.approx([30.])
    bad=dict(saved,features=list(reversed(saved["features"])))
    with pytest.raises(ValueError,match="conflict"):
        fn.predict_named(bad,{"feat_length":2.,"feat_area":1.})
    bad["feature_names"] = bad["features"]
    with pytest.raises(ValueError,match="fitted predictor"):
        fn.predict_named(bad,{"feat_length":2.,"feat_area":1.})


def test_r2_undefined_holdouts_do_not_fit_or_write(tmp_path,monkeypatch):
    pd=pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from fibernet.ml.utils import train_predictor,cross_validate,predict_from_csv,compare_models
    from sklearn.linear_model import Ridge,LinearRegression
    def forbidden(*args,**kwargs): pytest.fail("undefined R² reached fit")
    monkeypatch.setattr(Ridge,"fit",forbidden)
    monkeypatch.setattr(LinearRegression,"fit",forbidden)
    for y in (np.arange(5.),np.ones(20)):
        x=np.arange(len(y)).reshape(-1,1)
        for call in (lambda:train_predictor(x,y,model_type="ridge"),
                     lambda:cross_validate(x,y,model_type="ridge"),
                     lambda:compare_models(x,y,model_types=["ridge"])):
            with pytest.raises(ValueError,match="R²"):
                call()
        path=tmp_path/"data.csv"
        pd.DataFrame({"feat_x":x[:,0],"max_force":y}).to_csv(path,index=False)
        output=tmp_path/"output"
        with pytest.raises(ValueError,match="R²"):
            predict_from_csv(path,model_type="ridge",output_dir=output)
        assert not output.exists()
        old=tmp_path/"model.pkl";old.write_bytes(b"previous model checkpoint")
        with pytest.raises(ValueError,match="R²"):
            fn.train_model(path,features=["feat_x"],model_type="lr",save_path=old)
        assert old.read_bytes()==b"previous model checkpoint"


def test_two_test_rows_nonconstant_holdout_and_strict_json(tmp_path):
    pd=pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from fibernet.ml.utils import train_predictor,cross_validate,predict_from_csv,plot_predictions
    x=np.arange(10.).reshape(-1,1);y=3*x[:,0]
    _,metrics=train_predictor(x,y,model_type="ridge")
    assert metrics["n_test"]==2 and np.isfinite(metrics["r2"])
    assert len(cross_validate(x,y,model_type="ridge")["fold_r2s"])==5
    path=tmp_path/"good.csv"
    pd.DataFrame({"feat_x":x[:,0],"max_force":y}).to_csv(path,index=False)
    predict_from_csv(path,model_type="ridge",output_dir=tmp_path/"good")
    def reject_constant(value): pytest.fail(f"nonfinite JSON constant {value}")
    result=json.loads((tmp_path/"good/metrics.json").read_text(),parse_constant=reject_constant)
    assert result["metrics"]["n_test"]==2
    fig=plot_predictions([2.],[2.])
    assert "unavailable" in fig.axes[0].get_title()


def _graph(scale=1., reverse=False, internal=(), *, end=(10.,0.)):
    g=fn.StructureGraph(dimension=2,tolerance=1e-15*scale)
    a=g.add_node([0.,0.],merge=False)
    b=g.add_node(np.asarray(end)*scale,merge=False)
    eid=g.add_edge(b if reverse else a,a if reverse else b,radius=.1*scale)
    if len(internal):
        coords=np.asarray(internal)*scale
        g.edges[eid].internal_points=np.column_stack([coords,np.zeros(len(coords))])
        if reverse:g.edges[eid].internal_points=g.edges[eid].internal_points[::-1].copy()
    return g


def test_normalized_raster_unit_direction_and_subdivision():
    pytest.importorskip("torch")
    from fibernet.ml.field_prediction import structure_to_field_input
    def raster(g):
        return structure_to_field_input(g,grid_size=(48,64),representation="normalized_v2",
              channels=["density","orientation_cos2","orientation_sin2","connectivity","radius"])
    default=raster(_graph())
    for graph in [_graph(.001),_graph(1e3,reverse=True),_graph(reverse=True),
                  _graph(internal=[[2.,0.],[5.,0.],[8.,0.]])]:
        np.testing.assert_allclose(raster(graph),default,rtol=1e-6,atol=1e-7)
    assert default.dtype==np.float32 and default.shape==(5,48,64)
    # Straight horizontal path spans precisely 63 pixel units, regardless of
    # subsegment count. Non-empty support has cos(2theta)=1, sin(2theta)=0.
    assert default[0].sum()==pytest.approx(63,rel=1e-6)
    support=default[0]>0
    np.testing.assert_allclose(default[1][support],1)
    np.testing.assert_allclose(default[2][support],0)
    np.testing.assert_allclose(default[4][support],.01)
    # Physical 3-4-5 sloping segment: angle measured in isotropic pixels.
    diag=raster(_graph(end=(4.,3.)))
    support=diag[0]>0
    np.testing.assert_allclose(diag[1][support],7/25,atol=1e-6)
    np.testing.assert_allclose(diag[2][support],24/25,atol=1e-6)
    np.testing.assert_allclose(raster(_graph(reverse=True,end=(4.,3.))),diag,atol=1e-7)
    # A curved path contains more material, not the same chord-only raster.
    bent=raster(_graph(internal=[[5.,5.]]))
    assert bent[0].sum()==pytest.approx(63*np.sqrt(2),rel=1e-6)
    assert not np.allclose(bent,default)
    np.testing.assert_allclose(raster(_graph(reverse=True,internal=[[5.,5.]])),bent,atol=1e-7)


def test_normalized_raster_zero_and_legacy_compatibility():
    pytest.importorskip("torch")
    from fibernet.ml.field_prediction import structure_to_field_input
    g=_graph()
    with pytest.warns(FutureWarning,match="legacy_v1"):
        implicit=structure_to_field_input(g)
    explicit=structure_to_field_input(g,representation="legacy_v1")
    np.testing.assert_array_equal(implicit,explicit)
    assert explicit.shape==(3,64,64) and explicit[0].sum()==pytest.approx(50,rel=1e-6)
    assert structure_to_field_input(g,representation="normalized_v2").shape==(4,64,64)
    with pytest.raises(ValueError,match="channels"):
        structure_to_field_input(g,channels=["orientation"],representation="normalized_v2")
    three_d=fn.StructureGraph(dimension=3)
    with pytest.raises(ValueError,match="3-D"):
        structure_to_field_input(three_d,representation="normalized_v2")
    empty=fn.StructureGraph(dimension=2)
    assert not np.any(structure_to_field_input(empty,representation="normalized_v2"))


def test_dataframe_native_feature_identity():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from fibernet.ml.utils import train_predictor, plot_feature_importance
    from sklearn.linear_model import LinearRegression
    x = pd.DataFrame({"area":np.arange(20.),"length":np.tile([1.,2.],10)})
    y = 3*x["area"]
    with pytest.raises(ValueError,match="DataFrame column order"):
        train_predictor(x,y,model_type="ridge",feature_names=["length","area"])
    model,_=train_predictor(x,y,model_type="ridge")
    assert [t.get_text() for t in plot_feature_importance(model).axes[0].get_yticklabels()][0]=="area"
    # Also refuse contradictory labels on an externally fitted trusted model.
    external=LinearRegression().fit(x,y)
    artifact={"model":external,"features":["length","area"]}
    with pytest.raises(ValueError,match="estimator column names"):
        fn.predict_named(artifact,{"area":2.,"length":1.})


def test_normalized_v2_uses_linear_degree_inventory_and_real_curve_bounds(monkeypatch):
    pytest.importorskip("torch")
    from fibernet.ml.field_prediction import structure_to_field_input
    # Largeish structured network: no O(E^2) graph.degree scans in new raster.
    g=fn.StructureGraph(dimension=2)
    for i in range(50):
        for j in range(50):g.add_node([i,j],merge=False)
    for i in range(50):
        for j in range(49):
            g.add_edge(i*50+j,i*50+j+1)
    monkeypatch.setattr(g,"degree",lambda *_:pytest.fail("quadratic degree scan"))
    field=structure_to_field_input(g,representation="normalized_v2")
    assert field.shape==(4,64,64)
    # 50 unbroken rows of length 63 in common isotropic pixel coordinates.
    assert field[0].sum()==pytest.approx(3150,rel=1e-6)
