import json
import numpy as np
import pytest
from fibernet.gen.custom_cells import CustomCell,CustomCellRegistry


def test_nested_registry_settings_are_detached(tmp_path):
    spec={'nodes':[[0,0],[1,0]],'edges':[[0,1]],'settings':{'nested':{'x':7}}}
    path=tmp_path/'cells.json';registry=CustomCellRegistry(path)
    registry.save('a',spec)
    spec['settings']['nested']['x']=9
    assert registry.cells['a'].settings['nested']['x']==7
    assert CustomCellRegistry(path).load()['a'].settings['nested']['x']==7
    obj=CustomCell.from_mapping(spec)
    registry.replace_all({'a':obj})
    obj.settings['nested']['x']=11
    assert registry.cells['a'].settings['nested']['x']==9
    assert CustomCellRegistry(path).load()['a'].settings['nested']['x']==9


def test_diffusion_invalid_schema_does_not_change_live_sampler(tmp_path):
    torch=pytest.importorskip('torch')
    from fibernet.ml.diffusion import FiberDiffusion,GraphDiffusionGenerator
    torch.set_num_threads(1);torch.manual_seed(42)
    def new():
        return GraphDiffusionGenerator(2,['volume','length'],FiberDiffusion(2,hidden=[8],n_steps=4))
    x=np.arange(16,dtype=np.float32).reshape(8,2)
    source=new();source.train(x,epochs=1,batch_size=4,verbose=False)
    path=tmp_path/'valid.pt';source.save(path)
    live=new();live.train(x*2,epochs=1,batch_size=4,verbose=False)
    model,trainer=live.model,live.trainer
    live_mean,live_std=live.scaler_mean.copy(),live.scaler_std.copy()
    torch.manual_seed(9);expected=live.generate(n=1)
    variants=[
        {'scaler_mean':np.ones(3)}, {'scaler_std':np.ones(3)},
        {'scaler_mean':None}, {'scaler_std':None},
        {'scaler_mean':[0,np.nan]}, {'scaler_std':[1,np.inf]},
        {'scaler_std':[1,0]}, {'scaler_std':[1,-1]},
        {'scaler_mean':np.ma.array([1.,2.],mask=[0,1])},
        {'scaler_mean':['1','2']}, {'scaler_mean':[1j,2.]},
        {'feature_names':['volume']}, {'feature_names':['volume','volume']},
        {'feature_names':['volume',3]}, {'feature_names':['volume','']},
        {'n_features':True}, {'n_features':2.0},
    ]
    invalid=tmp_path/'invalid.pt'
    for change in variants:
        bundle=torch.load(path,weights_only=False);bundle.update(change);torch.save(bundle,invalid)
        with pytest.raises(ValueError):live.load(invalid)
        assert live.model is model and live.trainer is trainer
        assert live.feature_names==['volume','length'] and live.n_features==2
        np.testing.assert_array_equal(live.scaler_mean,live_mean)
        np.testing.assert_array_equal(live.scaler_std,live_std)
        torch.manual_seed(9);np.testing.assert_array_equal(live.generate(n=1),expected)
    live.load(path)
    torch.manual_seed(9);reference=source.generate(n=1)
    torch.manual_seed(9);np.testing.assert_array_equal(live.generate(n=1),reference)
    bundle=torch.load(path,weights_only=False)
    bundle.update(scaler_mean=None,scaler_std=None);torch.save(bundle,invalid)
    live.load(invalid)
    assert live.scaler_mean is None and live.scaler_std is None
    torch.manual_seed(9);reference=source.generate(n=1,denormalize=False)
    torch.manual_seed(9);np.testing.assert_array_equal(live.generate(n=1),reference)
