"""Numerical regressions for FN-AUD-137–139."""
import copy
import json
import numpy as np
import pytest
import fibernet as fn
from fibernet import materials
from fibernet.core import material
from fibernet.utils.config import ExperimentConfig, run_from_config, create_template_config

def cfg(seed=93, mat=None, request=None):
    return ExperimentConfig(
        network={'generator':'random_straight_2d', 'seed':seed,
                 'parameters':{'num_fibers':5,'fiber_length':2.,'ensure_connected':False}},
        material=mat or {}, simulation=request or {},
    )

@pytest.mark.parametrize('name,legacy,standard',[('cellulose',10e9,120e9),('fibrin',1e6,5e6)])
def test_137_separate_material_sources_and_replay(tmp_path,name,legacy,standard):
    for db,source,E in [(material,'fibernet.core.material',legacy),(materials,'fibernet.materials',standard)]:
        m=db.get_material(name)
        assert m.youngs_modulus==E
        assert m.extra['fibernet_material_preset']=={
            'source':source,'lookup':name,'units':'SI','kind':'illustrative_preset'}
        c=cfg(mat={'type':name,'source':source})
        result=run_from_config(c)
        assert result['material_resolution']['source']==source
        assert result['material_resolution']['properties']['youngs_modulus']==E
        config_path=tmp_path/'config.json'; result['config'].to_json(config_path)
        saved=ExperimentConfig.from_json(config_path)
        assert saved.metadata['resolved_material']['properties']['youngs_modulus']==E
        assert run_from_config(saved)['network'].fibers[0].material.youngs_modulus==E
        network_path=tmp_path/'network.json';result['network'].save_json(str(network_path))
        recovered=fn.FiberNetwork.load_json(str(network_path)).fibers[0].material
        assert recovered.extra['fibernet_material_preset']['source']==source
        g=fn.StructureGraph(2);a=g.add_node((0.,0.));b=g.add_node((.01,0.))
        g.add_edge(a,b,radius=.0001,material=recovered)
        v=fn.simulate(g,backend='fem',stretch_ratio=1.01,nonlinear=False,
                      material_mode='graph',length_unit='m',
                      grip_node_ids={'left':[a],'right':[b]})
        expected=E*np.pi*.0001**2*.01
        assert v.max_force==pytest.approx(expected,rel=1e-8)
        print(name,source,E,v.max_force,expected)
    assert run_from_config(cfg(mat={'type':name}))['network'].fibers[0].material.youngs_modulus==standard

def test_138_reuse_config_not_mutated():
    c=cfg(mat={'type':'cellulose'})
    before=c.to_dict(); oldhash=c.compute_hash()
    first=run_from_config(c)
    assert first['network'].fibers[0].material.youngs_modulus==120e9
    assert c.to_dict()==before and c.compute_hash()==oldhash
    assert first['config'] is not c
    assert first['config'].compute_hash()==first['config_hash']==oldhash
    c.network['seed']=17;c.material={}
    replay=run_from_config(c);fresh=run_from_config(cfg(seed=17))
    assert replay['network'].fibers[0].material.youngs_modulus==fresh['network'].fibers[0].material.youngs_modulus==1e9
    for a,b in zip(replay['network'].fibers,fresh['network'].fibers):
        np.testing.assert_array_equal(a.centerline,b.centerline)
    assert first['config'].network['seed']==93
    assert first['config'].material['type']=='cellulose'

def test_138_failed_run_and_conflicts_do_not_mutate(monkeypatch):
    from fibernet import gen
    c=cfg(mat={'type':'cellulose'});before=c.to_dict()
    def fail(**kwargs):
        raise RuntimeError('fixture')
    monkeypatch.setattr(gen,'random_straight_2d',fail)
    with pytest.raises(RuntimeError,match='fixture'): run_from_config(c)
    assert c.to_dict()==before
    c.network['parameters']['seed']=42;before=c.to_dict()
    with pytest.raises(ValueError,match='seed conflicts'): run_from_config(c)
    assert c.to_dict()==before
    del c.network['parameters']['seed'];c.network['parameters']['material']={'youngs_modulus':1e9}
    before=c.to_dict()
    with pytest.raises(ValueError,match='material conflicts'):run_from_config(c)
    assert c.to_dict()==before

def test_138_direct_material_config_json_preserves_type(tmp_path):
    c=cfg();c.network['parameters']['material']=fn.Material(youngs_modulus=2e9)
    p=tmp_path/'input.json';c.to_json(p)
    r=run_from_config(p)
    assert isinstance(r['network'].fibers[0].material,fn.Material)
    assert r['network'].fibers[0].material.youngs_modulus==2e9
    assert isinstance(c.network['parameters']['material'],fn.Material)

@pytest.mark.parametrize('kind',['fem','mechanics','mechanical','dma','thermal','typo',None])
def test_139_unsupported_simulation_preflight(kind,tmp_path,monkeypatch):
    from fibernet import gen
    called=[]
    monkeypatch.setattr(gen,'random_straight_2d',lambda **kw:called.append(kw))
    c=cfg(request={'type':kind});c.output={'directory':str(tmp_path/'not_written')}
    before=c.to_dict()
    with pytest.raises(NotImplementedError,match='unsupported|Unsupported'):run_from_config(c)
    assert not called and not (tmp_path/'not_written').exists() and c.to_dict()==before

def test_139_template_record_roundtrip(tmp_path):
    for kind in ('mechanical','dma','parametric'):
        p=tmp_path/f'{kind}.json'; c=create_template_config(p,kind); loaded=ExperimentConfig.from_json(p)
        assert loaded.metadata['template_execution']=='record_only'
        assert loaded.compute_hash()==c.compute_hash()
        with pytest.raises(NotImplementedError):run_from_config(loaded)
        if kind=='parametric':
            assert loaded.parametric['parameters']['num_fibers']==[50,100,150,200]
            assert loaded.network['base_parameters']['fiber_length']==10.
    assert len(list(tmp_path.iterdir()))==3

def test_139_network_only_and_unsupported_outputs(tmp_path,capsys):
    c=cfg();r=run_from_config(c)
    assert r['execution']=='network_only' and 'network' in r
    assert 'no simulation executed' in capsys.readouterr().out
    c.output={'directory':str(tmp_path/'no'),'formats':['pandas']}
    with pytest.raises(NotImplementedError,match='Unsupported output request'):run_from_config(c)
    assert not (tmp_path/'no').exists()

def test_138_previous_resolved_record_is_not_a_new_input(tmp_path):
    c=run_from_config(cfg(mat={'type':'cellulose'}))['config']
    p=tmp_path/'config.json'; c.to_json(p)
    saved=ExperimentConfig.from_json(p); saved.material={}
    r=run_from_config(saved)
    assert 'resolved_material' not in r['config'].metadata
    assert 'material_resolution' not in r
    assert r['network'].fibers[0].material.youngs_modulus==1e9
    assert saved.metadata['resolved_material']['properties']['youngs_modulus']==120e9
