import csv,json,os,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import fibernet as fn
from fibernet.gen.custom_cells import CustomCellRegistry,CustomCell
from fibernet.rl.utils import save_agent,load_agent,evaluate_agent
from fibernet.sim.reduced_beam import Engine2,Engine2Config

class Agent:
    def predict(self,obs): return np.zeros(1)
class Pair:
    def reset(self): return np.ones(1),{}
    def step(self,a): return np.ones(1),-1.,True,False,{}

A={"nodes":[[0,0],[1,0]],"edges":[[0,1]]}
B={"nodes":[[0,0],[1,0],[1,1]],"edges":[[0,1],[1,2],[2,0]]}

def test_173(tmp_path):
    p=tmp_path/'cells.json'
    x=CustomCellRegistry(p)
    x.save('a',A);CustomCellRegistry(p).save('b',B);x.save('c',B)
    assert sorted(CustomCellRegistry(p).load())==['a','b','c']
    sibling=p.with_suffix('.json.tmp');sibling.write_bytes(b'observer')
    x.save('My-Cell', A)
    before=p.read_bytes()
    for key,cell in [('My Cell',B),('一字',A),('bad',CustomCell([[0,0],[1,0]],[[0,9]]))]:
        with pytest.raises(ValueError): x.save(key,cell)
        assert p.read_bytes()==before
    assert sibling.read_bytes()==b'observer'
    x.save('my_cell',B)
    assert CustomCellRegistry(p).load()['my_cell'].to_mapping()['edges']==B['edges']
    data=json.loads(p.read_text());data['broken']={'nodes':[]}
    p.write_text(json.dumps(data));before=p.read_bytes()
    assert 'broken' not in x.load(strict=False)
    with pytest.raises(ValueError):x.save('d',A)
    assert p.read_bytes()==before

def test_192_pickle(tmp_path):
    p=tmp_path/'agent.pkl'
    save_agent(Agent(),p,metadata={'unit':'m/N'})
    before=p.read_bytes()
    assert evaluate_agent(load_agent(p),Pair(),n_episodes=2,verbose=False)['mean_reward']==-1.
    with pytest.raises(Exception):save_agent(Agent(),p,metadata={'bad':lambda x:x})
    assert p.read_bytes()==before
    assert evaluate_agent(load_agent(p),Pair(),n_episodes=1,verbose=False)['mean_reward']==-1.

def test_192_torch(tmp_path):
    torch=pytest.importorskip("torch")
    from fibernet.ml.training import save_model_bundle
    p=tmp_path/'model.pt';m=torch.nn.Linear(2,1);save_model_bundle(m,p)
    before=p.read_bytes()
    with pytest.raises(Exception):save_model_bundle(m,p,metadata={'bad':lambda x:x})
    assert p.read_bytes()==before
    saved=torch.load(p,weights_only=False)
    for k,v in m.state_dict().items():assert torch.equal(v,saved['model_state_dict'][k])

def graph(n):
    g=fn.StructureGraph(2);ids=[g.add_node([float(i),0]) for i in range(n)]
    for u,v in zip(ids,ids[1:]):g.add_edge(u,v)
    return g

def test_183_184_185():
    g=graph(5);cfg=Engine2Config(target_stretch=1.01,num_steps=20,save_interval=20,grip_pct=.05,use_contact=False)
    solver=Engine2(g,cfg);first=solver.run()
    expected=first.force_curve.copy();expected_energy=first.energies['axial'].copy()
    first.left_nodes[0]=1;first.right_nodes[0]=2
    first.metadata['node_ids'][0]=99;first.metadata['edge_ids'][0]=99
    again=solver.run()
    np.testing.assert_array_equal(expected,again.force_curve)
    np.testing.assert_array_equal(expected_energy,again.energies['axial'])
    assert again.metadata['node_ids']==list(range(5))
    for key,val in [('grip_pct',.3),('r_contact',2.),('use_contact',True)]:
        old=getattr(cfg,key);setattr(cfg,key,val)
        with pytest.raises(ValueError,match='rebuild'):solver.run()
        setattr(cfg,key,old)
    for steps,inc,executed in [(7,3,6),(3,7,7),(6,3,6)]:
        events=[];cfg.num_steps=steps;cfg.n_increments=inc
        r=solver.run(lambda a,b:events.append((a,b)))
        assert r.metadata['num_steps']==executed and r.metadata['requested_num_steps']==steps
        assert events.count((executed,executed))==1

def test_193_batch(tmp_path,monkeypatch):
    import fibernet.easy as easy
    from fibernet.sim.accelerated import SimResult
    calls=[]
    class Engine:
        def stretch_test(self,g,**kw):
            calls.append(g.num_nodes)
            return SimResult(mode='dynamics',n_nodes=g.num_nodes,n_edges=g.num_edges,
                             max_force=1.,displacements=np.zeros((g.num_nodes,3)),metadata={"stretch_protocol":{"partial_boundary_ties":[]}})
    monkeypatch.setattr(easy,'_taichi_engine_class',lambda:Engine)
    a,b,out=[tmp_path/n for n in ['A','B','out']]
    a.mkdir();b.mkdir();graph(2).save_json(a/'bar.json');graph(3).save_json(b/'BAR.json')
    csvfile=Path(easy.batch_simulate_from_json(str(a),str(out)))
    saved=(out/'bar_result.json').read_bytes(); prior=csvfile.read_bytes()
    # Existing alias identity exercises the actual same-file path on Linux.
    alias=out/'BAR_result.json'
    if alias.exists(): # actual insensitive filesystem
        with pytest.raises(ValueError, match='collision'):easy.batch_simulate_from_json(str(b),str(out))
    else:
        os.link(out/'bar_result.json',alias)
        with pytest.raises(ValueError, match='collision'):easy.batch_simulate_from_json(str(b),str(out))
        assert csvfile.read_bytes()==prior
        assert (out/'bar_result.json').read_bytes()==saved
        alias.unlink()
        # Counterpart: sensitive directory permits two independent outputs.
        easy.batch_simulate_from_json(str(b),str(out))
        assert json.loads(alias.read_text())['n_nodes']==3
        assert json.loads(saved)['n_nodes']==2
    assert (out/'bar_result.json').read_bytes()==saved

def test_251(tmp_path):
    torch=pytest.importorskip('torch')
    from fibernet.ml.diffusion import FiberDiffusion,GraphDiffusionGenerator
    torch.set_num_threads(1)
    def new():return GraphDiffusionGenerator(2,['volume','length'],FiberDiffusion(2,hidden=[8],n_steps=4))
    torch.manual_seed(42)
    x=np.arange(16,dtype=np.float32).reshape(8,2)
    src=new();src.train(x,epochs=1,batch_size=4,verbose=False)
    p=tmp_path/'d.pt';src.save(p)
    trained=new();trained.train(2*x,epochs=1,batch_size=4,verbose=False)
    for target in [new(),trained]:
        target.load(p)
        for use_ema in [True,False]:
            torch.manual_seed(9);ref=src.generate(n=1,use_ema=use_ema)
            torch.manual_seed(9);actual=target.generate(n=1,use_ema=use_ema)
            np.testing.assert_array_equal(ref,actual)
    bundle=torch.load(p,weights_only=False);bundle.pop('ema_state');torch.save(bundle,p)
    trained.load(p);assert trained.trainer.ema_model is None
    torch.manual_seed(9);ref=src.generate(n=1,use_ema=False)
    torch.manual_seed(9);np.testing.assert_array_equal(ref,trained.generate(n=1,use_ema=True))

def test_191_real_sb3(tmp_path):
    gym=pytest.importorskip('gymnasium');sb3=pytest.importorskip('stable_baselines3')
    import torch
    torch.set_num_threads(1)
    class RodPair(gym.Env):
        def __init__(self):
            self.action_space=gym.spaces.Box(-.5,.5,(1,),np.float32)
            self.observation_space=gym.spaces.Box(0.,2.,(1,),np.float32)
        def reset(self,seed=None,options=None):
            super().reset(seed=seed);return np.ones(1,np.float32),{}
        def step(self,a):
            c=1/(1-float(a[0])**2)
            return np.array([c],np.float32),-c,True,False,{}
    m=sb3.PPO('MlpPolicy',RodPair(),n_steps=4,batch_size=4,n_epochs=3,seed=10,device='cpu')
    m.learn(8)
    p=tmp_path/'model.zip';save_agent(m,p,metadata={'unit':'m/N'})
    loaded=load_agent(p,device='cpu');native=sb3.PPO.load(p,device='cpu')
    assert type(loaded) is sb3.PPO
    assert loaded.fibernet_metadata=={'unit':'m/N'}
    assert loaded.num_timesteps==native.num_timesteps==8
    for model in [loaded,native]:
        model.set_env(RodPair());torch.manual_seed(243);np.random.seed(243)
        model.learn(4,reset_num_timesteps=False)
    assert loaded._n_updates==native._n_updates
    np.testing.assert_array_equal(loaded.predict(np.ones(1,np.float32),deterministic=True)[0],
                                  native.predict(np.ones(1,np.float32),deterministic=True)[0])
    with pytest.raises(ValueError,match='conflicts'):load_agent(p,algorithm='A2C')
    before=p.read_bytes()
    with pytest.raises(Exception):save_agent(m,p,metadata={'bad':lambda x:x})
    assert p.read_bytes()==before
    plain=tmp_path/'legacy.zip';m.save(plain)
    with pytest.raises(ValueError,match='explicit'):load_agent(plain)
    assert type(load_agent(plain,algorithm='PPO')) is sb3.PPO

def test_194_viscoelastic_checkpoint_consistency(tmp_path):
    from fibernet.sim._viscoelastic_fem import ViscoelasticResult
    g=graph(2);law=fn.LinearViscoelasticMaterial.standard_linear_solid(1e6,3e6,.5)
    t=[0.,.25,.5]
    constraints={0:[[0.,0.,0.]]*3,1:[[0.,None,None],[.001,None,None],[.001,None,None]]}
    result=fn.simulate(g,backend='fem',mode='history',material=law,times=t,
                       constraints=constraints,length_unit='m')
    p=tmp_path/'visco.json';result.save(p)
    assert ViscoelasticResult.load(p).axial_stress[-1,0]==pytest.approx(2333.333333333333)
    wrong=json.loads(p.read_text());wrong['axial_stress'][-1][0]*=1000
    p.write_text(json.dumps(wrong))
    with pytest.raises(ValueError,match='axial stress mismatch'):ViscoelasticResult.load(p)

def test_273_inverse_log_precision(tmp_path):
    from fibernet.ml.curve_inverse import InverseRecord,save_log
    r=[InverseRecord(0,'a','a',[],4e-6,4e-6),InverseRecord(1,'a','b',[],1e-6,1e-6)]
    p=tmp_path/'log.jsonl';save_log(p,{'records':r})
    rows=[json.loads(line) for line in p.read_text().splitlines()]
    assert [x['dist'] for x in rows]==[4e-6,1e-6]
    assert [x['best_dist'] for x in rows]==[4e-6,1e-6]

@pytest.mark.parametrize('op',[lambda f:f.resample(4),lambda f:f.translate([1,0,0]),lambda f:f.rotate(np.eye(3))])
def test_241_fiber_transform_independent(op):
    from fibernet.core.fiber import Fiber,CrossSection
    from fibernet.core.material import Material
    material=Material(youngs_modulus=300,extra={'x':[1]})
    f=Fiber(np.array([[0.,0.,0.],[1.,0.,0.]]),material=material,
            cross_section=CrossSection.RECTANGULAR,cross_section_params={'width':.2,'height':.4,'nested':[1]})
    clone=op(f)
    assert clone.cross_section_area==pytest.approx(.08)
    clone.material.youngs_modulus=800
    clone.material.extra['x'][0]=5
    clone.cross_section_params['width']=.45;clone.cross_section_params['nested'][0]=5
    clone.centerline[0]=99
    assert f.cross_section_area==pytest.approx(.08) and f.material.youngs_modulus==300
    assert f.material.extra['x']==[1] and f.cross_section_params['nested']==[1]
    np.testing.assert_array_equal(f.centerline[0], [0,0,0])
