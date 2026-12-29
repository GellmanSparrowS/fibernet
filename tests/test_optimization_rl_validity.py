import json
import itertools
import numpy as np
import pytest


def test_hypervolume_against_rectangle_union():
    from fibernet.ml.optimization import ParetoAnalysis
    from fibernet.rl.multi_objective_rl import ParetoFrontExplorer
    ref=(-2.,-3.)
    rng=np.random.default_rng(10)
    for n in [1,2,8,20]:
        p=rng.integers([0,0],[8,9],size=(n,2)).astype(float)
        p=np.r_[p,p[:1],p[:1]-1]
        # Independent unit-cell integration over integer rectangle boundaries.
        expected=sum(any(x<a and y<b for a,b in p) for x in range(int(ref[0]),int(p[:,0].max())) for y in range(int(ref[1]),int(p[:,1].max())))
        m=ParetoAnalysis({'pareto_front':[{'values':(-q).tolist()} for q in p]})
        r=ParetoFrontExplorer({})
        rr=[{'objective_means':{'x':a,'y':b}} for a,b in p]
        assert m.hypervolume([-ref[0],-ref[1]])==expected
        assert r.hypervolume(rr,{'x':ref[0],'y':ref[1]})==expected
        with pytest.raises(ValueError): r.hypervolume(rr,{'x':99,'y':99})
    m=ParetoAnalysis({'pareto_front':[{'values':[-2.,0.]}]})
    assert m.hypervolume()>0


def test_pareto_missing_and_knee():
    from fibernet.ml.optimization import ParetoAnalysis,StructureSweeper
    from fibernet.rl.multi_objective_rl import ScalarizedMORL
    s=StructureSweeper(None,{})
    s.results=[{'id':'missing','mass':1},{'id':'good','mass':2,'flex':3},
               {'id':'zero','mass':3,'flex':0},{'id':'invalid','mass':0,'flex':np.nan}]
    r=s.pareto_front(['mass','flex'])
    assert {t['params']['id'] for t in r.front()}=={'good','zero'}
    assert len(r.rejected_trials)==2
    records=[{'id':z['id'],'objective_means':{k:v for k,v in z.items() if k!='id'}} for z in s.results]
    with pytest.warns(RuntimeWarning):
        assert {t['id'] for t in ScalarizedMORL.extract_pareto_front(records,['mass','flex'],[False,False])}=={'good','zero'}
    for order in itertools.permutations([[0,5],[1,1],[5,0]]):
        m=ParetoAnalysis({'pareto_front':[{'values':v} for v in order]})
        assert m.select_best(method='knee_point')['values']==[1,1]


def test_active_labels_and_pool():
    from fibernet.ml.active_learning import ActiveLearningLoop,UncertaintySampling
    X=np.arange(12.)[:,None]
    def fail(x):raise RuntimeError('unconverged')
    l=ActiveLearningLoop(simulator=fail)
    with pytest.raises(ValueError,match='no successful'): l.initialize(X,n_initial=10)
    assert len(l.labeled_indices)==0 and len(l.failed_indices)==10
    l=ActiveLearningLoop(simulator=lambda x:{'wrong':20.,'force':float(x[0])},target_key='force',
                         acquisition=UncertaintySampling(model_type='ridge'),model_type='ridge')
    l.initialize(X,n_initial=10)
    assert np.array_equal(l.X_labeled[:,0],l.y_labeled)
    a=l.step(4); b=l.step(4)
    assert a['n_labeled']==b['n_labeled']==12 and len(a['selected_indices'])==2 and not b['selected_indices']
    assert b['exhausted'] and b['r2'] is None
    l.initialize(X,n_initial=10)
    assert not l.iteration_history


def test_bo_domain_and_failure(tmp_path):
    pytest.importorskip('skopt')
    from fibernet.rl.utils import run_bayesian_optimization
    for options in [[2,5],[2.5,5.5],['square','chiral']]:
        path=tmp_path/'valid.json'
        seen=[]
        def fn(p):seen.append(p['x']);return 0. if p['x']==options[0] else 1.
        r=run_bayesian_optimization(fn,{'x':options},n_iter=6,n_initial=6,verbose=False,save_path=str(path))
        assert set(seen)<=set(options) and r['best_params']['x'] in options
        saved=json.loads(path.read_text())
        assert type(saved['best_params']['x']) is type(options[0])
        assert saved['all_params'] and len(saved['all_params'])==6
    fail_path=tmp_path/'failure.json'
    for invalid in [np.nan,np.inf,np.ma.masked]:
        with pytest.raises(ValueError):
            run_bayesian_optimization(lambda _:invalid,{'x':(0.,1.)},n_iter=3,n_initial=3,verbose=False,save_path=str(fail_path))
        assert not fail_path.exists()


def test_optuna_failure():
    pytest.importorskip('optuna')
    from fibernet.ml.optimization import MultiObjectiveOptimizer
    from fibernet.rl.hyperparams import tune_env_params
    def fail(_):raise RuntimeError('unconverged')
    with pytest.raises(RuntimeError,match='unconverged'):
        MultiObjectiveOptimizer(fail,{'x':(0.,1.)},n_objectives=2).optimize(3,verbose=False)
    with pytest.raises(RuntimeError,match='unconverged'):
        tune_env_params(lambda **p:p, fail,param_space={'x':{'type':'float','low':0.,'high':1.}},n_trials=3,verbose=False)
    result=MultiObjectiveOptimizer(lambda p:(p['x'],1-p['x']),{'x':(0.,1.)},n_objectives=2).optimize(5,verbose=False)
    assert len(result['pareto_front'])==5


def test_inverse_named_targets():
    pytest.importorskip('torch');pytest.importorskip('skopt')
    from fibernet.ml.inverse_design import BayesianInverseDesign
    class F:
        def predict(self,x):return np.c_[x[:,0],2*x[:,0]]
    b=BayesianInverseDesign(F(),{'x':(0.,1.)},property_names=['force','stiffness'])
    for target in [dict(force=.6,stiffness=1.2),dict(stiffness=1.2,force=.6)]:
        result=b.design(target,n_iter=5,n_initial=5,verbose=False)
        x=result['features']['x']
        assert result['error']==pytest.approx(((x-.6)/.6)**2+((2*x-1.2)/1.2)**2)
    with pytest.raises(ValueError):b.design({'other':1.,'force':1.},n_iter=3,n_initial=3,verbose=False)
    class Bad:
        def predict(self,x):raise RuntimeError('unconverged')
    with pytest.raises(RuntimeError,match='unconverged'):
        BayesianInverseDesign(Bad(),{'x':(0.,1.)}).design({'prop_0':1.},n_iter=3,n_initial=3,verbose=False)


def test_potential_discount_invariance():
    from fibernet.rl.reward_shaping import RewardWrapper,PotentialBasedShaping
    gamma=.9
    class E:
        def reset(self,**kw):self.t=0;return 0,{'p':5.}
        def step(self,a):
            self.t+=1
            return self.t, float(a) if self.t==2 else 0.,self.t==2,False,{'p':100. if self.t==2 else 9.*a}
    wrapper=RewardWrapper(E(),PotentialBasedShaping(lambda i:i['p'],gamma))
    for a in [1,2]:
        wrapper.reset()
        r0=wrapper.step(a)[1];r1=wrapper.step(a)[1]
        assert r0+gamma*r1==pytest.approx(gamma*a-5.)
    class One:
        def reset(self,**kw):return 0,{'p':0.}
        def step(self,a):return 1,a,True,False,{'p':10.}
    w=RewardWrapper(One(),PotentialBasedShaping(lambda i:i['p'],gamma))
    for a in [1.,2.]:
        w.reset();assert w.step(a)[1]==a


@pytest.mark.parametrize('loss_type',['tb','db'])
def test_gflownet_same_trajectory_and_terminal_gradient(loss_type):
    torch=pytest.importorskip('torch')
    from fibernet.ml.gflownet import FiberGFlowNet,GFlowNetTrainer
    def run(reward):
        torch.manual_seed(3)
        model=FiberGFlowNet(hidden=16,max_nodes=8,loss_type=loss_type)
        sampled=[]; scored=[]
        original=model.forward_trajectory
        def trace(*a,**kw):
            t=original(*a,**kw); sampled.append(t); return t
        model.forward_trajectory=trace
        def score(s):scored.append(s); return reward
        t=GFlowNetTrainer(model,score,lr=1e-3)
        # Recompute loss independently from actual sampled trajectories before optimizer.
        values=[]
        def capture():
            for tr in sampled:
                if loss_type=='tb':
                    values.append(float((model.log_Z+sum(tr['log_probs'])-np.log(reward)).square().detach()))
                else:
                    for i,lp in enumerate(tr['log_probs']):
                        f=model.flow_net(model.get_observation(tr['states'][i]))
                        right=model.flow_net(model.get_observation(tr['states'][i+1])) if i<len(tr['log_probs'])-1 else np.log(reward)
                        values.append(float((f+lp-right).square().detach()))
        old=t.optimizer.zero_grad
        def zero(*a,**kw):capture();return old(*a,**kw)
        t.optimizer.zero_grad=zero
        info=t.train_step(batch_size=4,max_steps=3)
        assert len(sampled)==len(scored)==4
        assert all(tr['final_state'] is v for tr,v in zip(sampled,scored))
        assert info['loss']==pytest.approx(np.mean(values),rel=1e-6)
        return info['loss'],torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    a,x=run(1.);b,y=run(10.)
    assert a!=b and not torch.equal(x,y)


def test_sweep_checkpoint_retry_and_identity(tmp_path):
    from fibernet.ml.optimization import StructureSweeper
    p=str(tmp_path/'sweep.json');calls=[]
    def f(params):
        calls.append(params['x'])
        if params['x']==2:raise ValueError('failed')
        return {'obj':params['x']}
    grid={'x':[1,2,3]}
    a=StructureSweeper(f,grid,p,checkpoint_id='physical-v1')
    a.run(verbose=False)
    calls.clear()
    def retry(params):calls.append(params['x']);return {'obj':params['x']}
    b=StructureSweeper(retry,grid,p,checkpoint_id='physical-v1')
    r=b.run(verbose=False)
    assert calls==[2] and len(r)==3 and len(b.failed_attempts)==1
    assert {v['x']:v['obj'] for v in r}=={1:1,2:2,3:3}
    for bad_grid,bad_id in [(grid,'physical-v2'),({'x':[3]},'physical-v1')]:
        with pytest.raises(ValueError): StructureSweeper(retry,bad_grid,p,checkpoint_id=bad_id)


def test_undirected_observation():
    from fibernet.ml.gflownet import StructureState,StructureAction
    p=[np.array([i,0.]) for i in range(3)]
    f=[np.zeros(5) for i in range(3)]
    a=StructureState(node_positions=p,node_features=f,max_nodes=3,edges=[(0,2)])
    b=StructureState(node_positions=p,node_features=f,max_nodes=3,edges=[(2,0)])
    c=StructureState(node_positions=p,node_features=f,max_nodes=3,edges=[(2,1)])
    np.testing.assert_array_equal(a.to_observation(max_nodes=3),b.to_observation(max_nodes=3))
    assert not np.array_equal(a.to_observation(max_nodes=3),c.to_observation(max_nodes=3))
    c.apply_action(StructureAction(1,source_idx=2,target_idx=0))
    assert (0,2) in c.edges
    with pytest.raises(ValueError):
        StructureState(node_positions=p,node_features=f,max_nodes=3,edges=[(0,9)]).to_observation(max_nodes=3)
    pytest.importorskip('torch')
    from fibernet.ml.gflownet import FiberGFlowNet
    with pytest.raises(ValueError):FiberGFlowNet(max_nodes=51)


def test_acquisition_index_strict():
    from fibernet.ml.physical_learning import ACQUISITION_PLUGINS, select_candidate
    name='synthetic-optimization'; p=np.arange(6.).reshape(3,2)
    try:
        for value in [-1,1.9,True,3]:
            ACQUISITION_PLUGINS[name]=lambda *a:value
            with pytest.raises(ValueError):
                select_candidate(p,p[:1],np.ones((1,3)),name,np.random.default_rng(1))
        for value in [0,np.int64(2)]:
            ACQUISITION_PLUGINS[name]=lambda *a:value
            assert select_candidate(p,p[:1],np.ones((1,3)),name,np.random.default_rng(1))==value
    finally:
        ACQUISITION_PLUGINS.pop(name,None)


def test_reward_log_and_reset():
    from fibernet.rl.reward_shaping import CompositeReward,SparseReward
    sparse=SparseReward([{'name':'done','condition':lambda i:i['done'],'reward':10.}])
    reward=CompositeReward({'x':sparse})
    with pytest.raises(ValueError):reward.breakdown({'done':True})
    for _ in range(2):
        reward.reset()
        assert reward({'done':True})==10.
        assert reward.breakdown()['total']==reward.breakdown()['total']==10.
        assert reward({'done':True})==-.01


def test_nsga2_replay():
    pytest.importorskip('pymoo')
    from fibernet.ml.optimization import NSGA2Optimizer
    seen=[]
    def f(x):
        seen.append(x.copy())
        return [np.sum(x**2),np.sum((x-1)**2)]
    r=NSGA2Optimizer(f,n_var=2,n_obj=2).optimize(pop_size=8,n_gen=3,verbose=False)
    assert len(seen)>8 and r['pareto_front']
    for v in r['pareto_front']:
        x=np.array(v['x'])
        np.testing.assert_allclose(v['objectives'],[np.sum(x*x),np.sum((x-1)**2)])


def test_actual_rl_budget_wrappers():
    gym=pytest.importorskip('gymnasium')
    pytest.importorskip('stable_baselines3')
    from fibernet.rl.algorithms import train_rl,get_algorithm_info
    from fibernet.rl.reward_shaping import RewardWrapper,PotentialBasedShaping
    from fibernet.rl.multi_objective_rl import ScalarizedMORL,ParetoFrontExplorer
    class Env(gym.Env):
        observation_space=gym.spaces.Box(-1,1,(1,),dtype=np.float32)
        action_space=gym.spaces.Discrete(2)
        def __init__(self):self.calls=0
        def reset(self,*,seed=None,options=None):
            super().reset(seed=seed);return np.zeros(1,dtype=np.float32),{'p':0.}
        def step(self,action):
            self.calls+=1
            return np.zeros(1,dtype=np.float32),float(action),True,False,{'a':float(action),'b':float(1-action),'p':0.}
    for budget in [7,8]:
        base=Env()
        env=RewardWrapper(base,PotentialBasedShaping(lambda info:info['p']))
        assert isinstance(env,gym.Wrapper)
        model,info=train_rl(env,algorithm='PPO',total_timesteps=budget,n_steps=4,batch_size=4,n_epochs=1,verbose=0)
        assert info['kwargs']['n_steps']==4 and model.num_timesteps==base.calls==8
    with pytest.raises(ValueError):train_rl(Env(),total_timesteps=-1)
    a=get_algorithm_info();old=a['default_kwargs']['ent_coef'];a['default_kwargs']['ent_coef']=10.
    assert get_algorithm_info()['default_kwargs']['ent_coef']==old
    created=[]
    def factory():
        env=Env();created.append(env);return env
    morl=ScalarizedMORL({'a':lambda i:i['a'],'b':lambda i:i['b']})
    results=morl.sweep_weights(factory,[[1,0],[0,1]],total_timesteps=8,n_eval_episodes=2,verbose=False)
    assert len(results)==2 and all('error' not in r for r in results)
    assert all(env.calls>2 for env in created)
    with pytest.raises(ValueError,match='no successful'):
        ParetoFrontExplorer({'a':lambda i:i['missing']},n_exploration_points=2).explore(factory,total_timesteps=8,verbose=False)
