"""Actual generator slots, historical policy replay, and complete-mode mechanics."""
import numpy as np
import pytest


def _deps():
    pytest.importorskip("gymnasium")
    pytest.importorskip("taichi")


def _config(unit="honeycomb", **extra):
    return dict(unit=unit,box=(4.,4.),grid=(1,1),n_pts_per_side=1,
                num_steps=3,target_stretch=1.1,stiffness=10.,**extra)


def _same_graph(a,b):
    np.testing.assert_array_equal(a.node_positions(),b.node_positions())
    np.testing.assert_array_equal(a.edge_array(),b.edge_array())


@pytest.mark.parametrize("unit,expected",[
    ("square",4),("triangle",5),("hexagon",6),("honeycomb",6),
    ("reentrant",8),("chiral",16),("star",8),
    ("cross",12),("missing_rib",5),("diamond",4),
])
def test_all_fixed_primitive_slots_actually_move_geometry(unit,expected):
    _deps()
    from fibernet.gen.pattern import pattern_2d,_unit_displacement_count
    from fibernet.rl.env import FiberStructureEnv
    from fibernet.rl.parametric import ParametricStructureEnv
    kw=dict(unit=unit,box=(4.,4.),grid=(1,1),n_pts_per_side=1,seed=0)
    assert _unit_displacement_count(unit,box=kw["box"],seed=0)==expected
    for cls in [FiberStructureEnv,ParametricStructureEnv]:
        assert cls(**_config(unit),action_layout="complete").n_actions==2*expected
    zeros=[(0.,0.)]*expected
    baseline=pattern_2d(**kw,point_displacements=zeros)
    old=baseline.node_positions()
    for slot in range(expected):
        displacement=zeros.copy()
        displacement[slot]=(.017,.023)
        new=pattern_2d(**kw,point_displacements=displacement)
        assert old.shape!=new.node_positions().shape or not np.array_equal(old,new.node_positions()), (unit,slot)



def test_historical_kagome_slots_require_explicit_geometry_opt_in():
    _deps()
    from fibernet.gen.pattern import pattern_2d, _unit_displacement_count
    from fibernet.rl.env import FiberStructureEnv
    from fibernet.rl.parametric import ParametricStructureEnv
    kw=dict(unit="kagome",box=(4.,4.),grid=(1,1),n_pts_per_side=1,seed=0)
    with pytest.raises(ValueError, match="unverified historical geometry"):
        pattern_2d(**kw)
    for cls in (FiberStructureEnv, ParametricStructureEnv):
        env=cls(**_config("kagome"),action_layout="complete")
        if hasattr(env,"reset"):
            env.reset(seed=0)
        with pytest.raises(ValueError, match="unverified historical geometry"):
            env.step(np.zeros(env.n_actions))
        assert env.engine is None
    # Preserve all original geometric slot controls through the explicitly
    # labelled historical route, not a standard Kagome physical claim.
    expected=_unit_displacement_count("kagome",box=kw["box"],seed=0)
    assert expected==12
    zeros=[(0.,0.)]*expected
    baseline=pattern_2d(**kw,point_displacements=zeros,legacy_geometry=True)
    assert baseline.metadata["legacy_geometry"] is True
    old=baseline.node_positions()
    for slot in range(expected):
        displacement=zeros.copy();displacement[slot]=(.017,.023)
        new=pattern_2d(**kw,point_displacements=displacement,legacy_geometry=True)
        assert old.shape!=new.node_positions().shape or not np.array_equal(old,new.node_positions())

def test_honeycomb_complete_last_two_and_legacy_replay():
    _deps()
    from fibernet.gen.pattern import pattern_2d
    from fibernet.rl.env import FiberStructureEnv
    from fibernet.rl.parametric import ParametricStructureEnv
    base=FiberStructureEnv(**_config())
    full=FiberStructureEnv(**_config(),action_layout="complete")
    assert base.n_actions==8 and full.n_actions==12
    base.reset(seed=7)
    x=np.zeros(8,dtype=np.float32)
    with pytest.warns(UserWarning,match="Legacy displacement policy"):
        _,r0,_,_,i0=base.step(x)
    assert i0["action_layout"]["fixed_zero_tail_pairs"]==2
    assert i0["action_layout"]["generator_pairs"]==6
    assert i0["applied_displacements"]==[(0.,0.)]*6
    full.reset(seed=7)
    _,r1,_,_,i1=full.step(np.r_[x,[0.,0.,0.,0.]])
    _same_graph(i0["graph"],i1["graph"])
    assert r0==r1
    changed=np.r_[x,[.1,.1,.1,.1]].astype(np.float32)
    _,r2,_,_,i2=full.step(changed)
    assert i2["action_layout"]["fixed_zero_tail_pairs"]==0
    assert i2["action_layout"]["seed"]==0
    replay=pattern_2d(unit='honeycomb',box=(4.,4.),grid=(1,1),n_pts_per_side=1,
                      seed=i2["action_layout"]["seed"],point_displacements=i2["applied_displacements"])
    _same_graph(replay,i2["graph"])
    assert r2!=r1
    p=ParametricStructureEnv(**_config(),action_layout="complete")
    graph,sim,r,info=p.step(changed)
    _same_graph(graph,replay)
    assert sim.max_force==i2["max_force"]
    assert r==-i2["max_force"]


def test_star_counts_and_legacy_unused_tail():
    _deps()
    from fibernet.rl.env import FiberStructureEnv
    # The historic star policy has eight sides regardless of n_arms.
    kw=_config("star",unit_kwargs={"unit_kwargs":{"n_arms":3}})
    old=FiberStructureEnv(**kw)
    new=FiberStructureEnv(**kw,action_layout="complete")
    assert old.n_actions==16 and new.n_actions==12
    old.reset(seed=5); new.reset(seed=5)
    with pytest.warns(UserWarning,match="Legacy displacement policy"):
        _,_,_,_,a=old.step(np.r_[np.zeros(12),[.1,.1,.1,.1]])
    _,_,_,_,b=new.step(np.zeros(12))
    assert a["action_layout"]["unused_action_tail_pairs"]==2
    _same_graph(a["graph"],b["graph"])


def test_complete_seeded_voronoi_reproducible():
    _deps()
    from fibernet.rl.env import FiberStructureEnv
    from fibernet.gen.pattern import _unit_displacement_count,pattern_2d
    opts={"unit_kwargs":{"n_seeds":5,"seed":42}}
    env=FiberStructureEnv(**_config('voronoi',unit_kwargs=opts),action_layout='complete')
    count=_unit_displacement_count("voronoi",box=(4.,4.),unit_kwargs=opts["unit_kwargs"],seed=42)
    assert env.n_actions==count*2
    records=[]
    for reset_seed in [1,1234]:
        env.reset(seed=reset_seed)
        _,_,_,_,info=env.step(np.zeros(env.n_actions))
        records.append(info)
        assert info["action_layout"]["seed"]==42
        assert info["action_layout"]["generator_pairs"]==count
    _same_graph(records[0]["graph"],records[1]["graph"])
    replay=pattern_2d(unit='voronoi',box=(4.,4.),grid=(1,1),n_pts_per_side=1,
                      seed=42,unit_kwargs=opts["unit_kwargs"],
                      point_displacements=records[0]["applied_displacements"])
    _same_graph(replay,records[0]["graph"])


def test_complete_failure_and_legacy_reward_contract():
    _deps()
    from fibernet.rl.env import FiberStructureEnv
    # Actual physical kernel yields force much larger than old failure penalty.
    kw=_config(); kw["stiffness"]=1e9
    valid=FiberStructureEnv(**kw)
    valid.reset(seed=1)
    with pytest.warns(UserWarning,match="Legacy displacement policy"):
        _,rv,_,_,iv=valid.step(np.zeros(valid.n_actions))
    assert rv < -10 and "error" not in iv
    kw["stiffness"]=np.nan
    old=FiberStructureEnv(**kw)
    old.reset(seed=1)
    with pytest.warns(UserWarning,match="Legacy displacement policy"):
        _,rf,_,_,info=old.step(np.zeros(old.n_actions))
    assert rf==-10. and "error" in info
    new=FiberStructureEnv(**kw,action_layout="complete")
    new.reset(seed=1)
    with pytest.raises(ValueError):
        new.step(np.zeros(new.n_actions))


def test_complete_action_validation_and_custom_scope():
    _deps()
    from fibernet.rl.env import FiberStructureEnv
    from fibernet.gen.pattern import _UNIT_FACTORIES
    env=FiberStructureEnv(**_config(),action_layout="complete")
    env.reset(seed=1)
    for action in [np.zeros(8),np.full(12,np.nan),np.ma.array(np.zeros(12),mask=True)]:
        with pytest.raises(ValueError):
            env.step(action)
    assert env.engine is None
    factory=_UNIT_FACTORIES["honeycomb"]
    try:
        _UNIT_FACTORIES["honeycomb"]=lambda **kw:factory(**kw)
        with pytest.raises(ValueError,match="custom unit"):
            FiberStructureEnv(**_config(),action_layout="complete")
    finally:
        _UNIT_FACTORIES["honeycomb"]=factory


def test_actual_short_sb3_complete_control():
    _deps()
    pytest.importorskip("stable_baselines3")
    gym=pytest.importorskip("gymnasium")
    from fibernet.rl.env import FiberStructureEnv
    from fibernet.rl.algorithms import train_rl
    class Counted(FiberStructureEnv):
        def __init__(self,**kw):super().__init__(**kw);self.steps=[]
        def step(self,action):
            out=super().step(action)
            self.steps.append(out[-1])
            return out
    env=Counted(**_config(),action_layout="complete")
    model,info=train_rl(env,total_timesteps=4,n_steps=2,batch_size=2,n_epochs=1,verbose=0,seed=42)
    assert isinstance(env,gym.Env) and model.action_space.shape==(12,)
    assert model.num_timesteps==4 and len(env.steps)==4
    assert all(i["action_layout"]["generator_pairs"]==6 and "error" not in i for i in env.steps)
