"""Independent checkpoint and reward audit counterexamples."""
import json
import numpy as np
import pytest
from fibernet.ml.optimization import StructureSweeper
from fibernet.rl.reward_shaping import CompositeReward


def test_float32_checkpoint_keeps_valid_pareto(tmp_path):
    path=tmp_path/'float32.json'
    grid={'x':[np.int64(1),np.int64(2)]}
    func=lambda p:{'mass':np.float32(p['x']),'flex':np.float32(3-p['x'])}
    sweep=StructureSweeper(func,grid,path,checkpoint_id='test')
    original=sweep.run(verbose=False)
    assert len(sweep.pareto_front(['mass','flex']).front())==2
    saved=json.loads(path.read_text())
    assert all(type(r['x']) is int and type(r['mass']) is float for r in saved['results'])
    restarted=StructureSweeper(lambda _:pytest.fail('completed point re-evaluated'),grid,path,checkpoint_id='test')
    assert restarted.run(verbose=False)==original
    assert len(restarted.pareto_front(['mass','flex']).front())==2


@pytest.mark.parametrize('invalid',[np.nan,np.inf,-np.inf,np.ma.masked,'2',[2],None])
def test_invalid_objective_is_retryable_and_strict_json(tmp_path,invalid):
    path=tmp_path/'retry.json'
    grid={'x':[1,2]}
    def f(p):return {'mass':invalid if p['x']==1 else np.float32(2)}
    sweep=StructureSweeper(f,grid,path,checkpoint_id='test')
    r=sweep.run(verbose=False)
    assert len(r)==2 and '_error' in r[0] and 'mass' not in r[0]
    assert 'NaN' not in path.read_text() and 'Infinity' not in path.read_text()
    calls=[]
    def good(p):
        calls.append(p)
        return {'mass':1.}
    restored=StructureSweeper(good,grid,path,checkpoint_id='test')
    result=restored.run(verbose=False)
    assert calls==[{'x':1}]
    assert {r['x']:r['mass'] for r in result}=={1:1.,2:2.}
    assert len(restored.failed_attempts)==1
    verified=StructureSweeper(good,grid,path,checkpoint_id='test')
    assert verified.run(verbose=False)==result and calls==[{'x':1}]


@pytest.mark.parametrize('tamper', ['wrong_key','unknown_param','missing_param','wrong_type','duplicate','nonfinite','string_metric','empty_metric','failure_metric'])
def test_checkpoint_fails_closed_on_invalid_records(tmp_path,tamper):
    path=tmp_path/'tampered.json'
    grid={'x':[1,2]}
    sweep=StructureSweeper(lambda p:{'mass':p['x']},grid,path,checkpoint_id='test')
    sweep.run(verbose=False)
    value=json.loads(path.read_text())
    record=value['results'][0]
    if tamper=='wrong_key':record['_key']='{"x": 2}'
    elif tamper=='unknown_param':record.update(x=5,_key='{"x": 5}')
    elif tamper=='missing_param':del record['x']
    elif tamper=='wrong_type':record.update(x=True,_key='{"x": true}')
    elif tamper=='duplicate':value['results'].append(dict(record))
    elif tamper=='nonfinite':record['mass']=float('nan')
    elif tamper=='string_metric':record['mass']='1'
    elif tamper=='empty_metric':del record['mass']
    elif tamper=='failure_metric':record['_error']='failed' # invalid success/failure mixture
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):StructureSweeper(None,grid,path,checkpoint_id='test')


def test_composite_reward_missing_is_not_favorable_and_log_is_invalidated():
    r=CompositeReward({'compliance':lambda info:-info['compliance']})
    assert r({'compliance':np.float32(1)})==-1
    assert r.breakdown()['total']==-1
    with pytest.raises(KeyError):r({})
    with pytest.raises(ValueError):r.breakdown()
    for invalid in [np.nan,np.inf,np.ma.masked]:
        with pytest.raises(ValueError):r({'compliance':invalid})
    assert r({'compliance':0.})==0
    assert r.breakdown()['total']==0
