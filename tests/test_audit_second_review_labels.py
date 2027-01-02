"""Native legacy result labels, actual spring grip replay and row admission."""
from pathlib import Path
import numpy as np
import pytest
import fibernet as fn
from fibernet.ml.active_learning import ActiveLearningLoop
from test_audit_risk018_grips import specimen,historical_orders,IDS

def test_old_native_fem_labels_are_filtered_after_roundtrip(tmp_path):
    fixtures=Path(__file__).parent/'fixtures'/'second_review_native_results'
    values=[]
    for name in ('old_linear','old_unverified'):
        result=fn.SimResult.load(fixtures/(name+'.json'))
        path=tmp_path/(name+'.json');result.save(path,detailed=True)
        values.append(fn.SimResult.load(path).to_dict())
    assert values[1]['solver_status']['equilibrium']=='unverified'
    al=ActiveLearningLoop(simulator=lambda x:values[int(x[0])],target_key='max_force')
    al.initialize(np.array([[0.],[1.]]),n_initial=2)
    assert al.y_labeled.tolist()==pytest.approx([37.69911204],rel=1e-8)
    assert 1 in al.failed_indices and 'unverified' in al.failed_indices[1]
    al=ActiveLearningLoop(simulator=lambda x:values[1],target_key='max_force')
    with pytest.raises(ValueError,match='no successful'):
        al.initialize(np.array([[0.]]),n_initial=1)
    al=ActiveLearningLoop(simulator=lambda x:{'max_force':1.,'solver_status':{'equilibrium':'unverified'}},target_key='max_force')
    al.initialize(np.array([[0.]]),n_initial=1)
    assert al.y_labeled.tolist()==[1.]

def test_actual_spring_ambiguous_and_explicit_grips_in_learning(tmp_path):
    pytest.importorskip('taichi')
    values=[]
    for i,order in enumerate(historical_orders()):
        g=specimen(order)
        with pytest.warns(UserWarning,match='Automatic spring grips split tied'):
            r=fn.simulate(g,backend='spring',stretch_ratio=1.01,num_steps=2300,num_threads=1,stiffness=80000.)
        assert r.metadata['stretch_protocol']['partial_boundary_ties']
        rows={nid:idx for idx,nid in enumerate(g.nodes)}
        d=fn.simulate(g,mode='dynamics',backend='spring',num_steps=2300,num_threads=1,stiffness=80000.,dt=1e-5,fixed_nodes=[rows[IDS[0]]],
                      displacement_schedule={rows[IDS[3]]:[(0,[0.,0.,0.]),(460,[.02,0.,0.])]})
        for label,result in [('auto',r),('explicit',d)]:
            path=tmp_path/f'{i}-{label}.json';result.save(path,detailed=True)
            values.append(fn.SimResult.load(path).to_dict())
    assert values[0]['max_force']==pytest.approx(640.634918135401,rel=1e-7)
    assert values[2]['max_force']==pytest.approx(800.,rel=1e-7)
    al=ActiveLearningLoop(simulator=lambda x:values[int(x[0])],target_key='max_force')
    al.initialize(np.arange(4).reshape(-1,1),n_initial=4)
    assert set(al.failed_indices)=={0,2}
    assert al.y_labeled.tolist()==pytest.approx([640.634918135401]*2,rel=1e-7)

@pytest.mark.parametrize('kind',['beam','spring'])
def test_differentiable_inputs_are_physical_rows(kind):
    t=pytest.importorskip('torch')
    from fibernet.ml import DifferentiableFEA, PhysicsOptimizer
    g=fn.StructureGraph.from_numpy([[0.,0.],[1.,0.],[2.,0.]],[[0,1],[1,2]],.01,node_ids=[0,10,30],dimension=2)
    m,x,e=DifferentiableFEA.from_structure_graph(g,element_type=kind)
    f=t.zeros_like(x);f[1,0]=1.;r=x.new_full((2,),.01)
    for fixed in (t.tensor([0,2],dtype=t.int32),t.tensor([0,2],dtype=t.int64)):
        for edges in (e,e.flip(0)):
            y=m(edges,x,r,f,fixed)
            assert y['compliance'].item()==pytest.approx(1.5915494309189535e-6,rel=1e-12)
    bad=[(e,r,t.tensor([0,30])),(e,r,t.tensor([0,-1])),(e,r,t.tensor([0.,2.])),
         (e,r,t.tensor([[0,2]])),(e.float(),r,t.tensor([0,2])),
         (t.tensor([[0,1],[1,30]]),r,t.tensor([0,2])),(e.T[:1],r,t.tensor([0,2])),
         (e,r[:1],t.tensor([0,2]))]
    for edges,radii,fixed in bad:
        with pytest.raises(ValueError):m(edges,x,radii,f,fixed)
        with pytest.raises(ValueError):PhysicsOptimizer(m).optimize(edges,x,radii,f,fixed,n_iterations=1,verbose=False)
