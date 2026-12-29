"""Packed linear periodic frame assembly preserves the common physical model."""
import numpy as np
import pytest
from fibernet.sim.fracture._beam import _circular_end_stiffness_batch,circular_properties,element_stiffness
from fibernet.sim._periodic_storage import _PackedPeriodicMembers

@pytest.mark.parametrize('model',['timoshenko','euler_bernoulli'])
def test_batch_j_end_matches_scalar_element_for_varied_geometry(model):
    rng=np.random.default_rng(1894);n=1000
    axis=rng.normal(size=(n,3));axis/=np.linalg.norm(axis,axis=1)[:,None]
    axis[:6]=np.r_[np.eye(3),-np.eye(3)]
    lengths=10.**rng.uniform(-5.,-2.,n);d=axis*lengths[:,None]
    radius=lengths*10.**rng.uniform(-2.6,-1.1,n);E=10.**rng.uniform(4.,8.,n);nu=rng.uniform(-.3,.45,n)
    material=[circular_properties(float(r),float(e),float(v)) for r,e,v in zip(radius,E,nu)]
    props=np.array([[m[k] for k in ('E','G','A','Iy','Iz','J')] for m in material])
    b=_circular_end_stiffness_batch(d,props,model=model)
    for k,(x,m) in enumerate(zip(d,material)):
        a=element_stiffness(np.zeros(3),x,m,model=model,kappa=.9)[6:,6:]
        # Compare components in a diagonal-normalized stiffness basis;
        # large translation entries must not hide bending/torsion differences.
        norm=np.sqrt(np.diag(a));q=(b[k]-a)/norm[:,None]/norm[None,:]
        assert np.linalg.norm(q)<2e-12


def test_packed_order_parallel_orientation_and_huge_ids():
    ids=(2**120+1,2**120+20,2**120+50);rows={x:i for i,x in enumerate(ids)}
    keys=(2**130+1,2**130+20,2**130+50,2**130+100)
    shifts={keys[0]:(1,0,0),keys[1]:(0,-1,0),keys[3]:(0,0,1)}
    members=[(ids[0],ids[1]),(ids[1],ids[0]),(ids[2],ids[2]),(ids[0],ids[1])]
    packed=_PackedPeriodicMembers(len(members),ids,rows,shifts);adj={k:[] for k in ids}
    for pair,key in zip(members,keys):
        i,j=pair;d=np.array([.01,.001,.0002]);s=shifts.get(key,(0,0,0));props=circular_properties(.0001,1e6,.3)
        packed.append((i,j,d,props,key),np.linalg.norm(d));adj[i].append((j,s));adj[j].append((i,tuple(-v for v in s)))
    got=packed.seal()
    assert tuple(packed.keys)==keys
    assert all(list(got[k])==adj[k] for k in ids)
    assert list(packed[2][:2])==[ids[2],ids[2]]
    assert not packed.keys.flags.writeable


def test_actual_packed_amg_preserves_parallel_welded_cell_and_stable_ids():
    pytest.importorskip('pyamg')
    from unittest.mock import patch
    from fibernet import StructureGraph,Material
    from fibernet.sim import _periodic_frame as frame
    n=4;rng=np.random.default_rng(658)
    x=np.indices((n,n,n)).reshape(3,-1).T;points=(x+rng.uniform(-.05,.05,x.shape))*.001
    index=np.arange(len(x)).reshape((n,)*3)
    dirs=np.array([(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1)])
    a=np.tile(np.arange(len(x)),len(dirs));q=np.concatenate([x+d for d in dirs]);b=index[tuple((q%n).T)];lift=q//n
    # Add physically independent parallel rods and a lifted reversed copy.
    a=np.r_[a,a[:20],b[20:40]];b=np.r_[b,b[:20],a[20:40]];lift=np.r_[lift,lift[:20],-lift[20:40]]
    cell=np.eye(3)*n*.001;length=np.linalg.norm(points[b]+lift@cell.T-points[a],axis=1)
    radius=.03*length;ni=[2**130+3*int(i) for i in rng.permutation(len(points))];ei=[2**140+5*int(i) for i in rng.permutation(len(a))]
    graph=StructureGraph.from_numpy(points,np.c_[a,b],radius,dimension=3,node_ids=ni,edge_ids=ei)
    material={k:Material(youngs_modulus=(1+i%3)*1e7,poissons_ratio=.3) for i,k in enumerate(ei)}
    shifts={k:tuple(map(int,s)) for k,s in zip(ei,lift)}
    kw=dict(length_unit='m',material_override=material,beam_model='timoshenko',solver='amg-cg')
    reference=frame.homogenize_periodic_frame(graph,cell,shifts,**kw)
    with patch.object(frame,'_PACKED_LINEAR_MIN_EDGES',1):
        packed=frame.homogenize_periodic_frame(graph,cell,shifts,**kw)
    for key in ('stiffness','affine_stiffness','stress_stiffness','translation_fluctuation_m','rotation_fluctuation_rad'):
        a=getattr(reference,key);b=getattr(packed,key)
        assert np.linalg.norm(a-b)<=2e-9*max(np.linalg.norm(a),1e-20)
    assert packed.fluctuation_node_ids==reference.fluctuation_node_ids==tuple(sorted(ni))
    assert max(packed.dual_equilibrium_force_relative,packed.dual_equilibrium_moment_relative,packed.dual_energy_gap_relative)<2e-9
