import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim._electrostatic_loads import electrostatic_loads

def case(scale,rev=False):
    g=StructureGraph(dimension=3,tolerance=1e-12/scale)
    for j in range(3):
        a,b=[g.add_node([i/scale,j*64e-6/scale,(75.+j*5+.2*i/.001)*1e-6/scale],merge=False) for i in (0,0.00033)]
        g.add_edge(a,b,radius=6e-6/scale)
    d=g.to_dict(); shift=2**53+87
    for k in d['nodes']:k['id']+=shift
    for k in d['edges']:
        k['id']+=shift;k['node_i']+=shift;k['node_j']+=shift
    d['next_node_id']+=shift; d['next_edge_id']+=shift
    if rev:
        d['nodes'].reverse();d['edges'].reverse()
    return StructureGraph.from_dict(d)

def test_graph_loads_and_existing_beam_entry():
    g=case(1); before=g.to_dict(); order=tuple(sorted(g.edges))
    q=dict(zip(order,[1.e-13,-1.1e-13,1.e-13]));f=dict(zip(order,[9,23,11]));S=(.0003,.0003,-8e-8)
    a=electrostatic_loads(g,q,f,length_unit='m',sheet=S)
    b=electrostatic_loads(case(1e-6,True),dict(reversed(list(q.items()))),f,length_unit='um',sheet=S)
    assert a.node_ids==b.node_ids and min(a.node_ids)>2**53 and len(set(a.node_ids))==6
    assert np.allclose(a.forces_N,b.forces_N,rtol=2e-12,atol=1e-22)
    assert abs(a.potential_J-b.potential_J)<1e-22
    assert np.linalg.norm(a.forces_N.sum(0)+a.collector_reaction_N)<1e-21
    assert g.to_dict()==before and not a.forces_N.flags.writeable
    node_idx={nid:k for k,nid in enumerate(a.node_ids)}
    coords=np.array([g.nodes[k].position for k in a.node_ids]);edges=np.array([(node_idx[g.edges[k].node_i],node_idx[g.edges[k].node_j]) for k in order])
    r=np.array([g.edges[k].radius for k in order])
    bm=BeamFrameFEM(18e6,.29)
    x=bm.solve_3d(edges.T,coords,r,forces=a.forces_N,fixed_nodes=edges[:,0].tolist(),damping=0)
    print('existing native beam outputs',sorted(x),'endpoint load norm nN',np.linalg.norm(a.forces_N)*1e9,'node IDs preserved',a.node_ids)
    assert x['K'].shape==(36,36)
    for charges,groups in [({float(order[0]):1e-14},{order[0]:0}),({True:1e-14},{True:0}),({order[0]:np.nan},{order[0]:0}),({order[0]+120:1e-9},{order[0]+120:0}),(q,{})]:
        try:electrostatic_loads(g,charges,groups,length_unit='m')
        except ValueError:pass
        else:raise AssertionError('invalid input accepted')
    assert np.count_nonzero(electrostatic_loads(g,{}, {},length_unit='m').forces_N)==0
    print('unit, high-ID, order, collector reaction, immutability and invalid data controls passed')
    from scipy.sparse.linalg import spsolve
    fixed=(6*edges[:,0,None]+np.arange(6)).ravel()
    free=np.setdiff1d(np.arange(6*len(coords)),fixed)
    p=np.pad(a.forces_N,[(0,0),(0,3)]).ravel()
    d=np.zeros_like(p);d[free]=spsolve(x['K'][free,:][:,free].tocsc(),p[free])
    assert np.max(abs(np.asarray(x['u']).ravel()-d))<1e-15
    one=electrostatic_loads(g,q,{k:123 for k in order},length_unit='m')
    assert not one.forces_N.any() and one.potential_J==0
    mod=g.to_dict();mod['nodes'][2]['position']=mod['nodes'][0]['position']
    mod['nodes'][3]['position']=mod['nodes'][1]['position']
    overlap=StructureGraph.from_dict(mod)
    try: electrostatic_loads(overlap,q,f,length_unit='m')
    except ValueError as err: assert 'overlap' in str(err)
    else: raise AssertionError('overlap should be rejected')
    print('verified displacement against independent sparse solve, parent grouping and overlap guard')


def test_near_and_far_batches_close_force_energy_without_clipping():
    from fibernet.sim._electrostatic_pairs import interactions
    import pytest

    edges=np.arange(4).reshape(2,2)
    for gap in (1e-3, .251, .35, 2.):
        x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,gap,0.],[1.,gap,0.]])
        r=np.full(2, .4*gap)
        q=np.ones(2)
        f,u,n,far=interactions(x,edges,q,r,[1,2],1.,batch=1)
        ref,energy,_,_=interactions(x,edges,q,r,[1,2],1.,reference=True)
        expect=2*(np.hypot(1.,gap)-gap)/gap
        assert n==1 and far==(gap>.3)
        assert np.isclose(f[2:,1].sum(),expect,rtol=2e-10)
        assert np.allclose(f,ref,rtol=2e-10,atol=2e-11)
        assert np.isclose(u,energy,rtol=2e-11)
        with pytest.raises(ValueError,match='overlap'):
            interactions(x,edges,q,np.full(2,.6*gap),[1,2],1.)


def test_finite_collector_distance_and_edge_force():
    from fibernet.sim._electrostatic_collector import EPS0, field_potential
    from fibernet.sim._electrostatic_collector import segment_rectangle_distance, sheet_line

    d=segment_rectangle_distance([1.5,0,.04],[1.5,.4,.04],[1.,1.])
    assert np.isclose(d,np.hypot(.5,.04))
    A=np.array([1.01e-3,.79e-3,1.1e-6]);B=np.array([1.39e-3,1.07e-3,2.2e-6])
    h=[1.2e-3,.9e-3]
    q,s=3e-12,-2e-7
    F,U=sheet_line(A,B,h,q,s,1.)
    point=np.array([0.,0.,3e-4])
    e,_=field_potential(point,h,s)
    a,b=h;z=point[-1]
    assert np.isclose(e[-1],s*np.arctan(a*b/(z*np.sqrt(a*a+b*b+z*z)))/(np.pi*EPS0))
    dr=np.array([0.,0.,1e-8])
    fd=(sheet_line(A-dr,B,h,q,s,1.)[1]-sheet_line(A+dr,B,h,q,s,1.)[1])/(2*dr[-1])
    assert np.isclose(fd,F[0,2],rtol=2e-6)


def test_identical_touching_geometry_in_meters_and_micrometers():
    def fixture(unit):
        fac=1. if unit=='um' else 1e-6
        g=StructureGraph(dimension=3,tolerance=1e-15)
        for y,r in ((0,1),(10,9)):
            a=g.add_node([0,y*fac,12*fac],merge=False)
            b=g.add_node([25*fac,y*fac,12*fac],merge=False)
            g.add_edge(a,b,radius=r*fac)
        return electrostatic_loads(g,{0:1e-13,1:-1e-13},{0:99,1:100},length_unit=unit)
    x=fixture('um')
    y=fixture('m')
    assert np.allclose(x.forces_N,y.forces_N,rtol=1e-12,atol=1e-21)


def test_rejects_extreme_scale_before_inverse_cube_overflow():
    from fibernet.sim._electrostatic_pairs import interactions
    import pytest
    x=np.array([[0.,0.,0.],[1e109,0.,0.],[0.,1e110,0.],[1e109,1e110,0.]])
    e=np.arange(4).reshape((2,2))
    with pytest.raises(ValueError,match='SI numerical range'):
        interactions(x,e,np.full(2,1e110),np.full(2,.01),[1,2],1.)


def test_extreme_unequal_near_pair_fails_with_work_bound_under_python_o():
    import subprocess
    import sys
    from textwrap import dedent

    code=dedent("""
        import numpy as np
        from fibernet.sim._electrostatic_pairs import interactions
        for L, ratio, offset in ((1.e-3,1.01e-9,-.00012),(1.,1.01e-12,-.0001)):
            x=np.array([[0.,0.,0.],[1.,0.,0.],
                        [offset,.001,0.],[offset+ratio,.001,0.]])*L
            e=np.array([[0,1],[2,3]])
            try:
                interactions(x,e,np.array([1e-12,-1e-12]),np.full(2,.4e-6),[1,2],8.98e9)
            except ValueError as exc:
                if 'segment lengths differ' not in str(exc):
                    raise
            else:
                raise RuntimeError('extreme near geometry unexpectedly accepted')
    """)
    subprocess.run([sys.executable,'-O','-c',code],check=True,timeout=12)
