"""Explicit periodic replication; no tolerance welding or inferred shifts."""
import numpy as np
import pytest
from fibernet import StructureGraph
from fibernet.core.material import Material
from fibernet.core.tiling import tile_periodic_3d
from fibernet.sim.homogenization import homogenize_periodic_truss

N=2**54+11; E=2**55+13
C=np.array([[1.,.2,.07],[-.13,1.1,.11],[.09,-.22,.84]])
def specimen():
    # Distinct but coincident nodes; reversed parallel edge and negative
    # multi-image edge must survive even when their endpoint positions coincide.
    g=StructureGraph.from_dict(dict(dimension=3,box_size=[2,2,2],metadata={'a':[1]},
       next_node_id=N+100,next_edge_id=E+101,
       nodes=[dict(id=N+i,position=x,boundary=[True,False,False,False,False,False],
                   metadata={'y':[i]}) for i,x in enumerate(([0,0,0],[.4,.2,.1],[0,0,0]))],
       edges=[dict(id=E+i,node_i=N+a,node_j=N+b,radius=.01,segments=7,
                   material=Material(youngs_modulus=2e8+i,poissons_ratio=.31).to_dict(),
                   metadata={'z':[i]}) for i,(a,b) in enumerate(((0,1),(1,0),(1,2)))]))
    return g,{E:(-3,2,0),E+1:(3,-2,0)}
def test_exact_replication_and_copy_properties():
    g,sh=specimen()
    y=tile_periodic_3d(g,C,sh,(2,3,1))
    assert (len(y.graph.nodes),len(y.graph.edges))==(18,18)
    assert y.graph.box_size is None
    assert y.node_id_by_copy[(0,0,0),N]==N and y.edge_id_by_copy[(0,0,0),E]==E
    assert y.node_id_by_copy[(0,1,0),N]==N+100
    assert y.edge_id_by_copy[(0,1,0),E]==E+101
    assert y.image_shift[E]==(-2,0,0)
    for (idx,k),eid in y.edge_id_by_copy.items():
        prior=g.edges[k];e=y.graph.edges[eid]
        d=g.nodes[prior.node_j].position-g.nodes[prior.node_i].position+C@sh.get(k,(0,0,0))
        got=y.graph.nodes[e.node_j].position-y.graph.nodes[e.node_i].position+y.cell@y.image_shift[eid]
        np.testing.assert_allclose(got,d,atol=2e-15)
        assert e.segments==prior.segments and e.material.to_dict()==prior.material.to_dict()
    assert np.array_equal(y.graph.nodes[N].position,y.graph.nodes[N+2].position)
    y.graph.nodes[N].metadata['y'][0]=100
    y.graph.edges[E].metadata['z'][0]=99
    y.graph.metadata['a'].append(2)
    assert y.graph.nodes[N].boundary==g.nodes[N].boundary
    assert g.nodes[N].metadata['y']==[0] and g.edges[E].metadata['z']==[0] and g.metadata=={'a':[1]}
    assert y.graph.nodes[N+100].metadata['y']==[0] and y.graph.edges[E+101].metadata['z']==[0]
    with pytest.raises(ValueError):
        y.cell.setflags(write=True)

@pytest.mark.parametrize('repeats',[(0,1,1),(2.,1,1),(True,1,1),(3,3,50000),[np.timedelta64(1,'D'),1,1]])
def test_bad_repeat(repeats):
    g,sh=specimen()
    with pytest.raises(ValueError):tile_periodic_3d(g,C,sh,repeats)

@pytest.mark.parametrize('cell',[np.eye(3,dtype=bool),np.diag([1,1,-1.]),np.zeros((3,3)),
                                  np.ma.array(np.eye(3)),['1',1,1], [1,0,1]])
def test_bad_cell(cell):
    g,sh=specimen()
    with pytest.raises(ValueError):tile_periodic_3d(g,cell,sh,1)

@pytest.mark.parametrize('sh',[{E-1:(0,0,0)},{float(E):(0,0,0)},{E:(0.,0,0)},{E:(True,0,0)},
                                {E:(2**31,0,0)},{E:(np.timedelta64(1,'D'),0,0)}])
def test_bad_shifts(sh):
    g,_=specimen()
    with pytest.raises(ValueError):tile_periodic_3d(g,C,sh,1)

def test_reject_curves_and_allocator_overflow():
    g,sh=specimen()
    g.edges[E].internal_points=np.array([[.1,.2,.1]])
    with pytest.raises(ValueError,match='straight'):tile_periodic_3d(g,C,sh,1)
    g.edges[E].internal_points=None
    d=g.to_dict();d['next_node_id']=2**63-1
    with pytest.raises(ValueError,match='allocator'):
        tile_periodic_3d(StructureGraph.from_dict(d),C,sh,(2,1,1))

@pytest.mark.parametrize('repeat',[(2,1,1),(1,2,1),(1,1,2)])
def test_periodic_truss_preserves_stiffness_and_energy_density(repeat):
    # Six independent winding directions in a synthetic connected graph.
    # Two directed half-edges form each physically lifted rod.
    directions=np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1],[0,1,1]])
    nodes=[dict(id=N,position=[0.,0.,0.])]
    edges=[];shifts={};EA={}
    for i,d in enumerate(directions):
        v=N+i+1
        nodes.append(dict(id=v,position=(.5*d).tolist()))
        for j,(a,b,shift) in enumerate(((N,v,(0,0,0)),(v,N,tuple(map(int,d))))):
            k=E+2*i+j;edges.append(dict(id=k,node_i=a,node_j=b,radius=.01))
            shifts[k]=shift;EA[k]=1.+.13*i+.07*j
    g=StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=edges))
    y=tile_periodic_3d(g,[1,1,1],shifts,repeat)
    copied={new:EA[k] for (idx,k),new in y.edge_id_by_copy.items()}
    a=homogenize_periodic_truss(g,[1,1,1],EA,shifts,length_unit='mm')
    b=homogenize_periodic_truss(y.graph,list(repeat),copied,y.image_shift,length_unit='mm')
    np.testing.assert_allclose(b.stiffness,a.stiffness,rtol=1e-10,atol=1e-5)
    np.testing.assert_allclose(b.affine_stiffness,a.affine_stiffness,rtol=1e-10,atol=1e-5)
    z=np.array([.003,-.002,.0007,.002,.001,-.003])
    np.testing.assert_allclose(z@b.stiffness@z,z@a.stiffness@z,rtol=5e-11)


def test_orthogonal_vector_lattice_identity():
    g,sh=specimen()
    lengths=[1.,2.,3.]
    y=tile_periodic_3d(g,lengths,sh,1)
    np.testing.assert_array_equal(y.cell,np.diag(lengths))
    assert y.graph.to_dict()==dict(g.to_dict(),box_size=None)
    assert set(y.node_id_by_copy.values())==set(g.nodes)
    assert set(y.edge_id_by_copy.values())==set(g.edges)


def test_translation_must_survive_even_without_edges():
    g=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=N,position=[1e20,0,0])],edges=[]))
    with pytest.raises(ValueError,match="translation"):
        tile_periodic_3d(g,[1,1,1],{},(2,1,1))
    g=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=N,position=[1e20,0,0]),dict(id=N+1,position=[1e20,.4,0])],
       edges=[dict(id=E,node_i=N,node_j=N+1,radius=.01)]))
    with pytest.raises(ValueError,match="translation"):
        tile_periodic_3d(g,[1,1,1],{},(2,1,1))
    g=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=N,position=[0,0,0])],edges=[]))
    with pytest.raises(ValueError):
        tile_periodic_3d(g,[2**53+1,1,1],{},(2,1,1))
