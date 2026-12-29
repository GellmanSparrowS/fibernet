"""Physical-value regressions for legacy structural handoffs and coordinates."""
import json
import numpy as np
import pytest
import fibernet as fn
from fibernet.core.copy_utils import copy_fiber, copy_material, copy_network
from fibernet.core.fiber import Fiber, CrossSection
from fibernet.core.network import FiberNetwork, Crosslink
from fibernet.graph.weld import merge_coincident_nodes
from fibernet.graph.io import save_graph_json, load_graph_json, from_networkx
from fibernet.gen.cell_rules import expand_graph
from fibernet.integrations.mdanalysis_integration import MDAnalysisBridge


def test_197_weld_identity_retains_physical_parallel_and_attributes():
    nx = pytest.importorskip('networkx')
    G = nx.MultiGraph(name='physical bars')
    G.add_node(2**54+1,pos=(0.,0.),tag={'a':[1]})
    G.add_node(2**54+3,pos=(1.,0.))
    G.add_edge(2**54+1,2**54+3,key=5,radius=.005,youngs_modulus=2e6,edge_id=2**55+1)
    G.add_edge(2**54+1,2**54+3,key=7,radius=.009,youngs_modulus=2e6,edge_id=2**55+3)
    H=merge_coincident_nodes(G,tolerance=0.)
    assert H.is_multigraph() and H.number_of_edges()==2 and H.graph==G.graph
    assert list(H.edges(keys=True,data=True))==list(G.edges(keys=True,data=True))
    before=from_networkx(G);after=from_networkx(H)
    def stiffness(net):
        return sum(f.material.youngs_modulus*f.cross_section_area/f.length for f in net.fibers)
    assert stiffness(before)==pytest.approx(stiffness(after))
    H.nodes[2**54+1]['tag']['a'].append(2)
    assert G.nodes[2**54+1]['tag']['a']==[1]


def test_197_active_weld_preserves_physical_edges_and_mapping():
    nx=pytest.importorskip('networkx')
    g=nx.Graph();g.add_nodes_from([(0,{'pos':(0.,0.)}),(1,{'pos':(.01,0.)}),(2,{'pos':(1.,0.)})])
    g.add_edge(0,2,radius=.02,edge_id=11)
    g.add_edge(1,2,radius=.04,edge_id=13)
    h=merge_coincident_nodes(g,.02)
    assert h.is_multigraph() and h.number_of_nodes()==h.number_of_edges()==2
    assert sorted(d['edge_id'] for _,_,d in h.edges(data=True))==[11,13]
    assert h.graph['fibernet_merge_map']=={0:0,1:0,2:2}
    g.add_edge(0,1,radius=.01)
    with pytest.raises(ValueError,match='collapse'):
        merge_coincident_nodes(g,.02)


def test_198_geometry_json_admission_preserves_existing_target(tmp_path):
    nx=pytest.importorskip('networkx')
    f=Fiber(centerline=np.array([[0.,0.,0.],[1.,0.,0.]]))
    net=FiberNetwork(fibers=[f])
    path=tmp_path/'graph.json';path.write_text('keep')
    with pytest.raises(ValueError,match='FiberNetwork'):
        save_graph_json(net,path)
    g=nx.MultiGraph();g.add_node(0,pos=[0,0]);g.add_node(1,pos=[1,0]);g.add_edges_from([(0,1),(0,1)])
    with pytest.raises(ValueError,match='parallel'):
        save_graph_json(g,path)
    assert path.read_text()=='keep'
    path.write_text(json.dumps({'nodes':[{'id':0,'pos':[0,0]},{'id':1,'pos':[1,0]}],
                                'links':[{'source':0,'target':1},{'source':1,'target':0}]}))
    with pytest.raises(ValueError,match='parallel'):
        load_graph_json(path)
    g=nx.Graph();g.add_node(0,pos=[0,0]);g.add_node(1,pos=[1,0]);g.add_edge(0,1)
    save_graph_json(g,path);assert load_graph_json(path).num_fibers==1


def test_240_copy_preserves_sections_ids_domain_and_shared_material():
    m=fn.Material(youngs_modulus=300.,extra={'nested':{'a':np.array([1.])}})
    f=Fiber(centerline=np.array([[0.,0.,0.],[1.,0.,0.]]),radius=.1,material=m,
            cross_section=CrossSection.RECTANGULAR,cross_section_params={'width':.4,'height':.2},
            fiber_id=5,segments=7)
    h=copy_fiber(f,new_id=9)
    assert h.fiber_id==9 and h.segments==7 and h.cross_section_area==pytest.approx(.08)
    h.material.youngs_modulus=999.;h.cross_section_params['width']=9.
    assert f.material.youngs_modulus==300. and f.cross_section_area==pytest.approx(.08)
    f2=copy_fiber(f,new_id=12);f2.material=m
    net=FiberNetwork(fibers=[f,f2],dimension=2,periodic=True,box_size=np.array([2.,3.,0.]),
                     metadata={'data':np.array([3.])})
    net.crosslinks.append(Crosslink(0,1,0.,0.,np.array([0.,0.,0.])))
    cp=copy_network(net)
    assert cp.periodic and cp.dimension==2 and [x.fiber_id for x in cp.fibers]==[5,12]
    assert cp.total_volume==pytest.approx(net.total_volume)
    assert cp.fibers[0].material is cp.fibers[1].material
    assert cp.fibers[0].material is not m
    cp.box_size[0]=9;cp.metadata['data'][0]=9;cp.fibers[0].material.extra['nested']['a'][0]=9
    assert net.box_size[0]==2 and net.metadata['data'][0]==3 and m.extra['nested']['a'][0]==1
    assert f.copy().segments==7 and m.copy() is not m and net.copy().periodic


@pytest.mark.parametrize('dim',[2,3])
def test_224_fit_degenerate_active_axis_units_preserves_stiffness(dim):
    values=[]
    for unit in (1.,1e3,1e6):
        p=np.array([[0.,0.,0.],[.01,0.,0.]])*unit
        g=fn.StructureGraph.from_numpy(p,[[0,1]],.0001*unit,dimension=dim,tolerance=1e-12*unit)
        target=np.array([.02,.01,.008][:dim])*unit
        q=fn.fit_unit_to_box(g,target)
        x=q.node_positions()/unit;r=q.edges[0].radius/unit
        values.append((x,r,1e9*np.pi*r*r/np.linalg.norm(x[1]-x[0])))
        assert np.linalg.norm(x[1]-x[0])==pytest.approx(.02)
    for x,r,k in values[1:]:
        np.testing.assert_allclose(x,values[0][0])
        assert r==pytest.approx(values[0][1]);assert k==pytest.approx(values[0][2])
    with pytest.raises(ValueError,match='padding'):
        fn.fit_unit_to_box(g,target,padding=min(target)/2)


def test_225_masked_transform_parameters_fail_before_geometry():
    g=fn.StructureGraph.from_numpy([[0.,0.,0.],[1.,0.,0.]],[[0,1]],.1,dimension=3)
    for hidden in (0.,4.):
        bad=np.ma.array([hidden,1.,1.],mask=[True,False,False])
        for call in (lambda:fn.translate(g,bad),lambda:fn.rotate(g,30,center=bad),
                     lambda:fn.rotate(g,30,axis=bad),lambda:fn.scale(g,bad),
                     lambda:fn.scale(g,2.,center=bad),lambda:fn.fit_unit_to_box(g,bad)):
            with pytest.raises(ValueError,match='masked'):
                call()
    clear=np.ma.array([2.,3.,4.],mask=False)
    np.testing.assert_array_equal(fn.scale(g,clear).node_positions(),fn.scale(g,[2.,3.,4.]).node_positions())


def test_256_cell_single_preserves_sparse_ids_parallel_and_mass():
    ids=[2**54+11,2**54+3,2**54+27]
    eids=[2**55+19,2**55+7,2**55+23]
    g=fn.StructureGraph.from_numpy([[.1,.2],[.4,.3],[.6,.8]],[[0,1],[0,1],[1,2]],[.03,.09,.02],
                                  node_ids=ids,edge_ids=eids,box_size=[1.,1.])
    g.edges[eids[0]].metadata['tag']={'a':[1]}
    q=expand_graph(g,1,1,'translate',1.,100)
    assert tuple(q.nodes)==tuple(g.nodes) and tuple(q.edges)==tuple(g.edges)
    assert [e.radius for e in q.edges.values()]==[.03,.09,.02]
    np.testing.assert_array_equal(q.node_positions(),g.node_positions())
    q.edges[eids[0]].metadata['tag']['a'].append(2);assert g.edges[eids[0]].metadata['tag']['a']==[1]
    twice=expand_graph(g,2,1,'mirror',1.,100)
    assert twice.num_edges==6 and sorted(e.radius for e in twice.edges.values())==[.02,.02,.03,.03,.09,.09]


def test_270_msd_integer_storage_no_overflow():
    # This pure numerical method needs no optional MDAnalysis runtime.
    f=np.array([[20,0,0]],dtype=np.uint8);b=np.zeros((1,3),dtype=np.uint8)
    bridge=object.__new__(MDAnalysisBridge)
    for traj in ([f,b],[b,f],[f.astype(float),b.astype(float)]):
        t,y=bridge.compute_msd(traj,dt=2.)
        np.testing.assert_array_equal(t,[2.]);np.testing.assert_allclose(y,[400.])
    with pytest.raises(ValueError):
        bridge.compute_msd([f,np.array([[2**53+1,0,0]],dtype=np.uint64)])
    with pytest.raises(ValueError):
        bridge.compute_msd([f,np.ma.array(b,mask=[[True,False,False]])])
