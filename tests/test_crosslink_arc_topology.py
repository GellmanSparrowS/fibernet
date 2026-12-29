import numpy as np
import pytest
import fibernet as fn

def test_declared_junction_arc_lengths_invariant_to_record_order_and_resampling():
    pytest.importorskip('networkx')
    from fibernet.integrations.networkx_integration import NetworkXBridge,analyze_network_topology
    def run(samples,params,order):
        main=fn.Fiber(centerline=np.column_stack([samples,np.zeros(len(samples)),np.zeros(len(samples))]),radius=.01)
        fibers=[main]+[fn.Fiber.straight([x,0,0],[x,1,0],radius=.01,segments=1) for x in [1.,4.,7.]]
        specs=[(1,params[0],1.),(2,params[1],4.),(3,params[2],7.)]
        links=[fn.Crosslink(0,specs[i][0],specs[i][1],0.,np.array([specs[i][2],0,0])) for i in order]
        network=fn.FiberNetwork(fibers=fibers,crosslinks=links)
        g=NetworkXBridge(network).to_networkx('crosslink')
        actual=sorted((sorted([g.nodes[u]['position'][0],g.nodes[v]['position'][0]]),d['length']) for u,v,d in g.edges(data=True))
        assert actual==[([1.,4.],3.),([4.,7.],3.)]
        analysis=analyze_network_topology(network)
        assert analysis.num_components==1 and analysis.connection_method=='declared_crosslinks'
    for order in ([0,1,2],[0,2,1],[2,1,0]):
        run([0.,1.,4.,10.],[1/3,2/3,2.5/3],order)
        run([0.,1.,2.,4.,7.,10.],[1/5,3/5,4/5],order)

def test_parallel_explicit_arcs_and_proxy_labels():
    pytest.importorskip('networkx')
    from fibernet.integrations.networkx_integration import NetworkXBridge,analyze_network_topology
    fibers=[fn.Fiber.straight([0,0,0],[10,0,0],radius=.1)]
    fibers.append(fn.Fiber(centerline=np.array([[0.,0,0],[5.,1.,0],[10.,0,0]]),radius=.1))
    links=[fn.Crosslink(0,1,0.,0.,np.array([0.,0,0])),fn.Crosslink(0,1,1.,1.,np.array([10.,0,0]))]
    net=fn.FiberNetwork(fibers=fibers,crosslinks=links)
    bridge=NetworkXBridge(net);g=bridge.to_networkx('crosslink')
    assert g.is_multigraph() and g.number_of_edges()==2
    np.testing.assert_allclose(sorted(d['length'] for _,_,d in g.edges(data=True)),[10,2*np.hypot(5,1)])
    result=bridge.analyze(g);assert result.num_components==1 and result.num_edges==2 and result.density==1.
    proxy=analyze_network_topology(fn.FiberNetwork(fibers=fibers))
    assert proxy.connection_method=='sampled_point_proximity' and proxy.connection_threshold=='2*(radius_i+radius_j)'
