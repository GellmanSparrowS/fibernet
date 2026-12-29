"""Regressions for local arc precision and runtime material provenance."""
import numpy as np
import pytest
import fibernet as fn

@pytest.mark.parametrize('prefix',[1e3,1e12,1e200])
@pytest.mark.parametrize('order',[(0,1),(1,0)])
def test_local_crosslink_arc_after_large_prefix(prefix,order):
    pytest.importorskip('networkx')
    from fibernet.integrations.networkx_integration import NetworkXBridge
    points=np.array([[0.,0,0],[prefix,0,0],[prefix,1e-5,0]])
    main=fn.Fiber(centerline=points,radius=.1)
    other=[fn.Fiber.straight(pt,pt+[0,0,1],radius=.1) for pt in points[1:]]
    links=[fn.Crosslink(0,i+1,p,0.,points[i+1].copy()) for i,p in enumerate((.5,1.))]
    graph=NetworkXBridge(fn.FiberNetwork(fibers=[main]+other,crosslinks=[links[i] for i in order])).to_networkx('crosslink')
    assert graph.number_of_edges()==1
    assert next(iter(graph.edges(data=True)))[2]['length']==pytest.approx(1e-5,rel=1e-15)
