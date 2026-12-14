"""Replay prescribed thermal contact on two crossed fibers.

Run from a source checkout: python -m examples.crossed_fiber_thermal_recontact
The graph represents conductive control volumes. Contact timing is prescribed;
this example does not solve motion, adhesion, or melting.
"""
import json

import numpy as np
from fibernet import StructureGraph
from fibernet.sim.transient_thermal import solve_transient_thermal


def _fixture():
    dim=np.arange(-4,4)+.5
    x=np.arange(-4,4)+.5
    z=np.arange(-8,8)+.5
    X,Y,Z=np.meshgrid(x,x,z,indexing='ij')
    center=np.sqrt(4.**2-2.**2)
    active=((Z>0)&(Y**2+(Z-center)**2<16))|((Z<0)&(X**2+(Z+center)**2<16))
    P=np.stack(np.nonzero(active),axis=1)
    positions=np.stack([X[active],Y[active],Z[active]],axis=1)
    ids=[2**54+97+13*i for i in range(len(P))]
    table={tuple(p):i for i,p in enumerate(P)}
    pairs=[];edges=[];gbase=[];touch=[]
    for i,p in enumerate(P):
     for diff in np.eye(3,dtype=int):
      j=table.get(tuple(p+diff))
      if j is None: continue
      between=positions[i,2]*positions[j,2]<0
      if between and any(abs(v)>=2 for v in positions[i,:2]):continue
      pairs.append((i,j));touch.append(between);gbase.append(1e-6*.2 if not between else 1e-12/(1e-5+1e-6/.2))
      edges.append({'id':2**54+791+17*len(edges),'node_i':ids[i],'node_j':ids[j]})
    assert sum(touch)==16
    graph=StructureGraph.from_dict({'dimension':3,'nodes':[{'id':i,'position':p.tolist()} for i,p in zip(ids,positions)],'edges':edges})
    cap = 1150 * 2000 * 1e-18
    low=positions[:,2]<0
    initial=np.where(low,314.15,338.15)
    lower_end, upper_end = np.asarray(pairs).T
    interface = np.asarray(touch)
    assert np.all(low[lower_end[interface]] & ~low[upper_end[interface]])
    left = interface & (positions[lower_end, 0] < 0)
    return graph, ids, [e["id"] for e in edges], cap, low, initial, np.asarray(gbase), left, interface & ~left


def run_example():
    graph, nodes, edges, capacity, lower, temperature, conductance, left, right = _fixture()
    original = temperature.copy()
    interface = left | right
    stages = []
    disconnected = np.zeros_like(interface)
    for label, duration, active in (("left_contact", 35e-6, left),
                                    ("separated", 30e-6, disconnected),
                                    ("right_contact", 35e-6, right)):
        enabled = np.where(interface & ~active, 0.0, conductance)
        result = solve_transient_thermal(
            graph, dict.fromkeys(nodes, capacity), dict(zip(edges, enabled)),
            dict(zip(nodes, temperature)), np.linspace(0.0, duration, 9),
            length_unit="um",
        )
        np.testing.assert_array_equal(result.node_ids, nodes)
        np.testing.assert_array_equal(result.edge_ids, edges)
        flows = result.edge_heat_rate_W
        np.testing.assert_array_equal(flows[:, interface & ~active], 0.0)
        # Interface edges are directed from the lower fiber to the upper fiber.
        from_upper = -(np.diff(result.times_s) @ flows[1:, :])
        updated = result.temperature_K[-1]
        received = capacity * np.sum(updated[lower] - temperature[lower])
        np.testing.assert_allclose(received, from_upper[interface].sum(), atol=2e-18, rtol=1e-9)
        np.testing.assert_allclose(np.sum(updated), np.sum(original), rtol=1e-11)
        stages.append(dict(stage=label, left_heat_J=float(from_upper[left].sum()),
                           right_heat_J=float(from_upper[right].sum())))
        temperature = updated
    return dict(nodes=len(nodes), contact_faces=int(interface.sum()), stages=stages)


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))

