"""Physical parallel intervals must not silently collapse in graph exchange."""
import numpy as np
import networkx as nx
import pytest
from fibernet import Fiber, FiberNetwork, Crosslink, Material, StructureGraph
from fibernet.graph.io import to_networkx, from_networkx, save_graph_json

def _pair():
    props=[(.1, 1000.),(.2, 2000.)]
    return FiberNetwork(
        fibers=[Fiber([[0.,0,0],[1.,0,0]],radius=r,
                      material=Material(youngs_modulus=e)) for r,e in props],
        crosslinks=[Crosslink(0,1,0,0,np.array([0.,0,0])),
                    Crosslink(0,1,1,1,np.array([1.,0,0]))])

@pytest.mark.parametrize('include_material',[True,False])
def test_parallel_intervals_kept_or_unrepresentable_export_rejected(tmp_path,include_material):
    original=_pair()
    reference=original.to_dict()
    g=to_networkx(original,include_material=include_material)
    assert type(g) is nx.MultiGraph
    assert g.number_of_nodes()==2 and g.number_of_edges()==2
    if include_material:
        assert sorted((d['radius'],d['youngs_modulus']) for *_,d in g.edges(data=True))==[(.1,1000.),(.2,2000.)]
        recovered=from_networkx(g)
        assert recovered.num_fibers==2
        assert sorted((f.radius,f.material.youngs_modulus) for f in recovered.fibers)==[(.1,1000.),(.2,2000.)]
    out=tmp_path/'simple.json'
    out.write_text('prior')
    with pytest.raises(ValueError,match='parallel'):
        save_graph_json(g,out)
    assert out.read_text()=='prior'
    assert original.to_dict()==reference

def test_native_parallel_ids_and_volume_preserved_in_lossless_exchange():
    g=StructureGraph(dimension=3)
    a=g.add_node([0,0,0]); b=g.add_node([1,0,0])
    e1=g.add_edge(a,b,radius=.1);e2=g.add_edge(b,a,radius=.2,allow_parallel=True)
    restored=StructureGraph.from_networkx_lossless(g.to_networkx_lossless())
    assert list(restored.edges)==[e1,e2]
    assert restored.to_dict()==g.to_dict()
    assert sum(np.pi*e.radius**2 for e in restored.edges.values())==pytest.approx(np.pi*.05)
