import numpy as np
import pytest
from fibernet import StructureGraph
from fibernet.sim.fiber_strand import split_straight_spans


def example():
    g=StructureGraph(dimension=3,tolerance=1e-12)
    a,b,c=[g.add_node(x) for x in ((0.,0.,0.),(.02,0.,0.),(.02,.02,0.))]
    e=g.add_edge(a,b,radius=.00005)
    far=g.add_edge(b,c,radius=.00006)
    return g,e,far


def test_retains_material_length_and_unaffected_id():
    g,e,far=example()
    old_len=sum(np.linalg.norm(g.nodes[x.node_j].position-g.nodes[x.node_i].position) for x in g.edges.values())
    out,(seam,)=split_straight_spans(g,{e:.35})
    assert seam.parent_edge_id==e and far in out.edges and e not in out.edges
    assert e in g.edges and g.num_nodes==3 and out.num_nodes==5 and out.num_edges==3
    l,a,b,r=seam.stencil
    assert a!=b and np.array_equal(out.nodes[a].position,out.nodes[b].position)
    assert out.edges[seam.physical_edges[0]].node_j==a
    assert out.edges[seam.physical_edges[1]].node_i==b
    new_len=sum(np.linalg.norm(out.nodes[x.node_j].position-out.nodes[x.node_i].position) for x in out.edges.values())
    assert new_len==pytest.approx(old_len)
    assert all(out.edges[k].radius==g.edges[e].radius for k in seam.physical_edges)


def test_invalid_fraction_refused_without_edit():
    g,e,far=example()
    with pytest.raises(ValueError):
        split_straight_spans(g,{e:.5,far:0.})
    assert g.num_nodes==3 and g.num_edges==2


def test_copied_edge_keeps_even_reserved_metadata_without_aliasing():
    g,e,_=example()
    g.edges[e].metadata.update(radius=["a label, not the physical radius"])
    out,(site,)=split_straight_spans(g,{e:.5})
    a,b=(out.edges[k] for k in site.physical_edges)
    assert a.radius==b.radius==g.edges[e].radius
    a.metadata["radius"].append("only left")
    assert b.metadata["radius"]==g.edges[e].metadata["radius"]==["a label, not the physical radius"]
