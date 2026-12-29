import json
import numpy as np
import pytest
import fibernet as fn
from fibernet.graph.io import load_graph_json
from fibernet.gen.cell_rules import expand_graph

def native(multi, field):
    a,b=2**54+3,2**54+27
    return {'directed':False,'multigraph':multi,'graph':{},
            'nodes':[{'id':a,'pos':[0,0]},{'id':b,'pos':[1,0]}],
            field:[{'source':a,'target':b,'key':7,'radius':.02,'youngs_modulus':2e6},
                   {'source':b,'target':a,'key':7,'radius':.04,'youngs_modulus':3e6}]}

@pytest.mark.parametrize('field',['links','edges'])
def test_native_node_link_duplicate_records_rejected(tmp_path,field):
    path=tmp_path/'g.json'
    for multi in (False,True):
        record=native(multi,field);path.write_text(json.dumps(record))
        before=path.read_bytes()
        with pytest.raises(ValueError,match='parallel'):load_graph_json(path)
        assert path.read_bytes()==before
    record=native(True,field);record[field][1]['key']=9
    path.write_text(json.dumps(record));network=load_graph_json(path)
    assert network.num_fibers==2
    assert sum(f.material.youngs_modulus*f.cross_section_area/f.length for f in network.fibers)==pytest.approx(np.pi*(2e6*.02**2+3e6*.04**2))
    # Missing keys receive implicit integer keys, but explicit reuse of that
    # integer cannot replace the previous physical rod.
    record[field][0].pop('key');record[field][1]['key']=0
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='duplicate'):load_graph_json(path)
    record[field][1].pop('key');path.write_text(json.dumps(record))
    assert load_graph_json(path).num_fibers==2

@pytest.mark.parametrize('field',['links','edges'])
def test_native_node_link_duplicate_nodes_and_missing_endpoint(tmp_path,field):
    p=tmp_path/'g.json'
    record=native(True,field);record[field][1]['key']=9
    record['nodes'][1]['id']=record['nodes'][0]['id']
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='duplicate node'):load_graph_json(p)
    record=native(True,field);record[field][1]['target']=2**54+111
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='missing node'):load_graph_json(p)
    # Reverse directions are distinct in directed source graphs, even with
    # the same key, and become two undirected physical fibers in projection.
    record=native(True,field);record['directed']=True
    p.write_text(json.dumps(record));assert load_graph_json(p).num_fibers==2

def volume(g):
    total=0.
    for e in g.edges.values():
        pts=[g.nodes[e.node_i].position]
        if e.internal_points is not None:pts.extend(e.internal_points)
        pts.append(g.nodes[e.node_j].position)
        total+=np.pi*e.radius**2*np.linalg.norm(np.diff(np.array(pts),axis=0),axis=1).sum()
    return total

def test_cell_expansion_rejects_destructive_internal_weld():
    g=fn.StructureGraph(2,tolerance=.001,box_size=[1.,1.])
    a=g.add_node([.2,.2],merge=False);b=g.add_node([.2005,.2],merge=False);c=g.add_node([.7,.2],merge=False)
    g.add_edge(a,b,radius=.04,internal_points=[[.2,.4,0.]])
    g.add_edge(b,c,radius=.02)
    original=g.to_dict();unit=expand_graph(g,1,1,'translate',1.,100)
    assert unit.num_edges==2 and volume(unit)==pytest.approx(.002638312652072453)
    with pytest.raises(ValueError,match='within a single cell'):
        expand_graph(g,2,1,'translate',1.,100)
    assert g.to_dict()==original
    # Legitimate shared seam weld is retained when no two source nodes
    # belonging to the same cell are collapsed.
    seam=fn.StructureGraph.from_numpy([[0.,.2],[1.,.2]],[[0,1]],[.03],dimension=2,tolerance=.001)
    out=expand_graph(seam,2,1,'translate',1.,100)
    assert out.num_nodes==3 and out.num_edges==2
    assert volume(out)==pytest.approx(2*np.pi*.03**2)
