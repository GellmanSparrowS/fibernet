"""Physical edge-identity witness: identical total force is not identity."""
import numpy as np
import pytest
import fibernet as fn
from fibernet.gen.cell_rules import expand_graph

@pytest.mark.parametrize("dimension",[2,3])
def test_parallel_material_identity_and_same_total_negative_control(tmp_path,dimension):
    nodes=[2**54+1,2**54+7]; edges=[2**55+3,2**55+9]
    r=np.sqrt(2e-6/np.pi)
    g=fn.StructureGraph.from_numpy([[0.,0.,0.],[.02,0.,0.]],[[0,1],[0,1]],[r,r],
          dimension=dimension,node_ids=nodes,edge_ids=edges,box_size=[.03,.01,.01][:dimension],tolerance=1e-12)
    for edge_id,E in zip(edges,[1e9,2e9]): g.edges[edge_id].material=fn.Material(youngs_modulus=E)
    g.save_json(tmp_path/'graph.json')
    fixtures=[g,g.copy(),fn.StructureGraph.load_json(tmp_path/'graph.json'),
              fn.StructureGraph.from_networkx_lossless(g.to_networkx_lossless())]
    if dimension==2: fixtures.append(expand_graph(g,1,1,'translate',1.,100))
    def force_by_id(q):
        rr=fn.simulate(q,backend='fem',strain=1.0005,nonlinear=False,material_mode='graph',
                       length_unit='m',grip_node_ids={'left':[nodes[0]],'right':[nodes[1]]})
        values=dict(zip(rr.metadata['edge_ids'],rr.edge_forces))
        return np.array([values[i] for i in edges])
    for q in fixtures:
        assert tuple(q.edges)==tuple(edges) and tuple(q.nodes)==tuple(nodes)
        np.testing.assert_allclose([q.edges[i].material.youngs_modulus for i in edges],[1e9,2e9])
        np.testing.assert_allclose(force_by_id(q),[1.,2.],rtol=1e-10)
    swapped=g.copy()
    for edge_id,E in zip(edges,[2e9,1e9]): swapped.edges[edge_id].material=fn.Material(youngs_modulus=E)
    a,b=force_by_id(g),force_by_id(swapped)
    print('control',a,b,'total',a.sum(),b.sum())
    np.testing.assert_allclose(b,[2.,1.],rtol=1e-10)
    assert a.sum()==pytest.approx(b.sum())
    assert not np.array_equal(a,b)
