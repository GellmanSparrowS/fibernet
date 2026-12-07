"""Stable-ID controls for the existing beam-frame stretch workflow."""

from unittest.mock import patch
import numpy as np
import pytest
import fibernet as fn
from fibernet.gen.standard_lattice import octet_fcc_v1
from fibernet.sim.fem import BeamFrameFEM
opts=dict(backend='fem',nonlinear=False,material_mode='graph',length_unit='m',stretch_ratio=1.01)

def make():
    g=octet_fcc_v1(a=.01,grid=(3,3,2),radius=.00025,material=fn.Material(youngs_modulus=1e9))
    near=[i for i,e in g.edges.items() if np.isclose(0.5*(g.nodes[e.node_i].position[0]+g.nodes[e.node_j].position[0]),.0025)]
    g=g.with_edge_materials(edge_ids=near,youngs_modulus=2e9)
    left=[i for i,n in g.nodes.items() if np.isclose(n.position[0],0)]
    right=[i for i,n in g.nodes.items() if np.isclose(n.position[0],.03)]
    g.remove_node(right.pop())
    assert (len(g.nodes),len(g.edges),len(left),len(right))==(122,508,18,17)
    return g,dict(left=left,right=right)

def test_exact_legacy_when_not_opted_in():
    graph,_=make()
    baseline=fn.simulate(graph,**opts)
    result=fn.simulate(graph,**opts,grip_node_ids=None)
    np.testing.assert_array_equal(result.deformed_positions,baseline.deformed_positions)
    np.testing.assert_array_equal(result.edge_forces,baseline.edge_forces)
    assert result.metadata["beam_energy"] == baseline.metadata["beam_energy"]

def indexed(result, key):
    if key=='u':
        return dict(zip(result.metadata['node_ids'],result.deformed_positions))
    return dict(zip(result.metadata['edge_ids'],result.edge_forces))

def test_unequal_clamps_with_si_materials_match_native():
    g,grips=make()
    decoded=g.to_dict(); decoded['nodes'].reverse(); decoded['edges'].reverse()
    reverse=fn.StructureGraph.from_dict(decoded)
    x=fn.simulate(g,**opts,grip_node_ids=grips)
    y=fn.simulate(reverse,**opts,grip_node_ids={s:list(reversed(v)) for s,v in grips.items()})
    for key,ids in [('u',g.nodes),('force',g.edges)]:
        a,b=indexed(x,key),indexed(y,key)
        np.testing.assert_allclose([a[i] for i in ids],[b[i] for i in ids],atol=2e-12,rtol=1e-12)
    u=indexed(x,'u')
    for i in grips['left']: np.testing.assert_allclose(u[i]-g.nodes[i].position,0.,atol=1e-14)
    for i in grips['right']: np.testing.assert_allclose(u[i]-g.nodes[i].position,[.0003,0,0],atol=1e-14)
    # Independent explicit raw control, not the convenience function.
    native=BeamFrameFEM(); inp=native.graph_to_fem_input(g,dim=3)
    row={i:j for j,i in enumerate(g.nodes)}
    raw=native.solve_3d(inp['edge_index'],inp['node_pos'],inp['radii'],
        fixed_nodes=[row[i] for i in grips['left']],
        prescribed_disp={row[i]:(.0003,0,0) for i in grips['right']},
        edge_materials=[g.edges[i].material for i in g.edges])
    np.testing.assert_allclose(x.deformed_positions-inp['node_pos'],raw['u'][:,:3],atol=2e-15,rtol=1e-12)
    assert x.metadata['material_contract']['source']=='graph' and x.metadata['beam_energy']['unit_system']=='SI'
    np.testing.assert_allclose(x.metadata['beam_energy']['strain_energy'],raw['beam_energy']['strain_energy'],rtol=2e-12)
    grip_rx=x.metadata['reactions'][[row[i] for i in grips['right']],0].sum()
    np.testing.assert_allclose(x.metadata['beam_energy']['strain_energy'],.5*grip_rx*.0003,rtol=5e-7)

@pytest.mark.parametrize('change,error',[
    (lambda g,c: {**c,'left':[]},'nonempty'),
    (lambda g,c: {'right':c['right']},'left and right'),
    (lambda g,c: {**c,'left':[True]},'strict integer'),
    (lambda g,c: {**c,'left':[np.ma.masked]},'strict integer'),
    (lambda g,c: {**c,'left':[np.timedelta64(1, 'ns')]},'strict integer'),
    (lambda g,c: {**c,'left':[np.timedelta64(1, 'D')]},'strict integer'),
    (lambda g,c: {**c,'right':c['right']*2},'unique'),
    (lambda g,c: {**c,'right':[c['left'][0]]},'disjoint'),
    (lambda g,c: {**c,'right':[max(g.nodes)+10]},'unknown'),
    (lambda g,c: {'left':c['right'],'right':c['left']},'before right'),
    (lambda g,c: (c['left'],c['right']),'left and right'),
])
def test_invalid_controls_before_solve(change,error):
    g,grips=make()
    with patch.object(BeamFrameFEM,'solve_3d',side_effect=AssertionError("assembled")):
        with pytest.raises(ValueError,match=error):
            BeamFrameFEM().stretch_test(g,dim=3,target_stretch=1.01,grip_node_ids=change(g,grips))

def test_paired_choice_and_2d_linear():
    graph=fn.StructureGraph(dimension=2)
    left,center,right=[graph.add_node(p) for p in [(0.,0.),(.5,0.),(1.,0.)]]
    graph.add_edge(left,center,radius=.01); graph.add_edge(center,right,radius=.01)
    c=dict(left=[np.int64(left)],right=[right])
    m=BeamFrameFEM()
    with pytest.raises(ValueError,match='nondefault pct'):
        m.stretch_test(graph,1.01,dim=2,pct=.2,grip_node_ids=c)
    r=m.stretch_test(graph,1.01,dim=2,nonlinear=False,grip_node_ids=c)
    np.testing.assert_allclose(r['u'][:,0],[0.,.005,.01],rtol=1e-8,atol=1e-15)


def test_interior_grips_use_full_specimen_span():
    graph, _ = make()
    fixed, moving = (
        [nid for nid, node in graph.nodes.items() if np.isclose(node.position[0], x)]
        for x in (0.005, 0.025)
    )
    assert fixed and moving
    result = fn.simulate(graph, **opts, grip_node_ids={"left": fixed, "right": moving})
    deformed = dict(zip(result.metadata["node_ids"], result.deformed_positions))
    ux = [deformed[nid][0] - graph.nodes[nid].position[0] for nid in moving]
    # The specimen spans 30 mm; the selected grips are only 20 mm apart.
    np.testing.assert_allclose(ux, 0.0003, rtol=0, atol=1e-13)
    np.testing.assert_allclose([deformed[i] - graph.nodes[i].position for i in fixed],
                               0., rtol=0, atol=1e-13)
