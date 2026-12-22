"""Independent exhaustive small-graph Euler check, periodic gauge and closure."""
import unittest
import numpy as np
from examples.periodic_manufacturing_lift import fixture,route_lifts

def exhaustive(graph,shift):
    start=min(graph.nodes)
    adj={i:[] for i in graph.nodes}
    for eid,e in graph.edges.items():
        adj[e.node_i].append((e.node_j,eid,1));adj[e.node_j].append((e.node_i,eid,-1))
    answers=[]
    def dfs(node,unused,w):
        if not unused:
            if node==start:answers.append(w)
            return
        for dest,eid,sign in adj[node]:
            if eid not in unused:continue
            s=shift.get(eid,(0,0,0))
            dfs(dest,unused-{eid},tuple(x+sign*int(y) for x,y in zip(w,s)))
    dfs(start,set(graph.edges),(0,0,0))
    return answers
class TestPeriodicRoute(unittest.TestCase):
    def test_all_even_quotient_closure_and_parity(self):
        expected={'odd':{(-1,0,0),(1,0,0)},'zero':{(0,0,0)},'parity_even_no_zero':{(-6,0,0),(-2,0,0),(2,0,0),(6,0,0)}}
        for case,oracle in expected.items():
            g,A,s=fixture(case)
            got,parity=route_lifts(g,A,s,length_unit='mm')
            self.assertEqual(len(got),1);r=got[0]
            self.assertTrue(r['quotient_closed'])
            self.assertEqual(set(exhaustive(g,s)),oracle)
            self.assertIn(r['net_integer_lift'],oracle)
            self.assertEqual(r['closed_zero_winding'],case=='zero')
            self.assertEqual(set(r['stable_edge_ids']),set(g.edges))
            for w in oracle:self.assertEqual(tuple(x%2 for x in w),parity)
            self.assertEqual(parity,(1,0,0) if case=='odd' else (0,0,0))
    def test_rebase_and_edge_reversal(self):
        for case in ('odd','zero','parity_even_no_zero'):
            g,A,s=fixture(case)
            orig,p=route_lifts(g,A,s,length_unit='mm')
            g2,A2,s2=fixture(case,True)
            rb,p2=route_lifts(g2,A2,s2,length_unit='mm')
            self.assertEqual(p,p2);self.assertEqual(orig[0]['net_integer_lift'],rb[0]['net_integer_lift'])
            self.assertEqual(orig[0]['stable_edge_ids'],rb[0]['stable_edge_ids'])
            d=rb[0]['unwrapped_positions']-orig[0]['unwrapped_positions']
            np.testing.assert_allclose(d,np.broadcast_to(d[0],d.shape),atol=2e-14)
            gr,A,sr=fixture(case,True,True)
            reverse,p3=route_lifts(gr,A,sr,length_unit='mm')
            self.assertEqual(p,p3)
            self.assertIn(reverse[0]['net_integer_lift'],set(exhaustive(gr,sr)))
    def test_open_trail_chart_dependence_and_units(self):
        from fibernet.core.structure_graph import StructureGraph
        B=2**53+702
        A=np.array([[1.,.2,0.],[0.,1.2,.1],[0.,0.,.8]])
        x=np.array([[.1,.1,.1],[.3,.25,.2],[.5,.45,.3],[.7,.6,.4]])
        shifts=[(0,0,0),(1,0,0),(1,1,0)]
        ns=[dict(id=B+i,position=x[i].tolist()) for i in range(4)]
        es=[dict(id=B+100+i,node_i=B+i,node_j=B+i+1,radius=.01) for i in range(3)]
        graph=StructureGraph.from_dict(dict(dimension=3,nodes=ns,edges=es))
        sh={B+100+i:v for i,v in enumerate(shifts)}
        one,p=route_lifts(graph,A,sh,length_unit='mm')
        self.assertFalse(one[0]['quotient_closed']); self.assertFalse(one[0]['closed_zero_winding'])
        k=np.array([[0,0,0],[1,0,2],[0,-1,0],[-1,-1,-2]])
        graph=StructureGraph.from_dict(dict(dimension=3,nodes=[{**n,'position':(x[i]+A@k[i]).tolist()} for i,n in enumerate(ns)],edges=es))
        sh2={B+100+i:tuple(np.asarray(s)+k[i]-k[i+1]) for i,s in enumerate(shifts)}
        two,p2=route_lifts(graph,A,sh2,length_unit='mm')
        self.assertNotEqual(one[0]['net_integer_lift'],two[0]['net_integer_lift'])
        np.testing.assert_allclose(one[0]['unwrapped_positions'][-1]-one[0]['unwrapped_positions'][0],
                                   two[0]['unwrapped_positions'][-1]-two[0]['unwrapped_positions'][0],atol=1e-14)
        graph=StructureGraph.from_dict(dict(dimension=3,nodes=[{**n,'position':(x[i]*1e-3).tolist()} for i,n in enumerate(ns)],edges=[{**e,'radius':e['radius']*1e-3} for e in es]))
        three,_=route_lifts(graph,A*1e-3,sh,length_unit='m')
        np.testing.assert_allclose(three[0]['unwrapped_positions'],one[0]['unwrapped_positions']*1e-3,atol=1e-15)

    def test_input_contract(self):
        g,A,s=fixture()
        eid=next(iter(s))
        for bad in ((.9,0,0),(True,0,0),(17,0,0)):
            with self.assertRaises(ValueError):route_lifts(g,A,{**s,eid:bad},length_unit='mm')
        with self.assertRaises(ValueError):route_lifts(g,A,{float(eid):s[eid]},length_unit='mm')
        with self.assertRaises(ValueError):route_lifts(g,-A,s,length_unit='mm')
        for x in (np.nan,np.inf):
            a=A.copy();a[0,0]=x
            with self.assertRaises(ValueError):route_lifts(g,a,s,length_unit='mm')
        with self.assertRaisesRegex(ValueError,'right-handed cell'):
            route_lifts(g,np.diag([1.,1.,1e-7]),s,length_unit='mm')
        from fibernet.core.structure_graph import StructureGraph
        def two_nodes(base, separation, shifts):
            g=StructureGraph.from_dict(dict(dimension=3,
                nodes=[dict(id=base,position=[0.,0.,0.]),dict(id=base+1,position=[separation,0.,0.])],
                edges=[dict(id=base+20+i,node_i=base,node_j=base+1,radius=.01)
                       for i in range(len(shifts))]))
            return g,{base+20+i:(a,0,0) for i,a in enumerate(shifts)}
        parallel,sh=two_nodes(2**54+11,.4,[0,1])
        result,parity=route_lifts(parallel,np.eye(3),sh,length_unit='mm')
        self.assertEqual(set(result[0]['stable_edge_ids']),set(parallel.edges))
        self.assertEqual(parity,(1,0,0))
        coincident,sh=two_nodes(2**54+11,1.,[-1])
        with self.assertRaisesRegex(ValueError,'lifted chord'):
            route_lifts(coincident,np.eye(3),sh,length_unit='mm')
        outside,sh=two_nodes(2**63+43,.1,[0])
        with self.assertRaisesRegex(ValueError,'int64'):
            route_lifts(outside,np.eye(3),sh,length_unit='mm')
if __name__=='__main__':unittest.main()
