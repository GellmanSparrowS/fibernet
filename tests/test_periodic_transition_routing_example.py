"""Synthetic verification of angle-limited periodic transition routing."""
import unittest

import numpy as np

from examples.periodic_transition_routing import StructureGraph, search, two_circles


def fixture(case='odd',rebase=False):
    # Two triangles sharing their first vertex when case is parity_even_no_zero.
    B=2**54+80;A=np.diag([1.,1.2,.8])
    coords=np.array([[.1,.1,.1],[.4,.2,.2],[.7,.1,.2],[.3,.7,.3],[.6,.75,.45]])
    edges=[(0,1),(1,2),(2,0)]
    ss=[(0,0,0),(0,0,0),(1,0,0)]
    if case=='zero':ss=[(1,0,0),(-1,0,0),(0,0,0)]
    if case=='parity_even_no_zero':
        edges+= [(0,3),(3,4),(4,0)]
        ss=[(0,0,0),(0,0,0),(2,0,0),(0,0,0),(0,0,0),(4,0,0)]
    else:coords=coords[:3]
    k=np.array([[1,-1,0],[-1,0,2],[0,2,1],[1,0,-2],[-1,1,0]])[:len(coords)] if rebase else np.zeros((len(coords),3),int)
    nodes=[dict(id=B+i,position=(p+A@k[i]).tolist()) for i,p in enumerate(coords)]
    ed=[];sh={}
    for i,((u,v),s) in enumerate(zip(edges,ss)):
        eid=B+100+i;sh[eid]=tuple(np.asarray(s)+k[u]-k[v])
        ed.append(dict(id=eid,node_i=B+u,node_j=B+v,radius=.01))
    return StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=ed)),A,sh


class TransitionTests(unittest.TestCase):
    def test_two_curves_local_vs_global(self):
        g=two_circles(16)
        self.assertEqual(search(g,max_turn_degrees=15)['possible']['status'],'no_pairing_in_classified_set')
        for angle in (30,100):
            r=search(g,max_turn_degrees=angle)
            self.assertEqual(r['possible']['status'],'complete_enumeration')
            self.assertEqual(r['possible']['best_cycles'],2)
            self.assertEqual(r['uncertain_angle_pairs'],0)
        r=search(g,max_turn_degrees=102)
        self.assertEqual(r['definite']['status'],'one_circuit_found')
        c=r['definite']['cycles'][0]
        self.assertEqual(len(c['edge_steps']),32)
        self.assertEqual(set(e for e,s in c['edge_steps']),set(g.edges))
        self.assertEqual(c['nodes'][0],c['nodes'][-1])
        # Independently check all cyclic turning angles on returned circuit.
        x=np.array([g.nodes[n].position for n in c['nodes']]);d=np.diff(x,axis=0)
        d=d/np.linalg.norm(d,axis=1)[:,None]
        angle=np.rad2deg(np.arccos(np.clip(np.sum(d*np.roll(d,-1,axis=0),axis=1),-1,1)))
        self.assertLessEqual(float(angle.max()),102.)
        self.assertGreater(float(angle.max()),100.)
    def test_budget_and_exact_zero_winding(self):
        g=two_circles()
        r=search(g,max_turn_degrees=102,max_states=1)
        self.assertEqual(r['definite']['status'],'unresolved_budget')
        self.assertEqual(r['definite']['best_cycles'],2)
        self.assertEqual(len(r['definite']['cycles']),2)
        r=search(g,max_turn_degrees=102,max_edge_visits=1)
        self.assertEqual(r['definite']['status'],'unresolved_budget')
        self.assertIsNone(r['definite']['cycles'])
        for case in ('odd','zero','parity_even_no_zero'):
            g,A,s=fixture(case)
            r=search(g,max_turn_degrees=179.9,image_shift=s,cell=A,require_zero_winding=True)
            self.assertEqual(r['definite']['best_cycles'],1 if case=='zero' else None)
            if case=='zero':self.assertEqual(r['definite']['cycles'][0]['winding'],(0,0,0))
    def test_periodic_gauge_and_guard(self):
        g,A,s=fixture('zero')
        one=search(g,max_turn_degrees=179.9,image_shift=s,cell=A,require_zero_winding=True)
        g2,A2,s2=fixture('zero',True)
        two=search(g2,max_turn_degrees=179.9,image_shift=s2,cell=A2,require_zero_winding=True)
        self.assertEqual(one['definite']['cycles'],two['definite']['cycles'])
        with self.assertRaises(ValueError):search(g,max_turn_degrees=True)
        with self.assertRaises(ValueError):search(g,max_turn_degrees=100,max_states=0)
        from fractions import Fraction
        self.assertEqual(search(g,max_turn_degrees=Fraction(1799,10))['definite']['status'],'one_circuit_found')
    def test_ambiguous_threshold(self):
        # The 22.5 degree polygon turns sit right at the requested threshold.
        # Do not overstate infeasibility if possible and definite differ.
        g=two_circles();r=search(g,max_turn_degrees=22.5)
        self.assertGreater(r['uncertain_angle_pairs'],0)
        self.assertIsNone(r['definite'].get('best_cycles'))
        self.assertEqual(r['possible']['best_cycles'],2)
if __name__=='__main__':unittest.main()
