"""Synthetic 3-D welded frame compliance and mechanics-status controls."""
import itertools
import unittest
import numpy as np
from scipy.sparse.linalg import spsolve
from fibernet.analysis.frame_criticality import analyze_frame_pair_compliance
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.fem import BeamFrameFEM
from fibernet.sim.nodal_controls import prepare_nodal_controls


def sample():
    base=2**54
    positions=[[0.,0.,0.],[0.,1.,0.],[1.,.5,.3],[1.,-.3,.5]]
    pairs=[(0,1),(0,2),(1,2),(0,3),(0,3),(1,3)]
    data=dict(dimension=3,
              nodes=[dict(id=base+i,position=v) for i,v in enumerate(positions)],
              edges=[dict(id=base+100+j,node_i=base+a,node_j=base+b,radius=.045+.002*j,
                          material=dict(youngs_modulus=1e9*(1+.05*j),poissons_ratio=.3))
                     for j,(a,b) in enumerate(pairs)])
    cases=[dict(forces_by_id={base+2:[.001,0.,-.0002]},moments_by_id={base+3:[0.,1e-7,0.]}),
           dict(forces_by_id={base+3:[0.,.002,.0003]})]
    return data,(base,base+1),cases


def direct(graph,fixed,cases,removed=()):
    raw=BeamFrameFEM.graph_to_fem_input(graph,dim=3)
    ids=tuple(graph.edges);materials=[graph.edges[k].material for k in ids]
    controls=[prepare_nodal_controls(graph,fixed_node_ids=fixed,**case)for case in cases]
    n=len(graph.nodes);F=np.zeros((n,6,len(cases)))
    for j,c in enumerate(controls):
        kw=c.fem_kwargs(graph);F[:,:3,j]=kw["forces"];F[:,3:,j]=kw.get("moments",0)
    free=np.setdiff1d(np.arange(n*6),(6*np.array(controls[0].fixed_rows)[:,None]+np.arange(6)).ravel())
    F=F.reshape(n*6,len(cases))[free]
    K=BeamFrameFEM(1e9,.3)._assemble_3d_physical_stiffness(raw["edge_index"],raw["node_pos"]*1e-3,raw["radii"]*1e-3,materials,[j for j,k in enumerate(ids)if k not in removed],n*6).tocsc()[free][:,free]
    eig=np.linalg.eigvalsh((K.toarray()+K.toarray().T)*.5)
    if eig[0]<=0:return None
    return F.T@spsolve(K,F)


class FramePairComplianceTests(unittest.TestCase):
    def test_two_stable_singles_can_create_mechanism_and_finite_best_is_separate(self):
        data,fixed,cases=sample();g=StructureGraph.from_dict(data)
        result=analyze_frame_pair_compliance(g,length_unit="mm",fixed_node_ids=fixed,load_cases=cases)
        self.assertEqual(result.schema,"fibernet.frame_pair_compliance/1")
        self.assertEqual(result.fixed_only_edge_ids,(2**54+100,))
        self.assertEqual(result.unresolved_count,1)
        self.assertEqual(result.first_unresolved_pair,(2**54+101,2**54+102))
        self.assertEqual(result.scanned_pairs,10)
        base=direct(g,fixed,cases)
        np.testing.assert_allclose(base,result.baseline_work_gram_J,rtol=1e-8,atol=1e-14)
        # A zero-support component may produce tiny signed eigen roundoff.
        valid=[]
        for pair in itertools.combinations(result.removable_edge_ids,2):
            if pair==result.first_unresolved_pair:continue
            K=direct(g,fixed,cases,pair)
            self.assertIsNotNone(K)
            valid.append((float(np.trace(K-base)/np.trace(base)),tuple(sorted(pair)),K))
        best=max(valid,key=lambda a:a[0])
        self.assertEqual(result.worst_resolved_pair,best[1])
        np.testing.assert_allclose(result.worst_resolved_work_gram_J,best[2],rtol=1e-8,atol=1e-14)
        self.assertFalse(result.baseline_work_gram_J.flags.writeable)

    def test_units_storage_and_unrepresentable_work(self):
        data,fixed,cases=sample();g=StructureGraph.from_dict(data)
        r=analyze_frame_pair_compliance(g,length_unit="mm",fixed_node_ids=fixed,load_cases=cases)
        for node in data["nodes"]:node["position"]=(np.array(node["position"])*1e-3).tolist()
        for edge in data["edges"]:
            edge["radius"]*=1e-3;edge["node_i"],edge["node_j"]=edge["node_j"],edge["node_i"]
        data["nodes"].reverse();data["edges"].reverse()
        h=StructureGraph.from_dict(data);q=analyze_frame_pair_compliance(h,length_unit="m",fixed_node_ids=fixed,load_cases=cases)
        self.assertEqual(q.worst_resolved_pair,r.worst_resolved_pair)
        np.testing.assert_allclose(q.baseline_work_gram_J,r.baseline_work_gram_J,rtol=1e-8,atol=1e-15)
        for scale in (1e-160,1e160):
            load=[{name:{k:(np.asarray(v)*scale).tolist()for k,v in vals.items()}for name,vals in c.items()}for c in cases]
            with self.assertRaises((ValueError,RuntimeError)):
                analyze_frame_pair_compliance(g,length_unit="mm",fixed_node_ids=fixed,load_cases=load)


if __name__=="__main__":
    unittest.main()
