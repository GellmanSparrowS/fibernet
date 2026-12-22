import importlib.util
import json,unittest
import numpy as np
from scipy.spatial.transform import Rotation
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d
from fibernet.sim._geometric_reference import reference_bound
from fibernet.sim._geometric_reference import geometry_quality

class TestCurveReference(unittest.TestCase):
    def test_far_origin_estimate_is_computed_in_local_frame(self):
        points=np.array([[-2468363.049487439,21154903.468105428,15089183.306610938],
                         [-2468363.049416266,21154903.468105454,15089183.306610912],
                         [-2468363.04935933,21154903.46810546,15089183.306610884],
                         [-2468363.049301146,21154903.468105454,15089183.306610875],
                         [-2468363.0492417393,21154903.46810543,15089183.306610892]])
        q=reference_bound(points,1)
        centered=reference_bound(points-points[0],1)
        dense=geometry_quality(points,1,129)
        self.assertEqual(q["interpolation_bound_m"],centered["interpolation_bound_m"])
        self.assertGreaterEqual(q["interpolation_bound_m"],dense["max_deviation_m"])
        self.assertGreater(q["interpolation_bound_m"],4.2e-10)


@unittest.skipUnless(importlib.util.find_spec("exudyn"), "optional Exudyn backend")
class TestCurved(unittest.TestCase):
    def test_minimum_curve_budget_is_checked_before_interpolation(self):
        from unittest.mock import patch
        from fibernet.sim import _native_geometrically_exact as native
        for counts in ([257],[130,130]):
            g=StructureGraph(dimension=3,tolerance=1e-12)
            ids=[g.add_node((i*.01,0,0)) for i in range(len(counts)+1)]
            for i,count in enumerate(counts):
                t=np.linspace(0,1,count+2)[1:-1]
                points=np.column_stack((.01*(i+t),1e-4*np.sin(np.pi*t),np.zeros_like(t)))
                g.add_edge(ids[i],ids[i+1],radius=3e-5,internal_points=points)
            with patch.object(native,"select_reference_bounded",side_effect=AssertionError("interpolation called")):
                with self.assertRaisesRegex(ValueError,"before curved reference subdivision"):
                    solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[ids[0]],
                        reference_tolerance_m=1e-6,subdivisions=1,load_steps=4)

    def test_raw_unit_centering_retains_represented_lengths(self):
        a=1e14;b=np.nextafter(a,np.inf);d=np.nextafter(b,np.inf)
        for coords in ((a,b,d),(0.,b-a,d-a)):
            g=StructureGraph(dimension=3,tolerance=1e-5)
            ids=[g.add_node((x,0,0)) for x in coords]
            for i,j in zip(ids[:-1],ids[1:]):g.add_edge(i,j,radius=1e-5)
            r=solve_geometrically_exact_frame_3d(g,length_unit="mm",fixed_node_ids=[ids[0]],subdivisions=2,load_steps=4)
            actual=sum(z.initial_segment_arc_lengths_m.sum() for z in r.edge_geometry.values())
            np.testing.assert_allclose(actual,(coords[-1]-coords[0])*1e-3,rtol=1e-13)

    def test_large_rotation_refined_elements(self):
        L=.01;r=3e-5;E=1e9;I=np.pi*r**4/4;theta=4.5
        g=StructureGraph(dimension=3,tolerance=1e-12)
        i=g.add_node((0,0,0));j=g.add_node((L,0,0));eid=g.add_edge(i,j,radius=r)
        z=solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[i],
             moments_by_id={j:[0,0,E*I*theta/L]},material_override=Material(youngs_modulus=E),subdivisions=8,load_steps=80)
        tip=np.array(g.nodes[j].position)+z.displacements_m[z.node_ids.index(j)]
        exact=L*np.array([np.sin(theta)/theta,(1-np.cos(theta))/theta,0.])
        np.testing.assert_allclose(tip,exact,atol=1e-9)
        np.testing.assert_allclose(z.strain_energy_J,E*I*theta**2/(2*L),rtol=1e-6)
        np.testing.assert_allclose(z.edge_geometry[eid].deformed_segment_arc_lengths_m.sum(),L,rtol=1e-9)

    def test_pure_bend_arclength_not_chord(self):
        L=.01;r=3e-5;E=1e9;I=np.pi*r**4/4
        g=StructureGraph(dimension=3,tolerance=1e-12)
        a=g.add_node((0,0,0));b=g.add_node((L,0,0));eid=g.add_edge(a,b,radius=r)
        theta=1.35
        q=solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[a],moments_by_id={b:[0,0,E*I*theta/L]},subdivisions=8,load_steps=20)
        z=q.edge_geometry[eid]
        self.assertFalse(z.centerline_nodes_relative_m.flags.writeable)
        self.assertFalse(z.initial_segment_arc_lengths_m.flags.writeable)
        self.assertFalse(z.deformed_segment_arc_lengths_m.flags.writeable)
        for arr in (q.geometry_origin_m,z.centerline_nodes_relative_m,z.initial_segment_arc_lengths_m,z.deformed_segment_arc_lengths_m):
            with self.assertRaises(ValueError):arr.setflags(write=True)
        import dataclasses, pickle
        self.assertEqual(set(dataclasses.asdict(q)["edge_geometry"]),{eid})
        restored=pickle.loads(pickle.dumps(q));self.assertEqual(set(restored.edge_geometry),{eid})
        np.testing.assert_allclose(z.initial_segment_arc_lengths_m.sum(),L,rtol=1e-13)
        np.testing.assert_allclose(z.deformed_segment_arc_lengths_m.sum(),L,rtol=1e-8)
        chord=np.linalg.norm(z.centerline_nodes_relative_m[-1]-z.centerline_nodes_relative_m[0])
        np.testing.assert_allclose(chord/L,2*np.sin(theta/2)/theta,rtol=1e-8)
        self.assertGreater(L/chord-1,.08)
        print("pure bending",L,chord,z.deformed_segment_arc_lengths_m.sum(),flush=True)
    def test_curved_rotated_reversed_stable_ids(self):
        points=np.array([(0.,0.,0.),(1.,0.,0.),(1.8,.45,.2),(1.7,-.5,.3),(2.5,.30,.5),(2.35,-.4,.75)])*.01
        conn=[(0,1),(1,2),(1,3),(2,4),(3,5),(2,3),(4,5),(2,5)]
        ids=list(range(2**54+21,2**54+27));eids=[2**54+201+i for i in range(len(conn))]
        entries=[]
        for k,(a,b) in enumerate(conn):
            p,q=points[[a,b]];v=q-p;L=np.linalg.norm(v);d=v/L
            e=np.eye(3)[np.argmin(abs(d))];x=e-d*(e@d);x/=np.linalg.norm(x);y=np.cross(d,x)
            u=np.array([.20,.47,.79])[:,None]
            ip=p+u*v+.11*L*np.sin(np.pi*u)*x+(.03+.01*k)*L*np.sin(2*np.pi*u)*y
            entries.append(dict(id=eids[k],node_i=ids[a],node_j=ids[b],radius=3e-5,internal_points=ip.tolist()))
        data=dict(dimension=3,nodes=[dict(id=i,position=v.tolist()) for i,v in zip(ids,points)],edges=entries)
        g=StructureGraph.from_dict(data)
        snapshot=json.dumps(g.to_dict(),sort_keys=True)
        f={ids[4]:np.array([0,.15,1.])*1e-8,ids[5]:np.array([0,-.1,.8])*1e-8}
        m={ids[4]:np.array([2e-13,-1e-13,1e-13])}
        overrides={eid:Material(youngs_modulus=1e9*(.5+.2*k)) for k,eid in enumerate(eids)}
        kw=dict(fixed_node_ids=[ids[0]],subdivisions=1,load_steps=24,material_override=overrides)
        with self.assertRaisesRegex(ValueError,"reference_tolerance_m"):solve_geometrically_exact_frame_3d(g,length_unit="m",forces_by_id=f,**kw)
        for invalid in (True,0.,-1.,float("nan"),"0.001"):
            with self.assertRaises(ValueError):solve_geometrically_exact_frame_3d(g,length_unit="m",reference_tolerance_m=invalid,forces_by_id=f,**kw)
        r1=solve_geometrically_exact_frame_3d(g,length_unit="m",reference_tolerance_m=1e-6,forces_by_id=f,moments_by_id=m,**kw)
        r2=solve_geometrically_exact_frame_3d(g,length_unit="m",reference_tolerance_m=3e-7,forces_by_id=f,moments_by_id=m,**kw)
        Q=Rotation.from_rotvec([.17,-.26,.49]).as_matrix();shift=np.array([.03,-.025,.031])
        dr=g.to_dict()
        for n in dr["nodes"]:n["position"]=(1000*(Q@np.asarray(n["position"])+shift)).tolist()
        for e in dr["edges"]:
            e["radius"]*=1000;e["node_i"],e["node_j"]=e["node_j"],e["node_i"]
            e["internal_points"]=(1000*(np.asarray(e["internal_points"])[::-1]@Q.T+shift)).tolist()
        dr["nodes"].reverse();dr["edges"].reverse()
        gr=StructureGraph.from_dict(dr)
        rt=solve_geometrically_exact_frame_3d(gr,length_unit="mm",reference_tolerance_m=1e-6,forces_by_id={k:Q@v for k,v in f.items()},moments_by_id={k:Q@v for k,v in m.items()},**kw)
        rows=[rt.node_ids.index(k) for k in r1.node_ids]
        np.testing.assert_allclose(rt.displacements_m[rows],r1.displacements_m@Q.T,rtol=1e-6,atol=1e-10)
        np.testing.assert_allclose(rt.node_rotation_matrices[rows],Q@r1.node_rotation_matrices@Q.T,rtol=1e-7,atol=1e-8)
        np.testing.assert_allclose(rt.strain_energy_J,r1.strain_energy_J,rtol=1e-6)
        np.testing.assert_allclose(r1.strain_energy_J,r2.strain_energy_J,rtol=1e-4)
        for eid,z in r1.edge_geometry.items():
            t=rt.edge_geometry[eid]
            self.assertLessEqual(z.reference_position_error_estimate_m,1e-6)
            np.testing.assert_allclose(t.centerline_nodes_relative_m[::-1]+rt.geometry_origin_m,(z.centerline_nodes_relative_m+r1.geometry_origin_m)@Q.T+shift,atol=1e-10)
            np.testing.assert_allclose(t.initial_segment_arc_lengths_m[::-1],z.initial_segment_arc_lengths_m,rtol=1e-9)
            np.testing.assert_allclose(t.deformed_segment_arc_lengths_m[::-1],z.deformed_segment_arc_lengths_m,rtol=1e-9)
        self.assertEqual(snapshot,json.dumps(g.to_dict(),sort_keys=True))
        print("curved graph:",len(r1.edge_geometry),sum(len(z.initial_segment_arc_lengths_m) for z in r1.edge_geometry.values()),sum(len(z.initial_segment_arc_lengths_m) for z in r2.edge_geometry.values()),r1.strain_energy_J,r2.strain_energy_J,rt.strain_energy_J,flush=True)

@unittest.skipUnless(importlib.util.find_spec("exudyn") is not None,"optional native Exudyn")
class NodeRotationTests(unittest.TestCase):
    def test_pure_bending_and_objectivity(self):
        L=.01;r=3e-5;E=1e9;theta=.75;I=np.pi*r**4/4
        base=2**54+100
        points=np.array([[0.,0.,0.],[L,0.,0.]])
        R=Rotation.from_rotvec([.32,-.41,.17]).as_matrix()
        expected=Rotation.from_rotvec([0,0,theta]).as_matrix()
        def run(rot,reverse=False):
            q=(points@rot.T)
            nodes=[dict(id=base+i,position=x.tolist())for i,x in enumerate(q)]
            edges=[dict(id=base+20,node_i=base+int(reverse),node_j=base+int(not reverse),radius=r)]
            if reverse:nodes.reverse()
            g=StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=edges))
            result=solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[base],moments_by_id={base+1:(rot@np.array([0.,0.,E*I*theta/L])).tolist()},material_override=Material(youngs_modulus=E),subdivisions=6,load_steps=24)
            return result
        a=run(np.eye(3));b=run(R,True)
        for result,rot in [(a,np.eye(3)),(b,R)]:
            self.assertEqual(result.node_rotation_matrices.shape,(2,3,3))
            idx=result.node_ids.index(base+1);j=result.node_ids.index(base)
            np.testing.assert_allclose(result.node_rotation_matrices[j],np.eye(3),atol=2e-9)
            np.testing.assert_allclose(result.node_rotation_matrices[idx],rot@expected@rot.T,atol=2e-6)
            np.testing.assert_allclose(np.linalg.det(result.node_rotation_matrices),1.,atol=1e-12)
            with self.assertRaises(ValueError):result.node_rotation_matrices.setflags(write=True)


if __name__=="__main__":unittest.main()
