"""Bounded spatial frame refinement and preassembly resource guards."""
import importlib.util
import itertools
import unittest
from unittest.mock import patch

import numpy as np
from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d


@unittest.skipUnless(importlib.util.find_spec("exudyn"), "optional Exudyn backend")
class TestSpatialFrameBudget(unittest.TestCase):
    def test_reject_above_edge_and_segment_limits_before_backend_assembly(self):
        from fibernet.sim import _native_geometrically_exact as native
        for count, sub in ((161, 1), (160, 7)):
            with self.subTest(count=count, sub=sub):
                graph = StructureGraph(dimension=3, tolerance=1e-12)
                ids = [graph.add_node((i*.001, 0., 0.)) for i in range(count+1)]
                for a, b in zip(ids, ids[1:]):
                    graph.add_edge(a, b, radius=.0001)
                with patch.object(native, "prepare_nodal_controls", side_effect=AssertionError("controls allocated")):
                    with self.assertRaisesRegex(ValueError, "frame exceeds pilot size"):
                        solve_geometrically_exact_frame_3d(graph, length_unit="m",
                            fixed_node_ids=ids[:1], subdivisions=sub)

    def test_many_isolated_nodes_rejected_before_controls(self):
        from fibernet.sim import _native_geometrically_exact as native
        graph = StructureGraph(dimension=3, tolerance=1e-12)
        ids = [graph.add_node((i*.001, 0., 0.)) for i in range(400)]
        graph.add_edge(ids[0], ids[1], radius=.0001)
        with patch.object(native, "prepare_nodal_controls", side_effect=AssertionError("controls allocated")):
            with self.assertRaisesRegex(ValueError, "isolated node"):
                solve_geometrically_exact_frame_3d(graph, length_unit="m",
                    fixed_node_ids=ids[:1], subdivisions=1)

    def test_refined_heterogeneous_spatial_frame(self):
        rng = np.random.default_rng(731)
        lattice = np.array(list(itertools.product(range(3), repeat=3)))
        x = .004*(lattice + .18*rng.uniform(-1, 1, lattice.shape))
        x[lattice[:, 2] == 0, 2] = 0.
        x[lattice[:, 2] == 2, 2] = .008
        ids = [2**54+41+2*k for k in range(len(x))]
        edges, materials = [], {}
        for a, b in itertools.combinations(range(len(x)), 2):
            if np.sum(abs(lattice[a]-lattice[b])) != 1:
                continue
            eid = 2**55+61+3*len(edges)
            edges.append(dict(id=eid, node_i=ids[a], node_j=ids[b],
                radius=.00013*(1+.12*rng.uniform(-1, 1))))
            materials[eid] = Material(youngs_modulus=1e8*(1+.20*rng.uniform(-1, 1)),
                                       poissons_ratio=.3)
        graph = StructureGraph.from_dict(dict(dimension=3,
            nodes=[dict(id=i, position=p.tolist()) for i,p in zip(ids,x)], edges=edges))
        fixed = [i for i,k in zip(ids,lattice) if k[2] == 0]
        top = [i for i,k in zip(ids,lattice) if k[2] == 2]
        target = .008*.008*np.array([.35, -.15, -1.])
        def run(sub, steps):
            return solve_geometrically_exact_frame_3d(graph, length_unit="m",
                fixed_node_ids=fixed, material_override=materials, subdivisions=sub,
                load_steps=steps, prescribed_displacements_m_by_id={k:target for k in top})
        results = [run(sub, 60) for sub in (4, 6, 8)]
        energies = []
        for r,sub in zip(results,(4,6,8)):
            self.assertEqual(len(r.edge_geometry),54)
            self.assertEqual(sum(len(z.initial_segment_arc_lengths_m) for z in r.edge_geometry.values()),54*sub)
            row = {k:i for i,k in enumerate(r.node_ids)}
            rows = [row[i] for i in ids]
            np.testing.assert_allclose(r.displacements_m[[row[k] for k in top]],np.broadcast_to(target,(len(top),3)),atol=1e-11)
            pos = x+r.displacements_m[rows]
            f,m = r.reaction_forces_N[rows],r.reaction_moments_Nm[rows]
            cross = np.cross(pos-pos[0],f)
            self.assertLess(np.linalg.norm(f.sum(0))/np.linalg.norm(f,axis=1).sum(),1e-8)
            self.assertLess(np.linalg.norm((cross+m).sum(0))/(np.linalg.norm(cross,axis=1).sum()+np.linalg.norm(m,axis=1).sum()),1e-8)
            self.assertLess(abs(r.prescribed_work_J/r.strain_energy_J-1),2e-4)
            np.testing.assert_allclose(sum(z.total_J for z in r.edge_strain_energy.values()),r.strain_energy_J,rtol=1e-8)
            energies.append(r.strain_energy_J)
        # The finest mesh resolves a larger change than the original resource
        # bound allowed; the successive difference decreases, not a universal
        # claim of mesh-independence or equilibrium stability.
        self.assertLess(abs(energies[2]-energies[1]), .5*abs(energies[1]-energies[0]))
        self.assertFalse(results[-1].stability_checked)
        # The same spatial network can carry distributed forces at free
        # junctions while its top boundary is driven kinematically.
        mid=[k for k in ids if k not in set(fixed)|set(top)]
        loads={k:np.array([.001*(1+.1*j),-.0002,.0003*(-1)**j]) for j,k in enumerate(mid)}
        r=solve_geometrically_exact_frame_3d(graph,length_unit="m",fixed_node_ids=fixed,
            material_override=materials,subdivisions=6,load_steps=80,
            prescribed_displacements_m_by_id={k:target for k in top},forces_by_id=loads,tangent_diagnostic=True)
        row={k:i for i,k in enumerate(r.node_ids)}
        rows=[row[k] for k in ids]
        pos=x+r.displacements_m[rows]
        f=r.reaction_forces_N[rows]+np.array([loads.get(k,[0,0,0]) for k in ids])
        m=r.reaction_moments_Nm[rows]; cross=np.cross(pos-pos[0],f)
        self.assertLess(np.linalg.norm(f.sum(0))/np.linalg.norm(f,axis=1).sum(),1e-8)
        self.assertLess(np.linalg.norm((cross+m).sum(0))/(np.linalg.norm(cross,axis=1).sum()+np.linalg.norm(m,axis=1).sum()),1e-8)
        self.assertGreater(abs(r.applied_force_work_J/r.strain_energy_J),.01)
        self.assertLess(abs((r.prescribed_work_J+r.applied_force_work_J)/r.strain_energy_J-1),1e-4)
        self.assertEqual(r.tangent_diagnostic.status,"positive")
        self.assertEqual(r.tangent_diagnostic.free_dofs,1701)
        self.assertFalse(r.stability_checked)
