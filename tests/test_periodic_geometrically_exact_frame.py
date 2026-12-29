"""Synthetic native periodic frame contracts; no external data."""
import importlib.util
import unittest
import numpy as np

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.geometrically_exact import solve_periodic_geometrically_exact_frame_3d

_BASE = 2**54
_E = 1e6
_MAT = Material(youngs_modulus=_E, poissons_ratio=.3)


def _fixture(shape=(2, 2, 2), *, skew=False, unit_scale=1., reverse=False, images=None, reverse_edges=False):
    shape = np.asarray(shape, dtype=int)
    p = np.asarray(list(np.ndindex(*shape)), dtype=float)
    rows = {tuple(x): i for i, x in enumerate(p)}
    directions = np.eye(3, dtype=int)
    if skew:
        A = np.array([[1., .15, .07], [0., 1.05, .1], [0., 0., .95]])
    else:
        A = np.eye(3)
    cell = A @ np.diag(shape)
    physical = p @ A.T
    if images is not None:
        physical += np.asarray(images) @ cell.T
    edges = []
    shifts = {}
    for i, x in enumerate(p.astype(int)):
        for v in directions:
            y = x + v
            j = rows[tuple(y % shape)]
            edge = _BASE + 1000 + len(edges)
            shift = y // shape
            if images is not None:
                shift = shift + images[i] - images[j]
            shifts[edge] = tuple(map(int, -shift if reverse_edges else shift))
            edges.append(dict(id=edge, node_i=_BASE+(j if reverse_edges else i), node_j=_BASE+(i if reverse_edges else j),
                              radius=np.sqrt(.005/(3*np.pi))*unit_scale))
    nodes = [dict(id=_BASE+i, position=(v*unit_scale).tolist()) for i,v in enumerate(physical)]
    if reverse:
        nodes.reverse()
        edges.reverse()
    graph = StructureGraph.from_dict(dict(dimension=3, nodes=nodes, edges=edges))
    return graph, cell*unit_scale, shifts


@unittest.skipUnless(importlib.util.find_spec("exudyn") is not None, "native optional backend")
class TestPeriodicGeometricallyExact(unittest.TestCase):
    def setUp(self):
        import exudyn
        if getattr(exudyn, "__version__", None) != "1.14.6":
            self.skipTest("requires the pinned native provider")

    def _solve(self, fixture, strain, *, tangent=False, sub=4, unit="m", steps=16):
        g, c, shifts = fixture
        return solve_periodic_geometrically_exact_frame_3d(
            g, c, shifts, length_unit=unit, macro_strain=strain,
            material_override=_MAT, subdivisions=sub, load_steps=steps,
            tangent_diagnostic=tangent)

    def test_uniform_axial_analytic_and_immutable_geometry(self):
        fixture = _fixture()
        eps = 1e-4
        result = self._solve(fixture, [0,0,eps,0,0,0], tangent=True)
        stiffness = _E*.005/3
        self.assertAlmostEqual(result.macro_stress_Pa[2], stiffness*eps, places=10)
        self.assertAlmostEqual(result.strain_energy_J, .5*8*stiffness*eps**2, places=12)
        self.assertEqual(tuple(result.edge_strain_energy),tuple(result.edge_geometry))
        self.assertAlmostEqual(sum(v.total_J for v in result.edge_strain_energy.values()),result.strain_energy_J,places=12)
        self.assertAlmostEqual(sum(v.axial_J for v in result.edge_strain_energy.values()),result.strain_energy_J,places=12)
        self.assertLess(result.work_relative_error, 1e-8)
        self.assertLess(result.energy_stress_relative, 1e-7)
        self.assertEqual(result.node_ids, tuple(sorted(fixture[0].nodes)))
        self.assertEqual(tuple(result.edge_geometry), tuple(sorted(fixture[0].edges)))
        self.assertEqual(result.tangent_diagnostic.status, "positive")
        self.assertIsNotNone(result.tangent_stiffness_Pa)
        np.testing.assert_allclose(result.tangent_stiffness_Pa[2,2],stiffness,rtol=1e-8)
        self.assertFalse(result.stability_checked)
        for array in (result.macro_stress_Pa, result.reference_cell_m, result.tangent_stiffness_Pa,
                      next(iter(result.edge_geometry.values())).deformed_segment_arc_lengths_m):
            with self.assertRaises(ValueError):
                array.setflags(write=True)

    def test_skew_cell_gauge_units_and_stable_ids(self):
        strain=[.001,.0005,.002,.0002,-.0001,.0002]
        a=self._solve(_fixture(skew=True),strain,sub=2)
        im=np.random.default_rng(317).integers(-2,3,size=(8,3))
        b=self._solve(_fixture(skew=True,unit_scale=1000,reverse=True,images=im),strain,sub=2,unit="mm")
        self.assertEqual(a.node_ids,b.node_ids)
        np.testing.assert_allclose(a.macro_stress_Pa,b.macro_stress_Pa,rtol=1e-8,atol=1e-10)
        np.testing.assert_allclose(a.strain_energy_J,b.strain_energy_J,rtol=1e-9)
        for eid in a.edge_geometry:
            ea,eb=a.edge_strain_energy[eid],b.edge_strain_energy[eid]
            np.testing.assert_allclose([ea.axial_J,ea.shear_J,ea.torsion_J,ea.bending_J],
                                       [eb.axial_J,eb.shear_J,eb.torsion_J,eb.bending_J],rtol=1e-7,atol=1e-12)
            np.testing.assert_allclose(a.edge_geometry[eid].deformed_segment_arc_lengths_m,
                                      b.edge_geometry[eid].deformed_segment_arc_lengths_m,rtol=1e-8)

    def test_physical_edge_reversal_and_lifted_geometry(self):
        strain=[.001,.0005,.002,.0002,-.0001,.0002]
        fa=_fixture(skew=True)
        fb=_fixture(skew=True,reverse_edges=True)
        a=self._solve(fa,strain,sub=2)
        b=self._solve(fb,strain,sub=2)
        np.testing.assert_allclose(a.macro_stress_Pa,b.macro_stress_Pa,rtol=1e-8,atol=1e-10)
        np.testing.assert_allclose(a.strain_energy_J,b.strain_energy_J,rtol=1e-9)
        rows={key:i for i,key in enumerate(b.node_ids)}
        for key,edge in fb[0].edges.items():
            geom=b.edge_geometry[key]
            left=b.periodic_positions_relative_m[rows[edge.node_i]]
            right=b.periodic_positions_relative_m[rows[edge.node_j]]+b.deformed_cell_m@fb[2][key]
            np.testing.assert_allclose(geom.centerline_nodes_relative_m[0],left,rtol=0,atol=1e-8)
            np.testing.assert_allclose(geom.centerline_nodes_relative_m[-1],right,rtol=0,atol=1e-8)
            np.testing.assert_allclose(a.edge_geometry[key].deformed_segment_arc_lengths_m,
                                      geom.deformed_segment_arc_lengths_m[::-1],rtol=1e-8)
        self.assertLess(b.maximum_edge_endpoint_relative_error,1e-7)

    def test_full_macro_tangent_against_re_equilibrated_stress_difference(self):
        fixture=_fixture(skew=True)
        eps=np.array([.001,.0005,.002,.0002,-.0001,.0002])
        base=self._solve(fixture,eps,tangent=True,sub=2)
        self.assertIsNotNone(base.tangent_stiffness_Pa)
        h=1e-6
        K=np.zeros((6,6));stress=np.zeros(6)
        for j in range(6):
            d=np.eye(6)[j]*h
            a=self._solve(fixture,eps+d,sub=2)
            b=self._solve(fixture,eps-d,sub=2)
            K[:,j]=(a.macro_stress_Pa-b.macro_stress_Pa)/(2*h)
            stress[j]=(a.strain_energy_J-b.strain_energy_J)/(2*h*np.linalg.det(fixture[1]))
        self.assertLess(np.linalg.norm(K-base.tangent_stiffness_Pa)/np.linalg.norm(K),1e-6)
        self.assertLess(np.linalg.norm(stress-base.macro_stress_Pa)/np.linalg.norm(stress),1e-6)

    def test_finite_cell_stability_is_not_bloch_stability(self):
        eps=[0,0,-.0012,0,0,0]
        a=self._solve(_fixture(),eps,tangent=True)
        b=self._solve(_fixture((2,2,4)),eps,tangent=True)
        self.assertEqual(a.tangent_diagnostic.status,"positive")
        self.assertEqual(b.tangent_diagnostic.status,"negative")
        self.assertIsNone(b.tangent_stiffness_Pa)
        self.assertFalse(a.stability_checked)
        self.assertFalse(b.stability_checked)
        np.testing.assert_allclose(a.strain_energy_J/8,b.strain_energy_J/16,rtol=1e-9)

    def test_invalid_inputs_rejected(self):
        g,c,s=_fixture()
        with self.assertRaises(ValueError):
            solve_periodic_geometrically_exact_frame_3d(g,c,{},length_unit="m",macro_strain=[0,0,.001,0,0,0],material_override=_MAT)
        for bad in ([1e-320,0,0,0,0,0],[True,0,.001,0,0,0],[0,0,np.nan,0,0,0],[0,0,.1,0,0,0]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self._solve((g,c,s),bad)
        with self.assertRaises(TypeError):
            self._solve((g,c,dict(s)|{next(iter(s)):(1.1,0,0)}),[0,0,.001,0,0,0])


if __name__ == "__main__":
    unittest.main()
