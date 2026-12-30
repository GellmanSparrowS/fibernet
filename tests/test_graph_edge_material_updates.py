"""Graph material edits preserve physical topology and are used explicitly by FEM."""
import unittest

import numpy as np

import fibernet as fn
from fibernet.gen.standard_lattice import octet_fcc_v1


class EdgeMaterialUpdateTests(unittest.TestCase):
    def test_stable_ids_heterogeneous_properties_and_independent_records(self):
        source = fn.StructureGraph(dimension=3)
        n = [source.add_node(p) for p in ((0., 0., 0.), (1., 0., 0.), (1., 1., 0.))]
        a = source.add_edge(n[0], n[1])
        source.remove_edge(a)
        a = source.add_edge(n[0], n[1], material=fn.Material(name="a", density=12., extra={"labels": ["a"]}),
                            internal_points=np.array([[.5, .2, 0.]]), label="curved")
        b = source.add_edge(n[1], n[2], material=fn.Material(name="b", density=13., extra={"labels": ["b"]}))
        source.metadata["labels"] = ["source"]
        before = source.to_dict()

        alternate = source.with_edge_materials(edge_ids=(i for i in (a, b)), youngs_modulus=2e9)
        self.assertEqual([e.material.density for e in alternate.edges.values()], [12., 13.])
        for edge in alternate.edges.values():
            self.assertAlmostEqual(edge.material.shear_modulus, 2e9 / 2.6)
        rec = alternate.to_dict()
        for old, new in zip(before["edges"], rec["edges"]):
            self.assertEqual({k:v for k,v in old.items() if k != "material"},
                             {k:v for k,v in new.items() if k != "material"})
        self.assertEqual({k:v for k,v in before.items() if k != "edges"},
                         {k:v for k,v in rec.items() if k != "edges"})
        template = fn.Material(name="same", extra={"labels": ["new"]})
        replaced = source.with_edge_materials(template, thermal_conductivity=.3)
        self.assertEqual([e.material.thermal_conductivity for e in replaced.edges.values()], [.3, .3])
        replaced.edges[a].material.extra["labels"].append("private")
        self.assertEqual(replaced.edges[b].material.extra["labels"], ["new"])
        self.assertEqual(template.extra["labels"], ["new"])
        alternate.metadata["labels"].append("edited")
        self.assertEqual(source.to_dict(), before)
        empty = source.with_edge_materials(edge_ids=[], youngs_modulus=3e9)
        self.assertEqual(empty.to_dict(), before)
        self.assertIsNot(empty.edges[a].material, source.edges[a].material)

    def test_replacement_template_copies_tensor_and_nested_extra(self):
        source = fn.StructureGraph()
        nodes = [source.add_node((float(i), 0.)) for i in range(4)]
        edges = [source.add_edge(a, b) for a, b in zip(nodes, nodes[1:])]
        template = fn.Material(stiffness_tensor=np.eye(6) * 4e9,
                               extra={"coating": {"labels": ["dry"]}})
        variant = source.with_edge_materials(template, edge_ids=edges[:2], thermal_conductivity=.4)
        first, second = (variant.edges[i].material for i in edges[:2])
        self.assertEqual((first.thermal_conductivity, second.thermal_conductivity), (.4, .4))
        first.stiffness_tensor[0, 0] = 1.
        first.extra["coating"]["labels"].append("private")
        self.assertEqual(second.stiffness_tensor[0, 0], 4e9)
        self.assertEqual(template.stiffness_tensor[0, 0], 4e9)
        self.assertEqual(second.extra, {"coating": {"labels": ["dry"]}})
        self.assertEqual(template.extra, second.extra)
        self.assertEqual(variant.edges[edges[2]].material.to_dict(),
                         source.edges[edges[2]].material.to_dict())
        with self.assertRaisesRegex(ValueError, "explicit stiffness_tensor"):
            source.with_edge_materials(template, youngs_modulus=2e9)
        empty = source.with_edge_materials(template, edge_ids=[], youngs_modulus=2e9)
        self.assertEqual(empty.to_dict(), source.to_dict())

    def test_template_reuses_no_custom_material_copies(self):
        class CopyCounter(int):
            def __deepcopy__(self, memo):
                return CopyCounter(int(self) + 1)

        source = fn.StructureGraph()
        nodes = [source.add_node((float(i), 0.)) for i in range(3)]
        a, b = [source.add_edge(i, j) for i, j in zip(nodes, nodes[1:])]
        tagged = {"nested": {"copies": CopyCounter(0)}}
        for template, properties in ((fn.Material(extra=tagged), {}), (fn.Material(), {"extra": tagged})):
            with self.subTest(properties=properties):
                graph = source.with_edge_materials(template, **properties)
                values = [graph.edges[e].material.extra["nested"]["copies"] for e in (a, b)]
                self.assertEqual(values, [1, 1])
                self.assertTrue(all(type(value) is CopyCounter for value in values))
                self.assertEqual(tagged["nested"]["copies"], 0)

    def test_invalid_selection_and_elastic_inputs_do_not_change_source(self):
        source = fn.StructureGraph()
        n, m = source.add_node((0., 0.)), source.add_node((1., 0.))
        edge = source.add_edge(n, m, material=fn.Material(stiffness_tensor=np.eye(6)))
        before = source.to_dict()
        for kwargs, error in (
            ({"edge_ids": [edge, edge], "density": 1.}, ValueError),
            ({"edge_ids": [True], "density": 1.}, ValueError),
            ({"edge_ids": [99], "density": 1.}, KeyError),
            ({"density": np.nan}, ValueError),
            ({"stiffness_tensor": np.ma.array(np.eye(6), mask=True)}, ValueError),
            ({"modulus": 4e9}, ValueError),
            ({"youngs_modulus": 4e9}, ValueError),
            ({"poissons_ratio": -1., "stiffness_tensor": None}, ValueError),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                source.with_edge_materials(**kwargs)
            self.assertEqual(source.to_dict(), before)
        iso = source.with_edge_materials(youngs_modulus=2e9, stiffness_tensor=None, shear_modulus=9e8)
        self.assertEqual(iso.edges[edge].material.shear_modulus, 9e8)
        self.assertIsNone(iso.edges[edge].material.stiffness_tensor)

    def test_3d_octet_graph_mode_uses_material_edits_but_uniform_mode_does_not(self):
        graph = octet_fcc_v1(
            a=.01, grid=(3, 3, 2), radius=.00025, material=fn.Material(youngs_modulus=1e9)
        )
        original = graph.to_dict()
        group = [i for i, e in graph.edges.items() if
                 graph.nodes[e.node_i].position[0] != graph.nodes[e.node_j].position[0]]
        self.assertEqual((graph.num_nodes, graph.num_edges, len(group)), (123, 516, 348))
        variants = [
            graph,
            graph.with_edge_materials(edge_ids=[group[0]], youngs_modulus=2e9),
            graph.with_edge_materials(edge_ids=group, youngs_modulus=2e9),
            graph.with_edge_materials(youngs_modulus=2e9),
        ]
        x = {nid: n.position[0] for nid, n in graph.nodes.items()}
        grips = {side: [nid for nid, v in x.items() if v == end]
                 for side, end in (('left', min(x.values())), ('right', max(x.values())))}
        opts = dict(backend="fem", nonlinear=False, length_unit="m", stretch_ratio=1.01, grip_node_ids=grips)
        base, one, many, all_edges = [fn.simulate(x, material_mode="graph", **opts) for x in variants]
        self.assertTrue(0. < base.energy < one.energy < many.energy < all_edges.energy)
        np.testing.assert_allclose(all_edges.energy, 2. * base.energy, rtol=1e-8)
        # The convenience stretch solver retains fixed absolute regularization.
        np.testing.assert_allclose(np.linalg.norm(all_edges.edge_forces),
                                   2. * np.linalg.norm(base.edge_forces), rtol=1e-7)
        uniform_opts = {k: v for k, v in opts.items() if k != "length_unit"}
        uniform_base = fn.simulate(graph, E=1e9, **uniform_opts)
        uniform_edits = fn.simulate(variants[-1], E=1e9, **uniform_opts)
        np.testing.assert_array_equal(uniform_base.edge_forces, uniform_edits.edge_forces)
        self.assertEqual(graph.to_dict(), original)


if __name__ == "__main__":
    unittest.main()
