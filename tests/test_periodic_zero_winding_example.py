# SPDX-License-Identifier: MIT
"""Exact controls and an optional MILP test for the source-only example."""
import builtins
import importlib.util
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import scipy.optimize

from fibernet.core.structure_graph import StructureGraph

PATH = Path(__file__).resolve().parents[1] / "examples" / "periodic_zero_winding.py"
SPEC = importlib.util.spec_from_file_location("periodic_zero_winding", PATH)
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)
HAS_MILP = callable(getattr(scipy.optimize, "milp", None))


def complete_five(shifts_by_row):
    """A four-regular graph without the simple cycle-petal decomposition."""
    base = 2**54 + 480
    edges = tuple(combinations(range(5), 2))
    positions = np.array([(0.,0.,0.), (.3,0.,.1), (.7,.3,0.), (.4,.7,.3), (.1,.5,.7)])
    nodes = [dict(id=base+i, position=p.tolist()) for i,p in enumerate(positions)]
    members, lifts = [], {}
    for k, (a,b) in enumerate(edges):
        key = base+100+k
        members.append(dict(id=key,node_i=base+a,node_j=base+b,radius=.01))
        lifts[key] = tuple(map(int, shifts_by_row[k]))
    graph = StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=members))
    return graph, lifts, edges


def exact_feasible(edges, shifts_by_row):
    for sig in product((-1, 1), repeat=len(edges)):
        balance, lift = [0]*5, [0]*3
        for sign, (a,b), image in zip(sig,edges,shifts_by_row):
            balance[a] -= sign
            balance[b] += sign
            for j, value in enumerate(image):
                lift[j] += sign*int(value)
        if not any(balance) and not any(lift):
            return True
    return False


class PeriodicZeroWindingExample(unittest.TestCase):
    def test_parity_does_not_require_optional_milp(self):
        images = np.zeros((10,3),dtype=int)
        images[0,0] = 1
        graph, odd, _ = complete_five(images)
        graph, even, _ = complete_five(np.zeros_like(images))
        importer = builtins.__import__

        def no_milp(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "scipy.optimize" and "milp" in fromlist:
                raise ImportError("mocked older SciPy")
            return importer(name,globals,locals,fromlist,level)

        with patch("builtins.__import__", side_effect=no_milp):
            self.assertEqual(example.solve_zero_winding(graph,odd),
                             dict(status="exact_odd_winding_obstruction", parity=(1,0,0)))
            with self.assertRaisesRegex(ImportError, r"SciPy >= 1\.9"):
                example.solve_zero_winding(graph,even)
        with self.assertRaisesRegex(ValueError, "solve time"):
            example.solve_zero_winding(graph,odd,time_limit=10**500)

    def test_invalid_solver_incumbents_are_not_certified(self):
        graph, shifts, _ = complete_five(np.zeros((10,3),dtype=int))
        cases = ((None,1,"unresolved"), (None,2,"numerical_infeasible"),
                 (np.full(10,np.nan),0,"unresolved_integrality"),
                 (np.ones((10,1)),0,"unresolved_integrality"),
                 (np.full(10,.55),0,"unresolved_integrality"),
                 (np.zeros(10),0,"unresolved_exact_constraint"))
        for x,status,expected in cases:
            with self.subTest(expected=expected), patch.object(
                scipy.optimize,"milp",return_value=SimpleNamespace(x=x,status=status),create=True,
            ):
                self.assertEqual(example.solve_zero_winding(graph,shifts)["status"],expected)

    @unittest.skipUnless(HAS_MILP, "optional SciPy >= 1.9 MILP")
    def test_actual_milp_against_exact_complete_five(self):
        rng = np.random.default_rng(592)
        # Include zero lifts plus nontrivial even-parity three-component cases.
        forced = rng.integers(-1,2,(10,3))
        orientation = np.array([1 if (b-a)%5 in (1,2) else -1
                                for a,b in combinations(range(5),2)])
        forced[-1] = -(orientation[:-1] @ forced[:-1])*orientation[-1]
        fixtures = [np.zeros((10,3),dtype=int), forced]
        for _ in range(5):
            images = rng.integers(-2,3,(10,3))
            images[-1] += images.sum(axis=0) % 2
            fixtures.append(images)
        possible = set()
        for images in fixtures:
            graph, shifts, edges = complete_five(images)
            exact = exact_feasible(edges,images)
            possible.add(exact)
            ans = example.solve_zero_winding(graph,shifts)
            if not exact:
                self.assertEqual(ans["status"],"numerical_infeasible")
                continue
            self.assertEqual(ans["status"],"exact_feasible_orientation")
            members, dirs, nodes = (ans[k] for k in ("stable_edge_ids","directions","stable_node_ids"))
            self.assertEqual(set(members),set(graph.edges))
            self.assertEqual(len(members),len(graph.edges))
            self.assertEqual(nodes[0],nodes[-1])
            winding = [0,0,0]
            for i,(key,sig) in enumerate(zip(members,dirs)):
                self.assertIn(sig,(-1,1))
                e = graph.edges[key]
                pair = (e.node_i,e.node_j) if sig==1 else (e.node_j,e.node_i)
                self.assertEqual(pair,(nodes[i],nodes[i+1]))
                for j,q in enumerate(shifts[key]):
                    winding[j] += sig*q
            self.assertEqual(tuple(winding),(0,0,0))
        self.assertEqual(possible,{False,True})


if __name__ == "__main__":
    unittest.main()
