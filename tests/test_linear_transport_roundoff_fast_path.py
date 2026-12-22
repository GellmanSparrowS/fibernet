# SPDX-License-Identifier: MIT
"""Accelerated roundoff bounds must match the original scalar implementation."""
from fractions import Fraction
import unittest
from unittest.mock import patch

import numpy as np

from fibernet import StructureGraph
from fibernet.sim import linear_transport as owner
from fibernet.sim import _transport_roundoff as fast


def fixture():
    offset = 2**54
    graph = StructureGraph.from_dict(dict(
        dimension=3,
        nodes=[dict(id=offset+i, position=x) for i,x in enumerate(
            ([0,0,0], [1,.2,.3], [2,.1,-.2], [3,0,0], [3,1,.4]))],
        edges=[dict(id=offset+20+i,node_i=offset+a,node_j=offset+b,radius=.1)
               for i,(a,b) in enumerate(((0,1),(1,2),(0,2),(2,3),(1,4),(3,4)))],
    ))
    return graph, dict(zip(graph.edges,[1.,2.,.4,1.2,.4,0.])), {
        offset:-.4, offset+3:.7, offset+4:.1
    }


class RoundoffFastPath(unittest.TestCase):
    def test_exponent_spread_parity(self):
        if not fast._nearest_arithmetic():
            self.skipTest("ordinary IEEE binary64 nearest arithmetic unavailable")
        rng = np.random.default_rng(203)
        for _ in range(30):
            n, e = 25, 115
            conn = rng.integers(n, size=(e, 2), dtype=np.int64)
            g = np.ldexp(rng.uniform(.5, 1., e), rng.integers(-30, 30, e))
            g[::7] = 0.
            v = np.ldexp(rng.uniform(-1., 1., n), rng.integers(-180, 180, n))
            dv = v[conn[:,0]]-v[conn[:,1]]
            q = g*dv
            args = (conn,g,v,dv,q,1e-10,0.)
            with self.subTest(case=_):
                np.testing.assert_array_equal(fast._vector_roundoff_budget(*args),
                                              owner._scalar_roundoff_budget(*args))

    def test_complete_public_outputs_and_original_rejections(self):
        graph, g, bc = fixture()
        def run():
            return owner.solve_linear_transport(graph,g,bc,length_unit="m").to_dict()
        want = run()
        with patch.object(fast,"_BINARY64",False):
            self.assertEqual(want,run())
        conductances = [float('inf'),-1.,Fraction(1,10**400)]
        for value in conductances:
            modified = dict(g)
            modified[next(iter(modified))] = value
            for reference in (False,True):
                with patch.object(fast,"_BINARY64",reference and fast._BINARY64):
                    with self.assertRaises(ValueError):
                        owner.solve_linear_transport(graph,modified,bc,length_unit="m")
        solve = owner.spsolve
        def corrupted(*args,**kwargs):
            out = solve(*args,**kwargs)
            out[0] += 5e-7
            return out
        with patch.object(owner,"spsolve",corrupted):
            with self.assertRaisesRegex(owner.TransportSolveError,"node-local current conservation"):
                run()
            with patch.object(fast,"_BINARY64",False):
                with self.assertRaisesRegex(owner.TransportSolveError,"node-local current conservation"):
                    run()

    def test_exceptional_operands_fall_back(self):
        conn = np.array([[0,1]],dtype=np.int64)
        g, v, x = np.ones(1), np.array([0.,1.]), np.ones(1)
        args = (conn,g,v,x,x,1e-10,0.)
        with patch.object(fast,"_BINARY64",False):
            with self.assertRaises(fast._ScalarFallback):
                fast._vector_roundoff_budget(*args)
        for dg, dx in ((1e-295,1e-295),(-0.,np.inf),(1.,np.finfo(float).max)):
            with self.assertRaises(fast._ScalarFallback):
                fast._vector_roundoff_budget(conn,np.array([dg]),v,x,np.array([dx]),1e-10,0.)
        # Accepted scalar fallback on machines supporting gradual underflow:
        # finite, normal transport fields whose ULP is itself subnormal.
        graph, conductance, bc = fixture()
        small = {k:v*1e-295 for k,v in conductance.items()}
        try:
            base = owner.solve_linear_transport(graph,small,bc,length_unit="m").to_dict()
        except owner.TransportSolveError as exc:
            if "subnormal roundoff arithmetic is unavailable" not in str(exc):
                raise
            self.skipTest("gradual underflow unavailable")
        with patch.object(fast,"_BINARY64",False):
            self.assertEqual(base,owner.solve_linear_transport(graph,small,bc,length_unit="m").to_dict())
