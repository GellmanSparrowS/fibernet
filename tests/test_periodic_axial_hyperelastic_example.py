"""Synthetic source-example checks using only core FiberNet/NumPy/SciPy."""
from collections import defaultdict
from pathlib import Path
import runpy
import unittest

import numpy as np


class PeriodicAxialHyperelasticExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        example = Path(__file__).resolve().parents[1] / "examples" / "periodic_axial_hyperelastic.py"
        cls.api = runpy.run_path(str(example))

    def test_scalar_constitutive_derivatives_and_rest_tangent(self):
        law = self.api["free_lateral_batch"]
        E = np.array([1.2e6, 3e6, 4.5e7])
        nu = [.05, .31, .499]
        Jm = [.45, .9, 1.9]
        cases = np.array([1.07, 1.23, 1.31])
        h = 2e-6
        for jm in (None, Jm):
            U, P, K, J, z, residual = law(np.ones(3), E, nu, jm)
            np.testing.assert_array_equal(U, np.zeros(3))
            np.testing.assert_array_equal(P, np.zeros(3))
            np.testing.assert_allclose(K, E, rtol=4e-15)
            W, P, K, J, z, residual = law(cases, E, nu, jm)
            plus = law(cases+h, E, nu, jm)
            minus = law(cases-h, E, nu, jm)
            np.testing.assert_allclose((plus[0]-minus[0])/(2*h), P, rtol=1e-8)
            np.testing.assert_allclose((plus[1]-minus[1])/(2*h), K, rtol=1e-8)
            self.assertLess(np.linalg.norm(residual/E, np.inf), 1e-10)

    def test_tensile_network_macro_work_tangent_and_inventory(self):
        a,b = self.api["material_layouts"]()
        def inventory(net):
            out = defaultdict(float)
            for e,n,j,A,L in zip(net.mu, net.nu, net.J, net.a, net.L):
                out[(e,n,j,A,L)] += A*L
            return out
        self.assertEqual(inventory(a),inventory(b))
        S = self.api["MIXED_MODE"]
        F = np.eye(3)+.24*S
        ua,qa,_ = a.equilibrate(F,"finite_gent")
        _,qb,_ = b.equilibrate(F,"finite_gent")
        f0 = np.linalg.norm(qa[5],axis=1)
        f1 = np.linalg.norm(qb[5],axis=1)
        self.assertGreater(min(qa[4]),1.)
        self.assertGreater(np.min(np.linalg.eigvalsh(qa[3])),0.)
        self.assertLess(np.linalg.norm(qa[2]),1e-12)
        self.assertGreater(max(abs(f0-f1)),1e-3)
        self.assertLess(np.linalg.norm(qa[1]-qb[1])/np.linalg.norm(qa[1]),1e-3)
        h=2e-6
        for D in (S, np.eye(3)):
            minus,plus=(a.equilibrate(F+s*h*D,"finite_gent")[1] for s in (-1,1))
            work=(plus[0]-minus[0])/(2*h*a.v)
            self.assertLess(abs(work/np.sum(qa[1]*D)-1.),1e-8)
            T=a.directional_tangent(F,ua,D,"finite_gent")
            np.testing.assert_allclose((plus[1]-minus[1])/(2*h), T, rtol=3e-7, atol=1e-6)
        h=1e-6
        _,z,_=a.equilibrate(np.eye(3)+h*S,"finite_gent")
        owner=self.api["homogenize_periodic_truss"]
        C=owner(a.graph,a.box,a.EA,a.shift,length_unit=a.unit).stiffness
        v=np.array([S[0,0],S[1,1],S[2,2],2*S[1,2],2*S[0,2],2*S[0,1]])
        predicted=C@v
        p=z[1]/h
        measured=np.array([p[0,0],p[1,1],p[2,2],p[1,2],p[0,2],p[0,1]])
        self.assertLess(np.linalg.norm(measured-predicted)/np.linalg.norm(predicted),2e-6)

    def test_invalid_inputs_refuse_before_casts(self):
        law=self.api["free_lateral_batch"]
        for args in ((True,3e6,.3),([],3e6,.3),(1.1,True,.3),(1.1,3e6,True),
                     (1.1,3e6,.3,True),(1.1,10**500,.3),(1.1,3e6,.3,[])):
            with self.subTest(args=str(args)[0:70]), self.assertRaises(ValueError):
                law(*args)
        hidden_mask=np.ma.array([1.1],mask=True)
        object_cells=np.empty((1,),dtype=object)
        object_cells[0]=hidden_mask
        cyclic=[]
        cyclic.append(cyclic)
        for invalid in ([[hidden_mask]],[object_cells],cyclic,[1.] * 4097):
            with self.assertRaises(ValueError):
                law(invalid,1e6,.3)
        # Numeric lists, actual arrays and object arrays of real scalar cells
        # are still supported, without casting away hidden array objects.
        for value in ([[1.1]],np.array([[1.1]]),np.array([[1.1]],dtype=object)):
            self.assertGreater(law(value,1e6,.3)[0][0,0],0.)
        make=self.api["frame"]; N=self.api["Network"]
        n=make(); eid=n.ids[0]
        for kwargs in ({"nstep":0},{"nstep":False},{"kind":"unknown"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                n.equilibrate(np.eye(3),**kwargs)
        with self.assertRaisesRegex(ValueError,"tensile"):
            n.equilibrate(np.eye(3)*.99,"finite_gent")
        for shift in (True,1.,10**501,np.int64(-2**63)):
            with self.assertRaises(ValueError):
                N(n.graph,n.box,{eid:(shift,0,0)},n.jm)
        for j in (True,0.,10**500):
            with self.assertRaises(ValueError):
                N(n.graph,n.box,n.shift,{**n.jm,eid:j})
        with self.assertRaises(ValueError):
            N(n.graph,n.box,{float(eid):(0,0,0)},n.jm)
        with self.assertRaises(ValueError):
            N(n.graph,n.box,n.shift,{k:v for k,v in n.jm.items() if k!=eid})
        for label in ("zero length","anisotropic"):
            g=make()
            edge=g.graph.edges[eid]
            if label=="zero length":
                g.graph.nodes[edge.node_j].position=g.graph.nodes[edge.node_i].position.copy()
            else:
                M=self.api["Material"]
                edge.material=M(stiffness_tensor=np.eye(6))
            with self.subTest(label=label),self.assertRaises(ValueError):
                N(g.graph,g.box,g.shift,g.jm)
