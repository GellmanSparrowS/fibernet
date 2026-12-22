# SPDX-License-Identifier: MIT
"""Guarded straight-interval proof and native high-distortion Gent check."""
import importlib.util
from itertools import permutations, product
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim import tet4_hyperelastic as solver


def _diag_rows(lam,b):
    return np.diag([lam,b,b])[None,:,:]


def _gent_oracle(lam):
    mu=3e6/2.6
    bulk=3e6/1.2
    jm=.08

    def parts(j):
        a,b=lam**2*j**(-2/3),j**(1/3)/lam
        return a,b,a+2*b-3

    q_limit=brentq(lambda j:parts(j)[2]-.999999*jm,1.,lam**3)
    j=brentq(lambda j:bulk*j*(j-1)-mu*(parts(j)[0]-parts(j)[1])/
             (3*(1-parts(j)[2]/jm)),q_limit,lam**3,xtol=1e-14)
    a,b,q=parts(j)
    z=1-q/jm
    W=-.5*mu*jm*np.log(z)+.5*bulk*(j-1)**2
    return (j/lam)**.5,j,mu*(a-b)/(lam*z),W


class SegmentGuard(unittest.TestCase):
    def test_only_unresolved_rows_are_refined(self):
        b0,*_=_gent_oracle(1.275)
        b1,*_=_gent_oracle(1.3)
        fa=np.concatenate((np.eye(3)[None],_diag_rows(1.275,b0),np.eye(3)[None]))
        fb=np.concatenate((np.eye(3)[None],_diag_rows(1.3,b1),np.eye(3)[None]))
        gm=np.array([.08,.08,.6])
        observed=[]
        orig=solver._interval_segment_unresolved

        def collect(*args,**kwargs):
            observed.append(len(args[0]))
            return orig(*args,**kwargs)

        with patch.object(solver,'_interval_segment_unresolved',side_effect=collect):
            solver._verify_segment_domain(fa,fb,gm)
        self.assertTrue(observed)
        self.assertEqual(observed[:2],[3,2])  # all parents, only two children
        with patch.object(solver,'_MAX_SEGMENT_GUARD_WORK',1):
            with self.assertRaisesRegex(ArithmeticError,'Gent domain'):
                solver._verify_segment_domain(fa,fb,gm)
        with patch.object(solver,'_interval_segment_unresolved',side_effect=collect):
            observed.clear()
            solver._verify_segment_domain(fa[:1],fb[:1],gm[:1])
        self.assertEqual(observed,[1])  # a certified parent creates no children

    def test_true_interior_jacobian_and_gent_fail(self):
        fa=np.eye(3)[None]
        with self.assertRaisesRegex(ArithmeticError,'Jacobian'):
            solver._verify_segment_domain(fa,np.diag([-1.,-1.,1.])[None],np.array([np.inf]))
        theta=1.50
        c,s=np.cos(theta),np.sin(theta)
        fb=np.array([[[c,-s,0.],[s,c,0.],[0.,0.,1.]]])
        mid=(fa+fb)*.5
        j=np.linalg.det(mid)[0]
        self.assertGreater(j,solver._MIN_J)
        self.assertGreater(np.sum(mid**2)*j**(-2/3)-3,.08)
        with self.assertRaisesRegex(ArithmeticError,'Gent domain'):
            solver._verify_segment_domain(fa,fb,np.array([.08]))
        # This represented determinant is exactly the strict physical
        # threshold; the LU det can round up and must not certify it.
        threshold=np.diag([1.,1.,solver._MIN_J])[None]
        with self.assertRaisesRegex(ArithmeticError,'Jacobian'):
            solver._verify_segment_domain(threshold,threshold,np.array([np.inf]))
        lo=np.diag([1.,1.,np.nextafter(solver._MIN_J,0.)])[None]
        hi=np.diag([1.,1.,solver._MIN_J+1e-8])[None]
        # An adjacent representable value below the threshold is not
        # rounded into the safe interval, even on the refinement route.
        self.assertTrue(solver._interval_segment_unresolved(lo,lo,hi,hi,np.array([np.inf]))[0][0])
        self.assertFalse(solver._interval_segment_unresolved(hi,hi,hi,hi,np.array([np.inf]))[0][0])


@unittest.skipUnless(importlib.util.find_spec('ngsolve') is not None,'optional NGSolve provider')
class NativeGentSegmentGuard(unittest.TestCase):
    def test_tight_gent_free_lateral_branch_with_coarse_load_path(self):
        X=np.array(list(product(range(2),repeat=3)),float)*[.003,.001,.001]
        ids=np.arange(len(X),dtype=np.uint64)+np.uint64(2**63+91)
        cells=[]
        for order in permutations(range(3)):
            ij=np.zeros(3,int);seq=[0]
            for axis in order:
                ij[axis]=1
                seq.append(np.ravel_multi_index(tuple(ij),(2,2,2)))
            cells.append(seq)
        body=Tet4Bundle(X,np.array(cells),ids,np.arange(6),np.ones(6,int),
                       {1:dict(young_modulus_pa=3e6,poisson_ratio=.30)},'m')
        fixed={int(k):[d for d,v in zip('xyz',p) if v==0] for k,p in zip(ids,X) if np.any(p==0)}
        hold={int(k):{'x':.30*p[0]} for k,p in zip(ids,X) if p[0]>0}
        b,J,P,W=_gent_oracle(1.30)
        for steps in [12,24,48]:
            with self.subTest(steps=steps):
                r=solver.solve_hyperelastic_tet4(body,forces_by_id={},fixed_dofs_by_id=fixed,
                     prescribed_displacements_m_by_id=hold,gent_jm_by_material_id={1:.08},load_steps=steps)
                np.testing.assert_allclose(r.displacement_m,X*[.3,b-1,b-1],atol=2e-13,rtol=2e-9)
                np.testing.assert_allclose(r.jacobian_by_cell,J,rtol=2e-10)
                np.testing.assert_allclose(r.reaction_N[X[:,0]>0,0].sum()/1e-6,P,rtol=2e-10)
                np.testing.assert_allclose(r.strain_energy_J/3e-9,W,rtol=2e-10)


if __name__=='__main__':
    unittest.main()
