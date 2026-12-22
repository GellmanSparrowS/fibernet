"""Synthetic checks for the opt-in native periodic tangent candidate."""
import importlib.util
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from fibernet.sim.homogenization import solve_periodic_frame_response
from fibernet.core.material import Material
from test_periodic_ge_frame_response import CELL, MODULUS, loops


def run(g, sh, F, cell=CELL, unit="m", tangent=True):
    return solve_periodic_frame_response(g, cell, sh, F, length_unit=unit, subdivisions=2,
        load_steps=12, material_override=Material(youngs_modulus=MODULUS,poissons_ratio=.3),
        return_tangent=tangent)


class OptionalJAX(unittest.TestCase):
    def test_missing_jax(self):
        g,sh=loops()
        with patch.dict(sys.modules, {"jax":None, "fibernet.sim._periodic_ge_tangent":None}):
            # An absent module entry (not an already loaded optional provider).
            sys.modules.pop("fibernet.sim._periodic_ge_tangent")
            with self.assertRaisesRegex(ImportError, "requires optional JAX"):
                run(g,sh,np.eye(3))

    @unittest.skipUnless(importlib.util.find_spec("exudyn"), "optional native backend")
    def test_default_has_no_tangent(self):
        g,sh=loops()
        self.assertIsNone(run(g,sh,np.eye(3),tangent=False).tangent_Pa)


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("exudyn","jax","jaxlib")),
                     "optional native and JAX backends")
class NativeTangent(unittest.TestCase):
    def test_rank_two_all_columns_covariance_and_units(self):
        g,sh=loops()
        F=np.eye(3)+np.array([[.009,.003,.001],[.003,.002,.003],[.001,.003,.007]])
        p=run(g,sh,F);T=p.tangent_Pa
        h=1e-6
        fd=np.stack([(run(g,sh,F+h*H,tangent=False).first_piola_Pa.ravel()-
                      run(g,sh,F-h*H,tangent=False).first_piola_Pa.ravel())/(2*h)
                     for H in np.eye(9).reshape(9,3,3)],axis=1)
        self.assertLess(np.linalg.norm(T-fd)/np.linalg.norm(fd),3e-6)
        n=np.cross(CELL[:,0],CELL[:,1]);n/=np.linalg.norm(n)
        for u in np.eye(3):
            self.assertLess(np.linalg.norm(T@np.outer(u,n).ravel())/np.linalg.norm(T),1e-8)
        with self.assertRaises(ValueError):
            T.setflags(write=True)
        g2,sh2=loops(1e3,True)
        b=run(g2,sh2,F,CELL*1e3,"mm")
        self.assertLess(np.linalg.norm(T-b.tangent_Pa)/np.linalg.norm(T),1e-7)
        Q=Rotation.from_rotvec([.013,-.019,.025]).as_matrix()
        q=run(g,sh,Q@F)
        W=np.kron(Q,np.eye(3))
        self.assertLess(np.linalg.norm(q.tangent_Pa-W@T@W.T)/np.linalg.norm(T),1e-7)
        zero=run(g,sh,np.eye(3));rot=run(g,sh,Q)
        self.assertLess(np.linalg.norm(zero.first_piola_Pa),1e-6)
        self.assertLess(np.linalg.norm(rot.first_piola_Pa),1e-6)
        self.assertLess(np.linalg.norm(rot.tangent_Pa-W@zero.tangent_Pa@W.T)/np.linalg.norm(T),1e-7)


    def test_compressed_micro_saddle_rejects_tangent_only(self):
        g,sh=loops()
        stable=run(g,sh,.999*np.eye(3))
        self.assertTrue(np.isfinite(stable.tangent_Pa).all())
        F=.996*np.eye(3)
        self.assertGreater(run(g,sh,F,tangent=False).strain_energy_J,0.)
        with self.assertRaisesRegex(ValueError, "negative or unresolved periodic micro mode"):
            run(g,sh,F)


    def test_scale_overflow_fails_closed(self):
        from fibernet.sim._periodic_ge_tangent import _norm
        self.assertAlmostEqual(_norm(np.array([1e308,1e308]))/1e308,np.sqrt(2.))
        for raw in (np.array([1.4e308,1.4e308]),np.array([1.,np.nan])):
            with self.assertRaisesRegex(ValueError,"unrepresentable"):
                _norm(raw)
        # Inject finite but unrepresentable derivatives at the actual native
        # endpoint. A NaN/Inf comparison must never turn this into a tangent.
        g,sh=loops()
        def oversized(a,*_):
            n=len(a)
            return np.full(n,1.7e308),np.full((n,12),1.7e308),np.full((n,12,12),1.7e308)
        with patch("fibernet.sim._periodic_ge_tangent.batch",side_effect=oversized):
            with self.assertRaisesRegex(ValueError,"unrepresentable"):
                run(g,sh,np.eye(3))
