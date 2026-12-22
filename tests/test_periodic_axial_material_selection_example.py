"""Fast numerical controls for exact nested NH material selection."""
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import numpy as np


class PeriodicAxialMaterialSelectionExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        example=Path(__file__).resolve().parents[1]/"examples"
        with patch.object(sys,"path",[str(example),*sys.path]):
            cls.api=runpy.run_path(str(example/"periodic_axial_material_selection.py"))

    def test_exact_nh_only_on_unknown_bars(self):
        a=self.api
        base=a["frame"]()
        unknown={base.ids[i] for i in (1,3,5,7)}
        n=a["_NestedCell"](base.graph,base.box,base.shift,base.jm,unknown_ids=unknown,alpha=0.)
        s=np.linspace(1.06,1.27,len(base.ids))
        out=n._lateral(s)
        law=a["free_lateral_batch"]
        u=n._unknown
        np.testing.assert_allclose(out[:,u],law(s[u],3*n.mu[u],n.nu[u],None),rtol=0,atol=0)
        np.testing.assert_allclose(out[:,~u],law(s[~u],3*n.mu[~u],n.nu[~u],n.J[~u]),rtol=0,atol=0)
        limit=a["_NestedCell"](base.graph,base.box,base.shift,base.jm,unknown_ids=unknown,alpha=1e-9)
        np.testing.assert_allclose(limit._lateral(s)[:5],out[:5],rtol=5e-10,atol=0.)

    def test_true_nested_model_on_a_real_loading_state(self):
        a=self.api
        lo,hi=a["measured_path"](.12),a["measured_path"](.30)
        self.assertEqual(len(lo),8)
        self.assertEqual(len(hi),8)
        self.assertEqual([(p,c) for p,s,c in lo],[(p,c) for p,s,c in hi])
        observe=a["observation_model"]()
        theta=a["TRUTH"]
        rows=tuple(("M",.24,k) for k in ("Pxx","d1"))
        gent=observe(theta,rows)
        nh=observe((*theta[:2],0.),rows,6)
        self.assertGreater(gent[0],nh[0])
        self.assertFalse(np.array_equal(gent,nh))
        np.testing.assert_allclose(gent,observe(theta,rows,6),rtol=1e-10)
