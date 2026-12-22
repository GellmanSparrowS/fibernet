"""Geometry/identity invariants and one real finite-K energy/work check."""
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import numpy as np


class PeriodicAxialMaterialTransferExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        examples=Path(__file__).resolve().parents[1]/"examples"
        with patch.object(sys,"path",[str(examples),*sys.path]):
            cls.api=runpy.run_path(str(examples/"periodic_axial_material_transfer.py"))

    def test_identical_members_in_geometry_and_topology_controls(self):
        a=self.api; t=a["selection"].TRUTH; make=a["heldout_cell"]
        x,y,z=make(91,0,t),make(91,1,t),make(127,0,t)
        self.assertNotEqual(x.ids,y.ids)
        self.assertEqual(x.ids,z.ids)
        self.assertFalse(np.array_equal(x.d,z.d))
        for name in ("a","J","nu","mu","_unknown"):
            np.testing.assert_array_equal(getattr(x,name),getattr(z,name))
        keys=set(x.ids)&set(y.ids)
        self.assertEqual(len(keys),18)
        for eid in keys:
            self.assertGreater(eid,2**53)
            i,j=x.ids.index(eid),y.ids.index(eid)
            for name in ("d","a","J","nu","mu","_unknown"):
                np.testing.assert_array_equal(getattr(x,name)[i],getattr(y,name)[j])

    def test_actual_member_oracle_and_macro_work(self):
        a=self.api; t=a["selection"].TRUTH; F=np.eye(3)+.085*a["MIXED"]
        q=a["response"](91,0,t,F)
        self.assertGreater(q[5],0.)
        self.assertGreater(np.min(q[2][4]),1.)
        self.assertLess(a["check_macro_work"](91,0,t,F,q),2e-6)
        self.assertEqual(a["compare"](q,q)[:4],(0.,0.,0.,0.))
