"""Bounded optional periodic frame AMG: same owner and exact graph identity."""
import unittest
from unittest.mock import patch
import importlib.util
import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.homogenization import (
    homogenize_periodic_frame,PeriodicFrameHomogenization,PeriodicFrameIterativeHomogenization)
from fibernet.sim import _periodic_frame_amg as amg

def fixture(n=3,*,weak=False,reverse=False):
    rng=np.random.default_rng(319)
    xyz=np.indices((n,n,n)).reshape(3,-1).T
    cell=np.eye(3)*n if weak else n*np.array([[1.,.12,.06],[0.,1.,.09],[0.,0.,1.]])
    p=(xyz if weak else xyz+rng.uniform(-.15,.15,xyz.shape))@(cell/n).T
    ix=np.arange(len(xyz)).reshape(n,n,n)
    directions=np.eye(3,dtype=int) if weak else np.array([(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1)])
    records=[];shifts={};materials={}
    for d in directions:
        for i,x in enumerate(xyz):
            q=x+d;j=int(ix[tuple(q%n)]);s=q//n
            L=np.linalg.norm(p[j]+cell@s-p[i]);k=2**55+len(records)
            radius=.0025*L if weak else .045*L*np.exp(rng.uniform(-.1,.1))
            records.append(dict(id=k,node_i=2**54+i,node_j=2**54+j,radius=float(radius)))
            shifts[k]=tuple(map(int,s))
            materials[k]=Material(youngs_modulus=1e6 if weak else float(1e6*np.exp(rng.uniform(-.3,.3))),poissons_ratio=.3)
    nodes=[dict(id=2**54+i,position=x.tolist()) for i,x in enumerate(p)]
    if reverse:nodes.reverse();records.reverse()
    graph=StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=records))
    return graph,cell,shifts,materials

@unittest.skipUnless(importlib.util.find_spec("pyamg"),"optional AMG provider")
class PeriodicFrameAMG(unittest.TestCase):
    def test_direct_parity_and_exact_identity(self):
        g,c,s,m=fixture()
        for beam in ("euler_bernoulli","timoshenko"):
            args=dict(length_unit="m",material_override=m,beam_model=beam)
            d=homogenize_periodic_frame(g,c,s,**args)
            a=homogenize_periodic_frame(g,c,s,solver="amg-cg",**args)
            self.assertIs(type(d),PeriodicFrameHomogenization)
            self.assertIsInstance(a,PeriodicFrameIterativeHomogenization)
            self.assertEqual(a.kinematic_stiffness_rank,6)
            self.assertEqual(a.resolved_principal_modes,6)
            self.assertIsNone(a.scaled_normal_condition_estimate)
            self.assertIsNone(a.principal_mode_roundoff_indicator_Pa)
            self.assertIsNone(a.principal_modes_above_indicator)
            self.assertEqual(a.fluctuation_node_ids,d.fluctuation_node_ids)
            np.testing.assert_allclose(a.stiffness,d.stiffness,rtol=1e-8,atol=1e-8)
            np.testing.assert_allclose(a.translation_fluctuation_m,d.translation_fluctuation_m,rtol=1e-8,atol=1e-10)
            np.testing.assert_allclose(a.rotation_fluctuation_rad,d.rotation_fluctuation_rad,rtol=1e-8,atol=1e-10)
            self.assertLess(max(a.dual_energy_gap_relative,a.dual_energy_identity_relative),2e-9)
            self.assertLess(max(a.dual_equilibrium_force_relative,a.dual_equilibrium_moment_relative),2e-9)
            with self.assertRaises(ValueError):a.stiffness.setflags(write=True)
        g,c,s,m=fixture(reverse=True)
        b=homogenize_periodic_frame(g,c,s,length_unit="m",material_override=m,beam_model="timoshenko",solver="amg-cg")
        np.testing.assert_array_equal(a.stiffness,b.stiffness)
        self.assertEqual(a.fluctuation_node_ids,b.fluctuation_node_ids)

    def test_fail_closed_domains(self):
        g,c,s,m=fixture()
        args=dict(length_unit="m",material_override=m)
        with self.assertRaisesRegex(ValueError,"solver"):
            homogenize_periodic_frame(g,c,s,solver="unknown",**args)
        with self.assertRaisesRegex(ValueError,"only linear mechanical"):
            homogenize_periodic_frame(g,c,s,solver="amg-cg",thermal_expansion_per_K_by_edge_id={},**args)
        with patch.object(amg,"_MAX_EDGES",1):
            with self.assertRaisesRegex(ValueError,"size"):
                homogenize_periodic_frame(g,c,s,solver="amg-cg",**args)
        rank1=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=0,position=[0.,0.,0.]),dict(id=1,position=[.5,0.,0.])],
            edges=[dict(id=2,node_i=0,node_j=1,radius=.025),dict(id=3,node_i=1,node_j=0,radius=.025)]))
        with self.assertRaisesRegex(ValueError,"full-winding"):
            homogenize_periodic_frame(rank1,np.eye(3),{3:(1,0,0)},length_unit="m",material_override=Material(youngs_modulus=1e6,poissons_ratio=.3),solver="amg-cg")
        g,c,s,m=fixture(weak=True)
        with self.assertRaisesRegex(ValueError,"weak direction"):
            homogenize_periodic_frame(g,c,s,length_unit="m",material_override=m,solver="amg-cg")

def test_amg_near_null_modes_respect_fixed_gauge():
    import pytest
    pyamg=pytest.importorskip("pyamg")
    g,c,s,m=fixture()
    captured=[]
    original=pyamg.smoothed_aggregation_solver
    def record(A, *, B, **kwargs):
        captured.append(B.copy())
        return original(A,B=B,**kwargs)
    with patch.object(pyamg, "smoothed_aggregation_solver", side_effect=record):
        homogenize_periodic_frame(g,c,s,length_unit="m",material_override=m,solver="amg-cg")
    assert len(captured)==1
    assert np.count_nonzero(np.all(captured[0]==0,axis=1))==3

if __name__=="__main__":unittest.main(verbosity=2)
