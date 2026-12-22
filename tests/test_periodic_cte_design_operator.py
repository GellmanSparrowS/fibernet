"""Synthetic periodic CTE design checks; no optional solver or private input."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim import _periodic_frame
from fibernet.sim.homogenization import PeriodicThermalDesignOperator, homogenize_periodic_frame


BASE = 2**54 + 91
CELL = np.diag([.9, 1.04, 1.19]) * 1e-3
FRACTIONS = np.array([0., .24, .61, 1.])
RADIUS = 16e-6
MATERIAL = Material(youngs_modulus=2e8, poissons_ratio=.3)


def fixture(dim=3, braces=False, rotation=None, isolated=False):
    rotation = np.eye(3) if rotation is None else rotation
    nodes = [dict(id=BASE, position=[0., 0., 0.])]
    edges = []
    shifts = {}
    for axis in range(dim):
        i = BASE + 1 + 2*axis
        x = rotation @ CELL[:, axis]
        nodes.extend(dict(id=i+k, position=(FRACTIONS[k+1]*x).tolist()) for k in range(2))
        for k,(a,b) in enumerate(zip((BASE,i,i+1),(i,i+1,BASE))):
            eid = BASE + 101 + 3*axis + k
            edges.append(dict(id=eid,node_i=a,node_j=b,radius=RADIUS))
            shifts[eid] = tuple(int(j==axis and k==2) for j in range(3))
    if braces:
        for k,(a,b) in enumerate([(1,3),(3,5),(2,6)]):
            eid = BASE + 120 + k
            edges.append(dict(id=eid,node_i=BASE+a,node_j=BASE+b,radius=RADIUS))
    if isolated:
        nodes.append(dict(id=BASE+10,position=[.0002,.0003,.0004]))
    if not np.array_equal(rotation,np.eye(3)):
        cell = rotation @ CELL
        offsets = {n['id']:np.array([n['id']%3-1,n['id']%5-2,n['id']%7-3]) for n in nodes}
        for n in nodes:
            n['position'] = (np.asarray(n['position'])+cell@offsets[n['id']]).tolist()
        for e in edges:
            a,b = e['node_i'],e['node_j']
            e['node_i'],e['node_j'] = b,a
            shifts[e['id']] = tuple(-np.asarray(shifts.get(e['id'],(0,0,0)))+offsets[b]-offsets[a])
    g = StructureGraph.from_dict(dict(dimension=3,nodes=nodes[::-1],edges=edges[::-1]))
    return g,rotation@CELL,shifts


def evaluate(case, alpha, design=False, model='euler_bernoulli', heterogeneous=False):
    graph,cell,shifts = case
    materials=MATERIAL
    if heterogeneous:
        materials={k:Material(youngs_modulus=1.8e8+2e7*(j%4),poissons_ratio=.23+.04*(j%4))
                   for j,k in enumerate(sorted(graph.edges))}
    return homogenize_periodic_frame(graph,cell,shifts,length_unit='m',material_override=materials,
        beam_model=model,thermal_expansion_per_K_by_edge_id=dict(zip(sorted(graph.edges),alpha)),
        return_cte_design_operator=design)


def change_basis(matrix, Q, engineering=False):
    values=[]
    factor=.5 if engineering else 1.
    for a,b,c,d,e,f in matrix.T:
        W=np.array([[a,f*factor,e*factor],[f*factor,b,d*factor],[e*factor,d*factor,c]])
        W=Q@W@Q.T
        values.append([W[0,0],W[1,1],W[2,2],W[1,2]/factor,W[0,2]/factor,W[0,1]/factor])
    return np.asarray(values).T


class CTEDesignOperator(unittest.TestCase):
    def test_series_winding_and_conditioning_admission(self):
        for dim,rank in [(1,1),(2,3),(3,6)]:
            with self.subTest(dim=dim):
                case=fixture(dim)
                a=np.tile(np.array([-22.,31.,78.])*1e-6,dim)
                result=evaluate(case,a,design=True)
                op=result.cte_design_operator
                self.assertIsInstance(op,PeriodicThermalDesignOperator)
                self.assertEqual(result.mechanical.kinematic_stiffness_rank,rank)
                length=CELL[0,0]*np.diff(FRACTIONS)
                expected=-MATERIAL.youngs_modulus*np.pi*RADIUS**2*length/np.linalg.det(CELL)
                np.testing.assert_allclose(op.constrained_stress_operator_Pa[0,:3],expected,rtol=1e-10)
                np.testing.assert_allclose(op.constrained_stress_operator_Pa@a,
                                           result.constrained_stress_Pa_per_K,atol=2e-10)
                if dim<3:
                    self.assertIsNone(op.stress_free_expansion_operator)
                    self.assertIsNone(op.stress_free_mismatch_gram_Pa)
                else:
                    beta=np.r_[np.repeat(np.diff(FRACTIONS)@a[:3],3),np.zeros(3)]
                    np.testing.assert_allclose(op.stress_free_expansion_operator@a,beta,atol=1e-15)
                    self.assertLess(np.linalg.norm(op.stress_free_mismatch_gram_Pa),1e-20)
        graph,cell,shifts=fixture()
        materials={k:Material(youngs_modulus=1e6 if j>=6 else 1e12,poissons_ratio=.3)
                   for j,k in enumerate(sorted(graph.edges))}
        actual=homogenize_periodic_frame(graph,cell,shifts,length_unit='m',
            material_override=materials, thermal_expansion_per_K_by_edge_id=dict.fromkeys(graph.edges,50e-6),
            return_cte_design_operator=True)
        self.assertEqual(actual.mechanical.kinematic_stiffness_rank,6)
        self.assertIsNotNone(actual.stress_free_expansion_per_K)
        self.assertIsNone(actual.cte_design_operator.stress_free_expansion_operator)
        self.assertIsNone(actual.cte_design_operator.stress_free_mismatch_gram_Pa)
        base=_periodic_frame._factor_residual

        def wide_condition(B0):
            a,lu,_,scale=base(B0)
            return a,lu,1.1e8,scale

        with patch.object(_periodic_frame,'_factor_residual',side_effect=wide_condition):
            self.assertIsNone(evaluate(fixture(),a).cte_design_operator)
            with self.assertRaisesRegex(ValueError,'conditioning'):
                evaluate(fixture(),a,design=True)

    def test_signed_operator_polarization_and_default(self):
        case=fixture(braces=True)
        a=np.linspace(-60.,75.,12)*1e-6
        b=np.roll(a,4)*.6
        default=evaluate(case,a)
        with patch.object(_periodic_frame,'_factor_residual',wraps=_periodic_frame._factor_residual) as factor:
            result=evaluate(case,a,design=True)
        self.assertEqual(factor.call_count,1)
        self.assertIsNone(default.cte_design_operator)
        op=result.cte_design_operator
        self.assertEqual(op.edge_ids,tuple(sorted(case[0].edges)))
        np.testing.assert_array_equal(default.constrained_stress_Pa_per_K,result.constrained_stress_Pa_per_K)
        np.testing.assert_array_equal(default.stress_free_expansion_per_K,result.stress_free_expansion_per_K)
        self.assertEqual(default.stress_free_internal_energy_density_J_per_m3_per_K2,
                         result.stress_free_internal_energy_density_J_per_m3_per_K2)
        S,B,M=op.constrained_stress_operator_Pa,op.stress_free_expansion_operator,op.stress_free_mismatch_gram_Pa
        for v in (S,B,M):
            with self.assertRaises(ValueError):
                v.setflags(write=True)
        for x in (a,b,np.full_like(a,33e-6)):
            r=evaluate(case,x)
            np.testing.assert_allclose(S@x,r.constrained_stress_Pa_per_K,atol=1e-10,rtol=1e-9)
            np.testing.assert_allclose(B@x,r.stress_free_expansion_per_K,atol=1e-16,rtol=1e-9)
            y=x-x.mean()
            self.assertAlmostEqual(.5*y@M@y,r.stress_free_internal_energy_density_J_per_m3_per_K2,places=14)
        energy=lambda x:evaluate(case,x).stress_free_internal_energy_density_J_per_m3_per_K2
        self.assertGreater(energy(a),0.)
        self.assertAlmostEqual(a@M@b,(energy(a+b)-energy(a-b))/2,places=14)

    def test_nearly_uniform_mismatch_energy_is_retained(self):
        case = fixture(braces=True)
        alpha = np.full(12, 50e-6)
        uniform = evaluate(case, alpha, design=True)
        op = uniform.cte_design_operator
        self.assertEqual(uniform.stress_free_internal_energy_density_J_per_m3_per_K2, 0.)
        d = alpha - alpha[0]
        d -= d.mean()
        self.assertEqual(.5*d@op.stress_free_mismatch_gram_Pa@d, 0.)
        for scale in (1e-10, 1e-12, 1e-14, 1e-16):
            with self.subTest(scale=scale):
                a = alpha + scale*np.linspace(-1., 1., len(alpha))
                result = evaluate(case, a)
                total = result.stress_free_internal_energy_density_J_per_m3_per_K2
                self.assertGreater(total, 0.)
                center = a-a[0]
                center -= center.mean()
                predicted = .5*center@op.stress_free_mismatch_gram_Pa@center
                np.testing.assert_allclose(predicted, total, rtol=2e-8, atol=0.)
                # The uniform reference's free strain need not be free for
                # a changed material map. Evaluate the nonzero leakage by
                # the positive completed-square form, never by division
                # by the exact-zero reference energy.
                elastic = 10*(uniform.stress_free_expansion_per_K - result.stress_free_expansion_per_K)
                energy = .5*elastic@result.mechanical.stiffness@elastic + 100*total
                self.assertGreaterEqual(energy, 100*total)

    def test_timoshenko_covariance_and_explicit_refusals(self):
        a=np.linspace(-60.,75.,12)*1e-6
        Q=Rotation.from_rotvec([.23,-.18,.29]).as_matrix()
        args=dict(design=True,model='timoshenko',heterogeneous=True)
        one=evaluate(fixture(braces=True),a,**args).cte_design_operator
        two=evaluate(fixture(braces=True,rotation=Q),a,**args).cte_design_operator
        self.assertEqual(one.edge_ids,two.edge_ids)
        S,B,M=one.constrained_stress_operator_Pa,one.stress_free_expansion_operator,one.stress_free_mismatch_gram_Pa
        np.testing.assert_allclose(two.constrained_stress_operator_Pa,change_basis(S,Q),rtol=1e-8,atol=2e-7)
        np.testing.assert_allclose(two.stress_free_expansion_operator,change_basis(B,Q,True),rtol=1e-8,atol=2e-12)
        np.testing.assert_allclose(two.stress_free_mismatch_gram_Pa,M,rtol=1e-8,atol=2e-7)
        with self.assertRaisesRegex(ValueError,'nonwinding'):
            evaluate(fixture(braces=True,isolated=True),a,**args)
        graph,cell,shifts=fixture()
        with self.assertRaisesRegex(ValueError,'complete thermal map'):
            homogenize_periodic_frame(graph,cell,shifts,length_unit='m',return_cte_design_operator=True)


if __name__=='__main__':
    unittest.main()
