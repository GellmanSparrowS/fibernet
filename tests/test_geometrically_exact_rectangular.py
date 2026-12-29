"""Oriented rectangular geometry, independent beam controls and invariants."""
import importlib.util
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.geometrically_exact import (
    solve_geometrically_exact_frame_3d,
)

from fibernet.sim.sections import RectangularBeamSection

E = 2e9
NU = .3
G = E/(2*(1+NU))
L = .05
WIDTH = .0012
DEPTH = .008
A = WIDTH*DEPTH
IY = WIDTH*DEPTH**3/12
IZ = DEPTH*WIDTH**3/12
BASE = 2**53 + 201

def beam(Q=np.eye(3), scale=1., reverse=False, radius=.002):
    ids = [BASE, BASE+1]
    return StructureGraph.from_dict(dict(dimension=3,
        nodes=[dict(id=k,position=(Q@np.array([x,0.,0.])*scale).tolist()) for k,x in zip(ids,[0,L])],
        edges=[dict(id=BASE+2,node_i=ids[int(reverse)],node_j=ids[1-int(reverse)],
                    radius=radius*scale)]))

class TestSectionInputs(unittest.TestCase):
    def test_immutable_validated_orientation(self):
        a = [0.,2.,0.]
        sec = RectangularBeamSection(WIDTH,DEPTH,a)
        a[1]=0
        self.assertEqual(sec.local_y_direction,(0.,1.,0.))
        for w,d,v in [(True,DEPTH,[0,1,0]),(0,DEPTH,[0,1,0]),
                      (WIDTH,float('nan'),[0,1,0]),(WIDTH,DEPTH,[0,0,0]),
                      (WIDTH,DEPTH,[0,True,0]),(WIDTH,DEPTH,[0,1])]:
            with self.subTest(w=w,d=d,v=v), self.assertRaises(ValueError):
                RectangularBeamSection(w,d,v)

@unittest.skipUnless(importlib.util.find_spec("exudyn"),"optional native backend")
class TestRectangularNative(unittest.TestCase):
    def solve(self,g,section,**kw):
        return solve_geometrically_exact_frame_3d(g,length_unit=kw.pop("length_unit","m"),
            fixed_node_ids=[BASE],material_override=Material(youngs_modulus=E,poissons_ratio=NU),
            section_override={BASE+2:section},subdivisions=kw.pop("subdivisions",8),load_steps=16,**kw)

    def test_weak_strong_bending_and_roll(self):
        F = 3*E*IZ/L**3*5e-6
        for axis in (1,2):
            for y in (np.eye(3)[1],np.eye(3)[2]):
                weak = axis == np.argmax(abs(y))
                I = IZ if weak else IY
                expected = F*L**3/(3*E*I)+F*L/((5/6)*G*A)
                a=self.solve(beam(),RectangularBeamSection(WIDTH,DEPTH,y),
                             forces_by_id={BASE+1:np.eye(3)[axis]*F})
                delta=a.displacements_m[a.node_ids.index(BASE+1)]
                self.assertAlmostEqual(delta[axis]/expected,1.,delta=.006)
                np.testing.assert_allclose(a.reaction_forces_N[a.node_ids.index(BASE)],-np.eye(3)[axis]*F,atol=1e-9)
                self.assertAlmostEqual(a.strain_energy_J/(.5*F*delta[axis]),1.,delta=1e-5)

    def test_rectangular_pure_moment_and_torsion(self):
        sec=RectangularBeamSection(WIDTH,DEPTH,[0,1,0])
        # Constant curvature in one principal plane, exact nonlinear circle.
        for axis,I in ((1,IY),(2,IZ)):
            angle=.13
            M=E*I*angle/L
            a=self.solve(beam(),sec,moments_by_id={BASE+1:np.eye(3)[axis]*M})
            tip=np.array([L,0.,0.])+a.displacements_m[a.node_ids.index(BASE+1)]
            expected=L*np.array([np.sin(angle)/angle,0.,0.])
            expected[3-axis]=(-1 if axis==1 else 1)*L*(1-np.cos(angle))/angle
            np.testing.assert_allclose(tip,expected,rtol=1e-6,atol=1e-8*L)
            self.assertAlmostEqual(a.strain_energy_J/(E*I*angle**2/(2*L)),1.,delta=1e-6)
        # Independent long-series evaluation of elastic torsion energy.
        j=DEPTH*WIDTH**3/3*(1-192*WIDTH/(np.pi**5*DEPTH)*sum(
            np.tanh(n*np.pi*DEPTH/(2*WIDTH))/n**5 for n in range(1,2001,2)))
        angle=.15; M=G*j*angle/L
        a=self.solve(beam(),sec,moments_by_id={BASE+1:[M,0,0]})
        self.assertAlmostEqual(a.strain_energy_J/(M*angle/2),1.,delta=1e-6)
        self.assertAlmostEqual(a.edge_strain_energy[BASE+2].torsion_J/a.strain_energy_J,1.,delta=1e-8)

    def test_coordinate_units_edge_reversal_and_radius_independence(self):
        load=np.array([.001,.02,-.01])
        a=self.solve(beam(),RectangularBeamSection(WIDTH,DEPTH,[0,1,0]),
                     forces_by_id={BASE+1:load})
        Q=Rotation.from_rotvec([.21,.39,-.25]).as_matrix()
        b=self.solve(beam(Q,1000,True,.0007),RectangularBeamSection(WIDTH,DEPTH,Q[:,1]),
                forces_by_id={BASE+1:Q@load},length_unit="mm")
        np.testing.assert_allclose(b.displacements_m,a.displacements_m@Q.T,rtol=3e-6,atol=1e-12)
        np.testing.assert_allclose(b.reaction_forces_N,a.reaction_forces_N@Q.T,atol=1e-9)
        np.testing.assert_allclose(b.reaction_moments_Nm,a.reaction_moments_Nm@Q.T,atol=1e-10)
        self.assertAlmostEqual(a.strain_energy_J/b.strain_energy_J,1.,delta=3e-6)

    def test_equivalent_native_chart_preserves_requested_section_fields(self):
        Q=Rotation.from_rotvec([0.,np.pi/2,0.]).as_matrix()
        F=np.array([.001,.02,-.01])
        a=self.solve(beam(),RectangularBeamSection(WIDTH,DEPTH,[0,1,0]),forces_by_id={BASE+1:F})
        b=self.solve(beam(Q),RectangularBeamSection(WIDTH,DEPTH,Q[:,1]),forces_by_id={BASE+1:Q@F})
        np.testing.assert_allclose(b.displacements_m,a.displacements_m@Q.T,rtol=3e-6,atol=1e-12)
        a_fields=a.edge_section_fields[BASE+2];b_fields=b.edge_section_fields[BASE+2]
        for name in ("strain_local","curvature_change_local_per_m","force_local_N","moment_local_Nm"):
            np.testing.assert_allclose(getattr(a_fields,name),getattr(b_fields,name),rtol=2e-5,atol=1e-9)
        self.assertAlmostEqual(a.strain_energy_J/b.strain_energy_J,1.,delta=1e-6)

    def test_reject_wrong_edge_curved_parallel_and_invalid_size(self):
        g=beam()
        a=RectangularBeamSection(WIDTH,DEPTH,[0,1,0])
        for override in ({BASE+10:a},{float(BASE+2):a},a,{BASE+2:"rect"}):
            with self.assertRaises(ValueError):
                solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[BASE],
                                                   section_override=override)
        with self.assertRaisesRegex(ValueError,"parallel"):
            self.solve(g,RectangularBeamSection(WIDTH,DEPTH,[1,0,0]))
        with self.assertRaisesRegex(ValueError,"near-parallel"):
            self.solve(g,RectangularBeamSection(WIDTH,DEPTH,[1.,1e-10,0.]))
        with self.assertRaisesRegex(ValueError,"slender rectangular"):
            self.solve(g,RectangularBeamSection(WIDTH,L,[0,1,0]))
        data=g.to_dict();data["edges"][0]["internal_points"]=[[.025,.002,0]]
        with self.assertRaisesRegex(ValueError,"explicit reference_tolerance"):
            self.solve(StructureGraph.from_dict(data),a)

@unittest.skipUnless(importlib.util.find_spec("exudyn"),"optional native backend")
class TestPeriodicRectangularNative(unittest.TestCase):
    @staticmethod
    def fixture(*,reverse=False,unit_scale=1.,images=None,Q=np.eye(3)):
        p=np.asarray(list(np.ndindex(2,2,2)),float)
        # Coordinate-gauge shifts do not change physical member directions.
        C=2*Q
        rows={tuple(v):i for i,v in enumerate(p)}
        if images is None: images=np.zeros((len(p),3),int)
        physical=p@Q.T + images@C.T
        nodes=[dict(id=BASE+i,position=(x*unit_scale).tolist()) for i,x in enumerate(physical)]
        edges=[];shifts={};sections={}
        for i,x in enumerate(p.astype(int)):
            for axis,v in enumerate(np.eye(3,dtype=int)):
                dest=x+v;j=rows[tuple(dest%2)]
                key=BASE+100+len(edges)
                sh=dest//2+images[i]-images[j]
                # At axis z use y, not x, for a chart-safe principal orientation.
                y=Q[:,(1,2,1)[axis]]
                sections[key]=RectangularBeamSection(.015,.08,y)
                edges.append(dict(id=key,node_i=BASE+(j if reverse else i),node_j=BASE+(i if reverse else j),
                                  radius=.02*unit_scale))
                shifts[key]=tuple(map(int,-sh if reverse else sh))
        if reverse: nodes.reverse();edges.reverse()
        return StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=edges)),C*unit_scale,shifts,sections

    @staticmethod
    def solve(fixture,eps,unit="m",tangent=False,sub=4):
        from fibernet.sim.geometrically_exact import solve_periodic_geometrically_exact_frame_3d
        graph,C,shifts,sections=fixture
        return solve_periodic_geometrically_exact_frame_3d(graph,C,shifts,length_unit=unit,
               macro_strain=eps,material_override=Material(youngs_modulus=E,poissons_ratio=NU),
               section_override=sections,subdivisions=sub,load_steps=16,tangent_diagnostic=tangent)

    def test_shared_linear_section_contract_and_small_strain(self):
        from fibernet.sim.homogenization import homogenize_periodic_frame
        fixture=self.fixture()
        graph,C,shifts,sections=fixture
        kw=dict(length_unit="m",material_override=Material(youngs_modulus=E,poissons_ratio=NU),
                beam_model="timoshenko",section_override=sections)
        a=homogenize_periodic_frame(graph,C,shifts,**kw)
        self.assertAlmostEqual(a.stiffness[0,0]/(E*.015*.08),1.,delta=1e-8)
        eps=np.array([1.,.5,.3,.2,-.1,.2])*1e-4
        b=self.solve(fixture,eps,tangent=True,sub=8)
        self.assertLess(np.linalg.norm(b.macro_stress_Pa-a.stiffness@eps)/np.linalg.norm(a.stiffness@eps),.005)
        # Isotropic uniform axial expansion is stress-free with any section.
        th=homogenize_periodic_frame(graph,C,shifts,**kw,
            thermal_expansion_per_K_by_edge_id={k:1e-4 for k in sections})
        np.testing.assert_allclose(th.mechanical.stiffness,a.stiffness,rtol=1e-12,atol=1e-8)
        np.testing.assert_allclose(th.stress_free_expansion_per_K,[1e-4,1e-4,1e-4,0,0,0],rtol=1e-8,atol=1e-11)
        self.assertLess(abs(th.stress_free_internal_energy_density_J_per_m3_per_K2),1e-10)
        with self.assertRaises(ValueError):
            homogenize_periodic_frame(graph,C,shifts,length_unit="m",section_override={-1:next(iter(sections.values()))})

    def test_axial_and_independent_tangent(self):
        fixture=self.fixture()
        eps=1e-4
        a=self.solve(fixture,[eps,0,0,0,0,0],tangent=True)
        expected=E*.015*.08
        self.assertAlmostEqual(a.macro_stress_Pa[0]/(expected*eps),1.,delta=1e-8)
        self.assertAlmostEqual(a.strain_energy_J/(.5*8*expected*eps**2),1.,delta=1e-8)
        self.assertLess(a.work_relative_error,1e-7)
        self.assertIsNotNone(a.tangent_stiffness_Pa)
        self.assertAlmostEqual(a.tangent_stiffness_Pa[0,0]/expected,1.,delta=1e-8)
        # Tangent check on an off-axis mixed rectangular cell.
        base=np.array([.001,.0005,.0003,.0002,-.0001,.0002])
        a=self.solve(fixture,base,tangent=True,sub=2)
        self.assertIsNotNone(a.tangent_stiffness_Pa)
        h=np.eye(6)[5]*1e-6
        b=(self.solve(fixture,base+h,sub=2).macro_stress_Pa-
           self.solve(fixture,base-h,sub=2).macro_stress_Pa)/(2e-6)
        self.assertLess(np.linalg.norm(b-a.tangent_stiffness_Pa[:,5])/np.linalg.norm(b),1e-5)

    def test_periodic_gauge_edge_reversal_and_units(self):
        eps=[.001,.0005,.0003,.0002,-.0001,.0002]
        a=self.solve(self.fixture(),eps,sub=2)
        b=self.solve(self.fixture(reverse=True,unit_scale=1000,
                   images=np.random.default_rng(19).integers(-2,3,(8,3))),eps,unit="mm",sub=2)
        np.testing.assert_allclose(a.macro_stress_Pa,b.macro_stress_Pa,rtol=1e-7,atol=1e-6)
        self.assertAlmostEqual(a.strain_energy_J/b.strain_energy_J,1.,delta=1e-8)

    def test_rotated_periodic_tensor_covariance_with_chart_permutation(self):
        Q=Rotation.from_rotvec([0,np.pi/2,0]).as_matrix()
        eps=np.array([.001,.0005,.0003,.0002,-.0001,.0002])
        def tensor(v,engineering):
            c=.5 if engineering else 1.
            x,y,z,yz,xz,xy=v
            return np.array([[x,c*xy,c*xz],[c*xy,y,c*yz],[c*xz,c*yz,z]])
        def voigt(M,engineering):
            c=2. if engineering else 1.
            return np.array([M[0,0],M[1,1],M[2,2],c*M[1,2],c*M[0,2],c*M[0,1]])
        a=self.solve(self.fixture(),eps,tangent=True,sub=2)
        b=self.solve(self.fixture(Q=Q),voigt(Q@tensor(eps,True)@Q.T,True),tangent=True,sub=2)
        self.assertAlmostEqual(a.strain_energy_J/b.strain_energy_J,1.,delta=1e-8)
        np.testing.assert_allclose(b.macro_stress_Pa,voigt(Q@tensor(a.macro_stress_Pa,False)@Q.T,False),rtol=1e-7,atol=1e-6)
        self.assertIsNotNone(a.tangent_stiffness_Pa)
        self.assertIsNotNone(b.tangent_stiffness_Pa)
        for v in np.eye(6):
            actual=b.tangent_stiffness_Pa@voigt(Q@tensor(v,True)@Q.T,True)
            expected=voigt(Q@tensor(a.tangent_stiffness_Pa@v,False)@Q.T,False)
            self.assertLess(np.linalg.norm(actual-expected)/np.linalg.norm(expected),1e-6)
