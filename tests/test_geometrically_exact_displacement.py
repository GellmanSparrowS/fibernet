"""Prescribed translation controls on the existing native frame owner."""
import importlib.util
import unittest
import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d
@unittest.skipUnless(importlib.util.find_spec("exudyn"),"optional Exudyn backend")
class TestImposedDisplacement(unittest.TestCase):
    def setUp(self):
        self.a,self.b=2**54+11,2**54+21
        self.edge=2**55+15
        self.L,self.r,self.E=.01,1e-5,2e9
        self.g=StructureGraph.from_dict(dict(dimension=3,
            nodes=[dict(id=self.a,position=[0,0,0]),dict(id=self.b,position=[self.L,0,0])],
            edges=[dict(id=self.edge,node_i=self.a,node_j=self.b,radius=self.r)]))
    def run_frame(self,**kw):
        return solve_geometrically_exact_frame_3d(self.g,length_unit='m',fixed_node_ids=[self.a],
          material_override=Material(youngs_modulus=self.E),subdivisions=8,load_steps=20,**kw)
    def test_axial_drive_work_and_reaction(self):
        delta=1e-5;r=self.run_frame(prescribed_displacements_m_by_id={self.b:[delta,0,0]})
        i=r.node_ids.index(self.b);force=self.E*np.pi*self.r**2*delta/self.L
        np.testing.assert_allclose(r.displacements_m[i],[delta,0,0],atol=1e-14)
        np.testing.assert_allclose(r.reaction_forces_N[i],[force,0,0],rtol=1e-7,atol=1e-16)
        self.assertAlmostEqual(r.prescribed_work_J/(.5*force*delta),1.,places=7)
        self.assertAlmostEqual(r.strain_energy_J/(.5*force*delta),1.,places=7)
        np.testing.assert_allclose(r.reaction_forces_N.sum(axis=0),0,atol=1e-14)
    def test_bending_rotation_controls(self):
        delta=1e-6;pf={self.b:[0,delta,0]}
        r=self.run_frame(prescribed_displacements_m_by_id=pf)
        c=self.run_frame(prescribed_displacements_m_by_id=pf,fixed_rotation_node_ids=[self.b])
        i=r.node_ids.index(self.b)
        self.assertGreater(c.reaction_forces_N[i,1]/r.reaction_forces_N[i,1],3.9)
        self.assertLess(c.reaction_forces_N[i,1]/r.reaction_forces_N[i,1],4.1)
        self.assertAlmostEqual(np.linalg.norm(r.reaction_moments_Nm[i]),0.,places=15)
        self.assertGreater(abs(c.reaction_moments_Nm[i,2]),0)
        self.assertLess(abs(r.prescribed_work_J/r.strain_energy_J-1),1e-4)
        self.assertLess(abs(c.prescribed_work_J/c.strain_energy_J-1),1e-4)
    def test_controls_conflicts_fail_closed(self):
        with self.assertRaises(ValueError):self.run_frame(prescribed_displacements_m_by_id={self.a:[0,0,0]})
        with self.assertRaises(ValueError):self.run_frame(prescribed_displacements_m_by_id={self.b:[1e-6,0,0]},fixed_rotation_node_ids=[self.a])
        with self.assertRaises(ValueError):self.run_frame(prescribed_displacements_m_by_id={self.b:[1e-6,0,0]},forces_by_id={self.b:[1e-6,0,0]})
        for bad in (True,[1,2],[1,2,np.nan]):
          with self.assertRaises((ValueError,TypeError)):self.run_frame(prescribed_displacements_m_by_id={self.b:bad})
        with self.assertRaisesRegex(ValueError,"outside bounded pilot"):self.run_frame(prescribed_displacements_m_by_id={self.b:[self.L*.16,0,0]})
        r=self.run_frame();self.assertIsNone(r.prescribed_work_J)

    def test_curved_two_tip_work_and_energy_derivative(self):
        points=.01*np.array([(0,0,0),(1,0,0),(1.8,.45,.2),(1.7,-.5,.3),(2.5,.30,.5),(2.35,-.4,.75)])
        pairs=[(0,1),(1,2),(1,3),(2,4),(3,5),(2,3),(4,5),(2,5)]
        ids=[2**54+21+i for i in range(len(points))]
        edges=[];materials={}
        for k,(a,b) in enumerate(pairs):
            p,q=points[[a,b]];dv=q-p;L=np.linalg.norm(dv);d=dv/L
            e=np.eye(3)[np.argmin(abs(d))];x=e-d*(e@d);x/=np.linalg.norm(x);y=np.cross(d,x)
            t=np.array([.20,.47,.79])[:,None]
            curve=p+t*dv+L*(.11*np.sin(np.pi*t)*x+(.03+.01*k)*np.sin(2*np.pi*t)*y)
            eid=2**55+201+k
            edges.append(dict(id=eid,node_i=ids[a],node_j=ids[b],radius=3e-5*(1+.08*k),internal_points=curve.tolist()))
            materials[eid]=Material(youngs_modulus=1e9*(.5+.2*k))
        g=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=i,position=p.tolist()) for i,p in zip(ids,points)],edges=edges))
        u=np.array([.0001,.0002,.0005]);v=np.array([-.0001,-.0001,.0004])
        load=np.array([1e-6,-2e-6,3e-6])
        def run(factor,steps,mixed=False):
            return solve_geometrically_exact_frame_3d(g,length_unit='m',fixed_node_ids=ids[:1],
              subdivisions=1,load_steps=steps,reference_tolerance_m=1e-6,material_override=materials,
              forces_by_id={ids[3]:factor*load} if mixed else None,
              prescribed_displacements_m_by_id={ids[4]:factor*u,ids[5]:factor*v})
        r=run(1.,40);q=run(1.,80);low=run(1.-1e-4,40);high=run(1.+1e-4,40)
        a,b=(r.node_ids.index(k) for k in ids[4:6])
        drive=r.reaction_forces_N[a]@u+r.reaction_forces_N[b]@v
        centered=(high.strain_energy_J-low.strain_energy_J)/(2e-4)
        self.assertLess(abs(centered/drive-1),1e-6)
        np.testing.assert_allclose(q.strain_energy_J,r.strain_energy_J,rtol=1e-7)
        np.testing.assert_allclose(q.reaction_forces_N,r.reaction_forces_N,rtol=1e-7,atol=1e-13)
        err=lambda z:abs(z.prescribed_work_J/z.strain_energy_J-1)
        self.assertLess(err(q),.35*err(r))
        self.assertGreaterEqual(sum(len(z.initial_segment_arc_lengths_m) for z in r.edge_geometry.values()),64)
        c,d=run(1.,40,True),run(1.,80,True)
        lo,hi=run(1.-1e-4,40,True),run(1.+1e-4,40,True)
        frow=c.node_ids.index(ids[3])
        drive=c.reaction_forces_N[a]@u+c.reaction_forces_N[b]@v
        localderivative=(hi.displacements_m[frow]-lo.displacements_m[frow])/(2e-4)
        derivative=(hi.strain_energy_J-lo.strain_energy_J)/(2e-4)
        np.testing.assert_allclose(drive+load@localderivative,derivative,rtol=1e-6)
        err_mix=lambda z:abs((z.prescribed_work_J+z.applied_force_work_J)/z.strain_energy_J-1)
        self.assertLess(err_mix(d),.35*err_mix(c))
        # Work is a trapezoidal quadrature, not an equilibrium residual.
        # Its step-halving extrapolation should recover the stored energy.
        wc=c.prescribed_work_J+c.applied_force_work_J
        wd=d.prescribed_work_J+d.applied_force_work_J
        self.assertLess(abs((4*wd-wc)/(3*d.strain_energy_J)-1),1e-6)
        self.assertLess(err_mix(d),1e-4)
        self.assertGreater(abs(d.applied_force_work_J/d.strain_energy_J),1e-4)
        np.testing.assert_allclose(d.reaction_forces_N.sum(0)+load,0.,atol=1e-11)
        np.testing.assert_allclose(d.strain_energy_J,c.strain_energy_J,rtol=1e-7)

    def test_two_tip_rotation_and_unit_covariance(self):
        from scipy.spatial.transform import Rotation
        ids=[2**54+10,2**54+12,2**54+14,2**54+18]; eids=[2**55+11,2**55+19,2**55+15]
        X=np.array([[0,0,0],[.007,0,0],[.014,.004,.001],[.014,-.003,.002]])
        pairs=[(0,1),(1,2),(1,3)]
        d={ids[2]:np.array([1e-5,2e-5,-1e-5]),ids[3]:np.array([-.5e-5,1.5e-5,2e-5])}
        mat={e:Material(youngs_modulus=1e9*(1+.2*k),poissons_ratio=.3) for k,e in enumerate(eids)}
        Q=Rotation.from_rotvec([.4,-.7,.3]).as_matrix();out=[]
        for unit,scale,R,origin in [('m',1,np.eye(3),np.zeros(3)),('mm',1000,Q,np.array([.1,-.2,.3]))]:
            pos=(X@R.T+origin)*scale
            data=dict(dimension=3,nodes=[dict(id=i,position=p.tolist()) for i,p in zip(ids,pos)][::-1],
                edges=[dict(id=e,node_i=ids[a],node_j=ids[b],radius=.00015*(1+.12*k)*scale) for k,(e,(a,b)) in enumerate(zip(eids,pairs))][::-1])
            g=StructureGraph.from_dict(data)
            for steps in (40,80):
                r=solve_geometrically_exact_frame_3d(g,length_unit=unit,fixed_node_ids=[ids[0]],material_override=mat,subdivisions=8,load_steps=steps,
                     prescribed_displacements_m_by_id={k:R@v for k,v in d.items()},fixed_rotation_node_ids=[ids[2]])
                order=[r.node_ids.index(k) for k in ids]
                u=r.displacements_m[order]@R; f=r.reaction_forces_N[order]@R; m=r.reaction_moments_Nm[order]@R
                err=abs(r.prescribed_work_J/r.strain_energy_J-1)
                for k,v in d.items():np.testing.assert_allclose(u[ids.index(k)],v,atol=1e-12,rtol=0)
                self.assertLess(err,2e-5)
                if steps==40:coarse=err
                else:self.assertLess(err,coarse/3)
                self.assertLess(np.linalg.norm(m[-1]),1e-15)
                self.assertGreater(np.linalg.norm(m[-2]),1e-10)
                self.assertLess(np.linalg.norm(f.sum(0)),1e-12)
                self.assertLess(np.linalg.norm((m+np.cross(X+u,f)).sum(0)),1e-13)
            out.append((u,f,m,r.strain_energy_J,r.prescribed_work_J))
        for a,b in zip(out[0],out[1]):
            np.testing.assert_allclose(a,b,atol=1e-12,rtol=2e-7)

    def test_displacement_reaction_scaled_equilibrium_near_softening(self):
        L,r,E=.01,8e-5,1e8
        ids=[2**54+23,2**54+29];eid=2**55+101
        g=StructureGraph.from_dict(dict(dimension=3,
          nodes=[dict(id=ids[0],position=[0,0,0]),dict(id=ids[1],position=[L,0,0])],
          edges=[dict(id=eid,node_i=ids[0],node_j=ids[1],radius=r,
            internal_points=[[L*t,r*np.sin(np.pi*t)**2,0.] for t in (.125,.25,.375,.5,.625,.75,.875)])]))
        kw=dict(length_unit='m',fixed_node_ids=ids[:1],prescribed_displacements_m_by_id={ids[1]:[-3e-6,0,0]},material_override=Material(youngs_modulus=E),reference_tolerance_m=2e-7,subdivisions=1)
        results=[solve_geometrically_exact_frame_3d(g,load_steps=n,**kw) for n in (40,60,80)]
        for q in results:
            f=q.reaction_forces_N;m=q.reaction_moments_Nm
            x=np.array([g.nodes[i].position for i in q.node_ids])+q.displacements_m
            cross=np.cross(x-x[0],f)
            fs=np.linalg.norm(f,axis=1).sum()
            ms=np.linalg.norm(cross,axis=1).sum()+np.linalg.norm(m,axis=1).sum()
            self.assertGreater(fs,0);self.assertGreater(ms,0)
            self.assertLess(np.linalg.norm(f.sum(0))/fs,1e-8)
            self.assertLess(np.linalg.norm((cross+m).sum(0))/ms,1e-8)
            np.testing.assert_allclose(q.strain_energy_J,results[0].strain_energy_J,rtol=1e-8)
            np.testing.assert_allclose(q.reaction_forces_N,results[0].reaction_forces_N,rtol=1e-7,atol=1e-13)
        self.assertLess(abs(results[-1].prescribed_work_J/results[-1].strain_energy_J-1),abs(results[0].prescribed_work_J/results[0].strain_energy_J-1))

    def test_mixed_force_displacement_series_work(self):
        """Two unequal axial bars: independent SI solution and signed work."""
        ids=[2**54+31,2**54+35,2**54+39]
        edges=[2**55+31,2**55+35]
        L1,L2=.01,.012
        r=.0005
        E1,E2=1e9,2e9
        k1,k2=np.pi*r*r*np.array([E1/L1,E2/L2])
        g=StructureGraph.from_dict(dict(dimension=3,
          nodes=[dict(id=i,position=[x,0.,0.]) for i,x in zip(ids,[0.,L1,L1+L2])],
          edges=[dict(id=e,node_i=a,node_j=b,radius=r) for e,a,b in zip(edges,ids,ids[1:])]))
        mats={e:Material(youngs_modulus=E) for e,E in zip(edges,[E1,E2])}
        delta=4e-6
        for force in (.03,-.03):
            with self.subTest(force=force):
                result=solve_geometrically_exact_frame_3d(g,length_unit='m',fixed_node_ids=ids[:1],
                    material_override=mats,subdivisions=4,load_steps=20,
                    forces_by_id={ids[1]:[force,0,0]},prescribed_displacements_m_by_id={ids[2]:[delta,0,0]})
                mid=(force+k2*delta)/(k1+k2)
                reaction=k2*(delta-mid)
                target_energy=.5*(k1*mid**2+k2*(delta-mid)**2)
                i,j=(result.node_ids.index(k) for k in ids[1:])
                np.testing.assert_allclose(result.displacements_m[i],[mid,0,0],rtol=1e-8,atol=1e-13)
                np.testing.assert_allclose(result.reaction_forces_N[j],[reaction,0,0],rtol=1e-8,atol=1e-12)
                np.testing.assert_allclose([result.prescribed_work_J,result.applied_force_work_J,result.strain_energy_J],
                    [.5*reaction*delta,.5*force*mid,target_energy],rtol=1e-7)
                np.testing.assert_allclose(result.reaction_forces_N.sum(0)+[force,0,0],0.,atol=1e-12)
        with self.assertRaisesRegex(ValueError,'mixed applied moments'):
            solve_geometrically_exact_frame_3d(g,length_unit='m',fixed_node_ids=ids[:1],
                material_override=mats,moments_by_id={ids[1]:[0,0,1e-6]},
                prescribed_displacements_m_by_id={ids[2]:[delta,0,0]})
        result=solve_geometrically_exact_frame_3d(g,length_unit='m',fixed_node_ids=ids[:1],
            material_override=mats,forces_by_id={ids[2]:[.03,0,0]},subdivisions=4,load_steps=20)
        self.assertIsNone(result.prescribed_work_J)
        np.testing.assert_allclose(result.applied_force_work_J,result.strain_energy_J,rtol=1e-7)
