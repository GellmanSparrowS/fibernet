"""Consistent discrete pressure/viscous force transfer to a conforming solid."""
from dataclasses import replace
import importlib.util
import itertools
import unittest
import numpy as np
from fibernet.examples.tet4_periodic_pore import _voxel_bundle,_scaffold_voxels
from fibernet.sim.tet4_open_stokes import OpenStokesQuadraticVelocity,solve_open_pressure_stokes
from fibernet.sim.tet4_pore_interface import prepare_conforming_pore_wall
from fibernet.sim.tet4 import solve_static_tet4

PAIRS=np.array(((0,1),(1,2),(2,0),(0,3),(1,3),(2,3)))
def fixture():
    v=set(itertools.product(range(8),range(7),range(7)));s=_scaffold_voxels()
    solid=_voxel_bundle(s,elastic_modulus=2e4);pore=_voxel_bundle(v-s)
    solid=replace(solid,node_ids=solid.node_ids+2**54,cell_ids=solid.cell_ids+2**54)
    pore=replace(pore,node_ids=pore.node_ids+2**55,cell_ids=pore.cell_ids+2**55)
    return solid,pore,prepare_conforming_pore_wall(solid,pore)
def pressure_field(pore,p):
    x=pore.points*1e-3
    ep=np.sort(pore.tetrahedra[:,PAIRS],axis=2)
    edge,inv=np.unique(ep.reshape(-1,2),axis=0,return_inverse=True)
    ids=np.r_[np.repeat(pore.node_ids[:,None],2,axis=1),np.sort(pore.node_ids[edge],axis=1)]
    pts=np.r_[x,x[edge].mean(axis=1)]
    cells=np.c_[pore.tetrahedra,inv.reshape(-1,6)+len(x)]
    return OpenStokesQuadraticVelocity(pts,cells,np.zeros_like(pts),ids,pore.cell_ids,
                                     np.full(len(pts),p,dtype=float))
class WallForces(unittest.TestCase):
    def test_uniform_pressure_exact_work_and_geometry_guards(self):
        solid,pore,wall=fixture();field=pressure_field(pore,13.)
        result=wall.weak_open_stokes_wall_forces(pore,field,viscosity_Pa_s=1.)
        x=solid.points*1e-3
        f=np.array([result.get(int(k),(0,0,0)) for k in solid.node_ids])
        volume=abs(np.linalg.det(x[solid.tetrahedra[:,1:]]-x[solid.tetrahedra[:,:1]])).sum()/6
        np.testing.assert_allclose((f*x).sum(),-3*13*volume,rtol=1e-12)
        np.testing.assert_allclose(f.sum(0),0.,atol=1e-17)
        np.testing.assert_allclose(np.cross(x,f).sum(0),0.,atol=1e-19)
        with self.assertRaises(ValueError):wall.weak_open_stokes_wall_forces(pore,replace(field,pressure_Pa=None),viscosity_Pa_s=1.)
        with self.assertRaises(ValueError):wall.weak_open_stokes_wall_forces(pore,replace(field,points_m=field.points_m+1e-9),viscosity_Pa_s=1.)
        bad=pore.points.copy();bad[wall._pore_rows[0]]+=[1.,2.,3.]
        badp=replace(pore,points=bad)
        with self.assertRaises(ValueError):wall.weak_open_stokes_wall_forces(badp,pressure_field(badp,0.),viscosity_Pa_s=1.)
        # Explicit row permutations do not change a stable-ID load.
        perm=np.arange(len(pore.points))[::-1];inv=np.argsort(perm)
        moved=replace(pore,points=pore.points[perm],node_ids=pore.node_ids[perm],tetrahedra=inv[pore.tetrahedra])
        other=wall.weak_open_stokes_wall_forces(moved,field,viscosity_Pa_s=1.)
        np.testing.assert_allclose(list(result.values()),[other[k]for k in result],rtol=1e-12,atol=1e-20)
    @unittest.skipUnless(importlib.util.find_spec('ngsolve') is not None,"optional NGSolve provider")
    def test_native_open_flow_and_return_load(self):
        solid,pore,wall=fixture()
        flow=solve_open_pressure_stokes(pore,viscosity_Pa_s=1.,pressure_drop_Pa=50.,solver='direct',include_quadratic_velocity=True)
        loads=wall.weak_open_stokes_wall_forces(pore,flow.quadratic_velocity,viscosity_Pa_s=1.)
        # Independent Taylor-Hood gradient-form solve on the same
        # synthetic mesh, not experimental calibration.
        target=np.array([3.737631979183388e-05,-1.1118825344605527e-07,-3.0632658374239257e-07])
        net=np.asarray(list(loads.values())).sum(0)
        self.assertLess(np.linalg.norm(net-target)/np.linalg.norm(target),1e-7)
        self.assertAlmostEqual(flow.axial_flow_m3_s/1.3783502535473053e-9,1.,places=7)
        x=solid.points*1e-3;fixed={int(k):('x','y','z') for k in solid.node_ids[x[:,0]==x[:,0].min()]}
        motion=solve_static_tet4(solid,forces_by_id=loads,fixed_dofs_by_id=fixed)
        moved=wall.deform(motion.displacement_m,node_ids=motion.node_ids)
        next_flow=solve_open_pressure_stokes(moved,viscosity_Pa_s=1.,pressure_drop_Pa=50.,solver='direct',include_quadratic_velocity=True)
        next_loads=wall.weak_open_stokes_wall_forces(moved,next_flow.quadratic_velocity,viscosity_Pa_s=1.)
        self.assertGreater(np.linalg.norm(np.asarray(list(loads.values()))-np.asarray(list(next_loads.values()))),0.)
        self.assertGreater(next_flow.axial_flow_m3_s,0.)
if __name__=='__main__':unittest.main()
