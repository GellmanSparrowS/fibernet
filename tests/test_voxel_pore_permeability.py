import unittest
import numpy as np
from fibernet.sim.voxel_pore import solve_periodic_voxel_permeability

class VoxelPoreTests(unittest.TestCase):
    def test_slit_and_units(self):
        N=12;grid=np.indices((N,)*3)
        m=(grid[1]>=3)&(grid[1]<9)
        r=solve_periodic_voxel_permeability(m,[1.,1.,1.],length_unit="m")
        # Exact centered MAC discrete slit result, not continuous wall accuracy.
        expected=(.5**3/12)*(1+8/N**2)
        np.testing.assert_allclose(np.diag(r.permeability_m2),[expected,0,expected],rtol=1e-10,atol=1e-12)
        mm=solve_periodic_voxel_permeability(m,[1.,1.,1.],length_unit="mm")
        np.testing.assert_allclose(mm.permeability_m2,r.permeability_m2*1e-6,rtol=1e-10,atol=1e-17)
        self.assertEqual(r.component_winding_ranks,(2,))
        self.assertFalse(r.permeability_m2.flags.writeable)

    def test_disjoint_and_diagonal_winding(self):
        N=12;m=np.zeros((N,)*3,bool);m[:,1:4,2:5]=True;m[3:6,:,8:11]=True;m[8,8,7]=True
        r=solve_periodic_voxel_permeability(m,[1.,1.,1.],length_unit="m")
        self.assertEqual(sorted(r.component_winding_ranks),[0,1,1])
        self.assertEqual(sorted(r.component_cell_counts),[1,108,108])
        np.testing.assert_allclose(r.permeability_m2,r.component_permeability_m2.sum(axis=0))
        self.assertEqual(r.permeability_m2[2,2],0)
        x=np.indices((8,)*3)
        p=(((x[0]-x[1])%8)<3)&(x[2]<2)
        q=solve_periodic_voxel_permeability(p,[1.,1.3,.8],length_unit="m")
        self.assertEqual(q.component_winding_ranks,(1,))
        self.assertGreater(q.permeability_m2[0,1],0)
        np.testing.assert_allclose(q.permeability_m2@[1.3,-1,0],0,atol=1e-12)

    def test_square_duct_spatial_refinement(self):
        # Continuous square-duct series, normalized by the total cell area.
        odd=np.arange(1,400,2)
        exact=(1-192/np.pi**5*np.sum(np.tanh(odd*np.pi/2)/odd**5))/12 * .5**4
        errors=[]
        for N in (8,16,32):
            x,y,z=np.indices((N,)*3)
            mask=(y>=N//4)&(y<3*N//4)&(z>=N//4)&(z<3*N//4)
            r=solve_periodic_voxel_permeability(mask,[1,1,1],length_unit="m")
            errors.append(abs(r.permeability_m2[0,0]/exact-1))
            np.testing.assert_allclose(r.permeability_m2[1:,1:],0,atol=1e-12)
        self.assertGreater(errors[0],errors[1])
        self.assertGreater(errors[1],errors[2])
        self.assertLess(errors[2],.02)

    def test_invalid_domain_and_lengths(self):
        m=np.zeros((8,)*3,bool)
        with self.assertRaises(ValueError):solve_periodic_voxel_permeability(m,[1.,1.,1.],length_unit="m")
        m[:]=True
        with self.assertRaises(ValueError):solve_periodic_voxel_permeability(m,[1.,1.,1.],length_unit="m")
        m[:,1:3,1:3]=False
        for lengths in ([1,True,1],["1","1","1"],[1,1,10**1000],[1,0,1]):
            with self.assertRaises(ValueError):solve_periodic_voxel_permeability(m,lengths,length_unit="m")

if __name__=="__main__":unittest.main()
