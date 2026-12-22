"""Optional full-field recovery from the same verified periodic Stokes solve."""
import unittest
import numpy as np
from fibernet.sim.voxel_pore import solve_periodic_voxel_permeability

class FaceMobility(unittest.TestCase):
    def test_exact_discrete_slit_and_default(self):
        N=12;grid=np.indices((N,)*3);fluid=(grid[1]>=3)&(grid[1]<9)
        r=solve_periodic_voxel_permeability(fluid,[1.,1.,1.],length_unit="m",return_face_mobility=True)
        d=solve_periodic_voxel_permeability(fluid,[1.,1.,1.],length_unit="m")
        self.assertIsNone(d.face_mobility_m2)
        np.testing.assert_array_equal(d.permeability_m2,r.permeability_m2)
        f=r.face_mobility_m2
        self.assertEqual(f.shape,(3,3,N,N,N))
        with self.assertRaises(ValueError):f.setflags(write=True)
        y=(np.arange(N)+.5)/N-.25
        expected=np.where((y>0)&(y<.5),y*(.5-y)/2+1/(8*N*N),0.)
        np.testing.assert_allclose(f[0,0],np.broadcast_to(expected[None,:,None],fluid.shape),rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(f[2,2],f[0,0],rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(f[:,1],0.,atol=1e-12)
        np.testing.assert_allclose(f.mean(axis=(2,3,4)),r.permeability_m2,rtol=1e-12,atol=1e-15)
        mm=solve_periodic_voxel_permeability(fluid,[1.,1.,1.],length_unit="mm",return_face_mobility=True)
        np.testing.assert_allclose(mm.face_mobility_m2,f*1e-6,rtol=1e-10,atol=1e-17)
        with self.assertRaises(ValueError):
            solve_periodic_voxel_permeability(fluid,[1.,1.,1.],length_unit="m",return_face_mobility=1)
    def test_face_flux_conservation_disconnected_and_rotation(self):
        N=12;fluid=np.zeros((N,)*3,bool)
        fluid[:,1:4,2:5]=True;fluid[3:6,:,8:11]=True;fluid[8,8,7]=True
        L=np.array([1.,1.3,.8])
        r=solve_periodic_voxel_permeability(fluid,L,length_unit="m",return_face_mobility=True)
        f=r.face_mobility_m2
        for k in range(3):
            active=fluid&np.roll(fluid,1,axis=k)
            np.testing.assert_array_equal(f[k,:,~active],0.)
        div=sum((np.roll(f[k],-1,axis=k+1)-f[k])/(L[k]/N) for k in range(3))
        self.assertLess(np.max(abs(div))/np.max(abs(f)),1e-6)
        np.testing.assert_allclose(f.mean(axis=(2,3,4)),r.permeability_m2,rtol=1e-12,atol=1e-15)
        order=[2,0,1]
        q=solve_periodic_voxel_permeability(fluid.transpose(order),L[order],length_unit="m",return_face_mobility=True)
        target=f[order][:,order].transpose((0,1,*[k+2 for k in order]))
        np.testing.assert_allclose(q.face_mobility_m2,target,rtol=2e-7,atol=1e-11)
    def test_closed_component_exact_zero(self):
        fluid=np.zeros((8,)*3,bool);fluid[2:5,2:5,2:5]=True
        r=solve_periodic_voxel_permeability(fluid,[1.,1.,1.],length_unit="m",return_face_mobility=True)
        np.testing.assert_array_equal(r.face_mobility_m2,0.)
        np.testing.assert_array_equal(r.permeability_m2,0.)
if __name__=="__main__":unittest.main()
