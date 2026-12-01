import numpy as np
from fibernet.sim.fiber_adhesion import BilinearPointJunction
from fibernet.sim._cohesive_strand import evaluate_strand_seams

law=BilinearPointJunction(100.,3e-5,6e-11)
x=np.array([[[-.005,0,0],[0,0,0],[.0000004,.0000005,.00000012],[.005,.001,.0003]]])
h=np.array([1.8e-6])

def test_force_is_negative_energy_gradient_at_fixed_damage():
    _,u,loss,f=evaluate_strand_seams(x,h,law)
    for i in range(4):
        for j in range(3):
            d=np.zeros_like(x);d[0,i,j]=5e-10
            du=(evaluate_strand_seams(x+d,h,law)[1]-evaluate_strand_seams(x-d,h,law)[1])/(2*d[0,i,j])
            np.testing.assert_allclose(f[0,i,j],-du[0],atol=1e-13,rtol=1e-6)
    np.testing.assert_allclose(f.sum(axis=1),0,atol=1e-18)
    np.testing.assert_allclose(np.cross(x,f).sum(axis=1),0,atol=1e-19)

def test_objectivity_and_no_healing():
    q=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
    a=evaluate_strand_seams(x,h,law)
    b=evaluate_strand_seams(x@q+np.array([.02,.03,-.01]),h,law)
    for u,v in zip(a[:3],b[:3]):
        np.testing.assert_allclose(u,v,rtol=2e-10,atol=1e-19)
    np.testing.assert_allclose(a[3]@q,b[3],rtol=2e-10,atol=1e-17)
    broken=evaluate_strand_seams(x,np.array([2*law.failure_m]),law)
    assert broken[1][0]==0. and broken[2][0]==law.fracture_work_J and not broken[3].any()

def test_axial_compression_stores_energy_not_damage():
    z=np.array([[[-.005,0,0],[0,0,0],[-.0000005,0,0],[.005,0,0]]])
    h,u,d,f=evaluate_strand_seams(z,np.array([0.]),law)
    assert h[0]==d[0]==0 and u[0]>0 and f[0,1,0]<0


def test_tension_only_control_has_no_compression_force():
    z=np.array([[[-.005,0,0],[0,0,0],[-.0000005,0,0],[.005,0,0]]])
    assert not any(a.any() for a in evaluate_strand_seams(z,np.array([0.]),law,compression_ratio=0.))
