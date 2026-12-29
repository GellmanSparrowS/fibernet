import numpy as np
from fibernet.sim.tet4_hyperelastic import _constitutive,_tangent
def test_exact_tiny_simple_shear_energy_stress_and_tangent():
    mu=np.array([8e7]);k=np.array([1.5e8]);jm=np.array([.6])
    for g in (1e-12,1e-9,1e-6,.02):
        H=np.zeros((1,3,3));H[0,0,1]=g;F=np.eye(3)+H
        W,P,J,state=_constitutive(F,mu,k,jm,H)
        h=1-g*g/jm;expected=-.5*mu*jm*np.log1p(-g*g/jm)
        np.testing.assert_allclose(W,expected,rtol=2e-14,atol=0)
        np.testing.assert_allclose(P[0,0,1],mu[0]*g/h[0],rtol=2e-14,atol=0)
        D=np.zeros_like(H);D[0,0,1]=1
        expected_tangent=mu[0]/h[0]+2*mu[0]*g*g/(jm[0]*h[0]**2)
        np.testing.assert_allclose(_tangent(state,D,mu,k,jm)[0,0,1],expected_tangent,rtol=2e-14)
        np.testing.assert_array_equal(J,np.ones(1))
def test_tiny_hydrostatic_stress_energy():
    mu=np.array([8e7]);k=np.array([1.5e8]);jm=np.array([np.inf])
    for e in (1e-12,1e-8,1e-5):
        H=(e*np.eye(3))[None];F=np.eye(3)+H
        W,P,J,_=_constitutive(F,mu,k,jm,H);lj=3*np.log1p(e)
        np.testing.assert_allclose(W,.5*k*lj*lj,rtol=1e-13,atol=0)
        np.testing.assert_allclose(P[0],np.eye(3)*(k[0]*lj/(1+e)),rtol=1e-13,atol=0)
def test_fully_clamped_tiny_thermal_eigenstrain_keeps_exact_energy():
    from fibernet.io.tet4_meshio import Tet4Bundle
    from fibernet.sim.tet4_hyperelastic import solve_hyperelastic_tet4
    E=2e6;nu=.28;k=E/(3*(1-2*nu));p=np.eye(4,3)*1e-3
    ids=np.uint64(2**54)+np.arange(4,dtype=np.uint64)*9
    b=Tet4Bundle(p,np.array([[3,0,1,2]]),ids,np.array([2**55+15]),np.array([42]),{42:{'young_modulus_pa':E,'poisson_ratio':nu}},'m')
    T0=300.;T=300.+1e-8;alpha=1e-4;beta=alpha*(T-T0);V=1e-9/6
    q=solve_hyperelastic_tet4(b,forces_by_id={},fixed_dofs_by_id={int(i):('x','y','z') for i in ids},temperature_K_by_id={int(i):T for i in ids},stress_free_temperature_K=T0,alpha_per_K_by_material={42:alpha},load_steps=8)
    expected=4.5*k*np.log1p(beta)**2*V
    np.testing.assert_allclose(q.strain_energy_J,expected,rtol=3e-13,atol=0)
    np.testing.assert_allclose(q.cauchy_stress_Pa[0],-3*k*np.log1p(beta)*np.eye(3),rtol=3e-13,atol=1e-20)
    assert not np.any(q.displacement_m) and q.max_work_relative_error<1e-5
