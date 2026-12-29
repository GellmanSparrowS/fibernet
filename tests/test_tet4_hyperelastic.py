from dataclasses import replace
import numpy as np
import pytest
from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_hyperelastic import solve_hyperelastic_tet4, _constitutive, _tangent

def mesh(two=False):
    E=2e6;nu=.28
    p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,1]],float)*.001
    n=np.uint64(2**54)+np.arange(5,dtype=np.uint64)*9
    if two:return Tet4Bundle(p,np.array([[0,1,2,3],[1,2,3,4]]),n,np.array([2**55+15,2**55+27]),np.array([42,43]),{42:{'young_modulus_pa':E,'poisson_ratio':nu},43:{'young_modulus_pa':E,'poisson_ratio':nu}},'m')
    return Tet4Bundle(p[:4],np.array([[0,1,2,3]]),n[:4],np.array([2**55+15]),np.array([42]),{42:{'young_modulus_pa':E,'poisson_ratio':nu}},'m')

def analytic_axial(lam,E,nu,Jm):
    mu=E/(2*(1+nu));k=E/(3*(1-2*nu));j=lam;i=lam**(-2/3)*(lam*lam+2);b=i-3
    h=1-b/Jm
    w=(-mu*Jm/2*np.log1p(-b/Jm) if np.isfinite(Jm) else mu*b/2)+k/2*np.log(j)**2
    P=mu/h*(lam**(-2/3)*lam-i/3/lam)+k*np.log(j)/lam
    return w,P

@pytest.mark.parametrize('jm',[None,.05,.6])
def test_all_held_analytic_material(jm):
    b=mesh();lam=1.025
    prescribed={int(i):dict(x=(lam-1)*p[0],y=0.,z=0.) for i,p in zip(b.node_ids,b.points)}
    r=solve_hyperelastic_tet4(b,forces_by_id={},fixed_dofs_by_id={},prescribed_displacements_m_by_id=prescribed,locking_parameter_by_material={42:jm},load_steps=8)
    w,P=analytic_axial(lam,2e6,.28,np.inf if jm is None else jm)
    V=1e-9/6
    np.testing.assert_allclose(r.strain_energy_J,w*V,rtol=2e-12)
    np.testing.assert_allclose(r.reaction_N[1,0],P*V/.001,rtol=2e-12)
    np.testing.assert_allclose(r.cauchy_stress_Pa[0,0,0],P,rtol=2e-12)
    assert r.free_residual_relative==0 and r.max_work_relative_error<.005
    with pytest.raises(ValueError):r.displacement_m.flags.writeable=True

def test_two_materials_same_geometry_and_stable_reorder():
    b=mesh(True);lam=1.025
    p={int(i):dict(x=(lam-1)*x[0],y=0.,z=0.) for i,x in zip(b.node_ids,b.points)}
    opts=dict(forces_by_id={},fixed_dofs_by_id={},prescribed_displacements_m_by_id=p,locking_parameter_by_material={42:.05,43:None},load_steps=8)
    r=solve_hyperelastic_tet4(b,**opts)
    perm=np.array([4,3,1,0,2]);inv=np.argsort(perm)
    other=replace(b,points=b.points[perm],node_ids=b.node_ids[perm],tetrahedra=inv[b.tetrahedra[::-1]],cell_ids=b.cell_ids[::-1],material_ids=b.material_ids[::-1])
    q=solve_hyperelastic_tet4(other,**opts)
    np.testing.assert_allclose(r.strain_energy_J,q.strain_energy_J,rtol=5e-13)
    np.testing.assert_allclose(r.strain_energy_J_by_cell,q.strain_energy_J_by_cell[::-1],rtol=5e-13)
    np.testing.assert_allclose(r.reaction_N,q.reaction_N[inv],rtol=1e-11,atol=1e-14)
    assert np.array_equal(q.node_ids,other.node_ids) and np.array_equal(q.material_ids,other.material_ids)

def test_small_strain_and_dead_force():
    pytest.importorskip('pyamg')
    b=mesh();n=map(int,b.node_ids);a,j,k,l=n
    fixed={a:('x','y','z'),j:('y','z'),k:('z',)}
    for kw in (dict(forces_by_id={},prescribed_displacements_m_by_id={j:{'x':1e-7}}),dict(forces_by_id={j:(1e-5,0.,0.)})):
        x=solve_static_tet4(b,fixed_dofs_by_id=fixed,**kw)
        y=solve_hyperelastic_tet4(b,fixed_dofs_by_id=fixed,locking_parameter_by_material={42:.6},load_steps=8,**kw)
        np.testing.assert_allclose(x.displacement_m,y.displacement_m,rtol=1e-3,atol=1e-12)
        np.testing.assert_allclose(x.strain_energy_J,y.strain_energy_J,rtol=1e-3)
        assert y.max_work_relative_error<.005 and y.free_residual_relative<1e-8
        assert y.global_force_balance_N<1e-12

def test_constitutive_fd_and_objectivity_mixed():
    rng=np.random.default_rng(42);F=np.eye(3)[None]+rng.normal(size=(12,3,3))*.025;D=rng.normal(size=F.shape)
    mu=np.full(12,2.);k=np.full(12,4.);jm=np.r_[np.full(6,.05),np.full(6,np.inf)]
    w,P,J,S=_constitutive(F,mu,k,jm)
    h=1e-6;fd=(_constitutive(F+h*D,mu,k,jm)[0]-_constitutive(F-h*D,mu,k,jm)[0])/(2*h)
    np.testing.assert_allclose(fd,np.einsum('eij,eij->e',P,D),rtol=2e-7,atol=1e-9)
    dP=(_constitutive(F+h*D,mu,k,jm)[1]-_constitutive(F-h*D,mu,k,jm)[1])/(2*h)
    np.testing.assert_allclose(dP,_tangent(S,D,mu,k,jm),rtol=2e-7,atol=1e-9)
    Q=np.linalg.qr(rng.normal(size=(3,3)))[0];Q[:,0]*=np.linalg.det(Q)
    w2,P2,*_=_constitutive(Q@F,mu,k,jm)
    np.testing.assert_allclose(w,w2,rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(Q@P,P2,rtol=1e-12,atol=1e-13)

def test_invalid_law_and_inversion_and_rigid_translation():
    b=mesh();p={int(i):dict(x=1e-6,y=2e-6,z=3e-6) for i in b.node_ids}
    kw=dict(forces_by_id={},fixed_dofs_by_id={},prescribed_displacements_m_by_id=p,load_steps=4)
    r=solve_hyperelastic_tet4(b,**kw)
    assert r.strain_energy_J==0. and not np.any(r.reaction_N)
    for bad in ({},{42:0.},{42:float('inf')},{43:.6},{42:True}):
        with pytest.raises(ValueError):solve_hyperelastic_tet4(b,locking_parameter_by_material=bad,**kw)
    e={int(i):dict(x=-1.2*p[0],y=0.,z=0.) for i,p in zip(b.node_ids,b.points)}
    with pytest.raises(ValueError,match='orientation'):
        solve_hyperelastic_tet4(b,forces_by_id={},fixed_dofs_by_id={},prescribed_displacements_m_by_id=e,load_steps=4)

@pytest.mark.parametrize('free_expansion',[False,True])
def test_uniform_thermal_analytic(free_expansion):
    b=mesh();alpha=2e-4;dt=5.;s=1+alpha*dt;E=2e6;nu=.28;kappa=E/(3*(1-2*nu))
    T={int(i):300.+dt for i in b.node_ids}
    if free_expansion:
        pytest.importorskip('pyamg')
        a,j,k,l=map(int,b.node_ids)
        fixed={a:('x','y','z'),j:('y','z'),k:('z',)}
        q=solve_hyperelastic_tet4(b,forces_by_id={},fixed_dofs_by_id=fixed,temperature_K_by_id=T,stress_free_temperature_K=300.,alpha_per_K_by_material={42:alpha},load_steps=8)
        np.testing.assert_allclose(q.displacement_m,(s-1)*b.points,rtol=1e-7,atol=2e-14)
        assert q.strain_energy_J<1e-20 and abs(q.thermal_parameter_work_J)<1e-16
    else:
        fixed={int(i):('x','y','z') for i in b.node_ids}
        q=solve_hyperelastic_tet4(b,forces_by_id={},fixed_dofs_by_id=fixed,temperature_K_by_id=T,stress_free_temperature_K=300.,alpha_per_K_by_material={42:alpha},load_steps=8)
        expected=4.5*kappa*np.log(s)**2*(1e-9/6)
        np.testing.assert_allclose(q.strain_energy_J,expected,rtol=1e-10)
        np.testing.assert_allclose(q.cauchy_stress_Pa[0],-3*kappa*np.log(s)*np.eye(3),atol=1e-8,rtol=1e-10)
        assert q.prescribed_work_J==0 and q.applied_force_work_J==0
        fractions=np.arange(9)/8
        stretch=1+alpha*dt*fractions
        rate=9*kappa*np.log(stretch)*alpha*dt/stretch*(1e-9/6)
        trapezoid=np.sum(.5*(rate[:-1]+rate[1:]))/8
        np.testing.assert_allclose(q.thermal_parameter_work_J,trapezoid,rtol=1e-10)
        refined=solve_hyperelastic_tet4(b,forces_by_id={},fixed_dofs_by_id=fixed,temperature_K_by_id=T,stress_free_temperature_K=300.,alpha_per_K_by_material={42:alpha},load_steps=16)
        assert abs(refined.thermal_parameter_work_J-expected)<.26*abs(q.thermal_parameter_work_J-expected)

def test_zero_thermal_parity():
    pytest.importorskip('pyamg')
    b=mesh();a,j,k,l=map(int,b.node_ids)
    kw=dict(forces_by_id={},fixed_dofs_by_id={a:('x','y','z'),j:('y','z'),k:('z',)},prescribed_displacements_m_by_id={j:{'x':1e-7}},load_steps=4)
    a=solve_hyperelastic_tet4(b,**kw)
    q=solve_hyperelastic_tet4(b,**kw,temperature_K_by_id={int(i):300. for i in b.node_ids},stress_free_temperature_K=300.,alpha_per_K_by_material={42:.0002})
    np.testing.assert_allclose(a.displacement_m,q.displacement_m,atol=1e-12,rtol=1e-6)
    np.testing.assert_allclose(a.strain_energy_J,q.strain_energy_J,rtol=1e-10)
    assert q.thermal_parameter_work_J==0.
    with pytest.raises(ValueError,match='thermal stretch'):
        solve_hyperelastic_tet4(b,**kw,stress_free_temperature_K=300.)
