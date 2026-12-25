"""Homogeneous tensor coordinate-transform oracle and mixed material controls."""
from dataclasses import replace
from itertools import permutations,product
import numpy as np
import pytest
from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4_dc import solve_dc_tet4,solve_terminal_dc_tet4_cases
from fibernet.sim.tet4_dc_thermal import solve_dc_thermal_tet4

def fixture(layer=False):
    size=(4,4,3)
    pts=np.asarray(list(product(*(range(i) for i in size))),float)
    ix={tuple(x):j for j,x in enumerate(pts)}
    cells=[];tags=[]
    for o in map(np.asarray,product(*(range(i-1) for i in size))):
        for order in permutations(range(3)):
            walk=np.vstack((np.zeros(3,int),np.cumsum(np.eye(3,dtype=int)[list(order)],axis=0)))+o
            cells.append([ix[tuple(x)] for x in walk]);tags.append(2 if layer and o[0]>=1 else 1)
    ids=np.arange(len(pts),dtype=np.uint64)+np.uint64(2**54+37)
    ci=np.arange(len(cells),dtype=np.uint64)+np.uint64(2**55+21)
    mats={i:dict(young_modulus_pa=1e8,poisson_ratio=.3) for i in set(tags)}
    return Tet4Bundle(pts,np.asarray(cells),ids,ci,np.asarray(tags,dtype=np.uint64),mats,'mm')

def voltages(b):
    x=b.points[:,0]; return {**dict.fromkeys(b.node_ids[x==x.min()],-.02),
                            **dict.fromkeys(b.node_ids[x==x.max()],.04)}

def transform(K,b):
    eig,Q=np.linalg.eigh(K)
    T=(Q*np.sqrt(eig)[None,:])@Q.T
    inv=np.linalg.inv(T); d=np.linalg.det(T)
    # x=T y; scalar conductivity d (choose reference 1 S/m).
    return replace(b,points=b.points@inv.T),T,d

@pytest.mark.parametrize('solver',['banded','cg'])
def test_tensor_against_independent_scalar_coordinate_transform(solver):
    b=fixture(); K=np.array([[9.,2.,1.4],[2.,4.,-.7],[1.4,-.7,3.]])
    v=voltages(b); yt,T,d=transform(K,b)
    r=solve_dc_tet4(b,conductivity_S_per_m_by_material={1:K},electrode_voltage_V_by_id=v,solver=solver)
    s=solve_dc_tet4(yt,conductivity_S_per_m_by_material={1:d},electrode_voltage_V_by_id=v,solver=solver)
    np.testing.assert_allclose(r.voltage_V,s.voltage_V,rtol=2e-8,atol=1e-10)
    np.testing.assert_allclose(r.current_density_A_per_m2,s.current_density_A_per_m2@T.T/d,rtol=2e-7,atol=1e-6)
    np.testing.assert_allclose(r.joule_density_W_per_m3,s.joule_density_W_per_m3/d,rtol=2e-7,atol=1e-8)
    np.testing.assert_allclose(r.joule_power_W_by_cell,s.joule_power_W_by_cell,rtol=2e-7,atol=1e-13)
    np.testing.assert_allclose(r.electrode_current_into_solid_A,s.electrode_current_into_solid_A,rtol=2e-8,atol=1e-11)
    np.testing.assert_allclose(r.total_joule_power_W,s.total_joule_power_W,rtol=2e-8)
    assert r.total_joule_power_W>0

@pytest.mark.parametrize('solver',['banded','cg'])
def test_tensor_terminal_multi_case_oracle(solver):
    b=fixture(); K=np.array([[9.,2.,1.4],[2.,4.,-.7],[1.4,-.7,3.]])
    yt,T,d=transform(K,b)
    x=b.points[:,0]; pads=[list(map(int,b.node_ids[x==0])),
       [int(b.node_ids[np.flatnonzero((x==1)&(b.points[:,1]==0))[0]])],
       list(map(int,b.node_ids[x==x.max()]))]
    currents=[(1e-4,0.,-1e-4),(0.,1e-4,-1e-4)]
    rb=solve_terminal_dc_tet4_cases(b,conductivity_S_per_m_by_material={1:K},electrode_node_ids=pads,current_cases_A=currents,solver=solver)
    ry=solve_terminal_dc_tet4_cases(yt,conductivity_S_per_m_by_material={1:d},electrode_node_ids=pads,current_cases_A=currents,solver=solver)
    for r,s in zip(rb,ry):
        np.testing.assert_allclose(r.terminal_voltage_V,s.terminal_voltage_V,atol=1e-10,rtol=2e-8)
        np.testing.assert_allclose(r.total_joule_power_W,s.total_joule_power_W,rtol=2e-8)
    np.testing.assert_allclose(rb[0].terminal_voltage_V[1],rb[1].terminal_voltage_V[0],rtol=1e-7)

def test_mixed_tensor_and_scalar_and_thermal_transfer():
    b=fixture(True); v=voltages(b); K=np.array([[2.,0.,0.],[0.,4.,.6],[0.,.6,5.]])
    r=solve_dc_tet4(b,conductivity_S_per_m_by_material={1:K,2:2.},electrode_voltage_V_by_id=v)
    np.testing.assert_allclose(r.voltage_V,-.02+b.points[:,0]*.02,atol=1e-12)
    np.testing.assert_allclose(r.current_density_A_per_m2,np.tile([-40.,0.,0.],(len(b.tetrahedra),1)),atol=1e-8)
    np.testing.assert_allclose(r.joule_density_W_per_m3,800.,rtol=1e-10)
    fixed={int(i):300. for i,x in zip(b.node_ids,b.points[:,0]) if x==0 or x==3}
    h=solve_dc_thermal_tet4(b,conductivity_S_per_m_by_material={1:K,2:2.},electrode_voltage_V_by_id=v,
       conductivity_W_per_m_K_by_material={1:1.,2:1.},prescribed_K_by_id=fixed)
    np.testing.assert_array_equal(h.electrical.joule_power_W_by_cell,h.thermal.integrated_source_W_by_cell)
    assert h.thermal.total_source_W==h.electrical.total_joule_power_W
    assert np.max(h.thermal.temperature_K)>300.

def test_tensor_admission_and_snapshot():
    b=fixture(); v=voltages(b); good=np.array([[2.,.1,0.],[.1,3.,0.],[0.,0.,4.]])
    before=good.copy()
    r=solve_dc_tet4(b,conductivity_S_per_m_by_material={1:good},electrode_voltage_V_by_id=v)
    np.testing.assert_array_equal(good,before)
    for bad in (np.eye(3)*0, np.diag([1.,1.,0.]), np.diag([1.,1.,-1.]),
                np.array([[2.,.1,0.],[0.,3.,0.],[0.,0.,4.]]),np.eye(2),
                np.ma.array(good,mask=False),[[True,0,0],[0,1,0],[0,0,1]],
                np.diag([1e-6,1.,1e6]),np.diag([1e-7,1.,1.]),np.diag([1.,1.,np.nan])):
        with pytest.raises(ValueError,match='conductivity'):
            solve_dc_tet4(b,conductivity_S_per_m_by_material={1:bad},electrode_voltage_V_by_id=v)
