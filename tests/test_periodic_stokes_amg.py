"""Generic synthetic verification of optional large periodic Stokes owner."""
from dataclasses import replace
from itertools import product
import math
import numpy as np
import pytest
from fibernet.examples.tet4_periodic_pore import bundle,_voxel_bundle
from fibernet.sim import tet4_pore as pore

KW=dict(viscosity_Pa_s=.001,pressure_gradient_Pa_per_m=500.)
AMG=dict(solver="amg-minres",workspace_limit_bytes=1024**3)

def test_small_direct_parity_and_matching():
    pytest.importorskip("skfem");pytest.importorskip("pyamg")
    b=bundle()
    d=pore.solve_x_periodic_stokes(b,**KW)
    a=pore.solve_x_periodic_stokes(b,**KW,**AMG)
    np.testing.assert_allclose(a.axial_flow_m3_s,d.axial_flow_m3_s,rtol=1e-9)
    np.testing.assert_allclose(a.cap_flow_m3_s,d.cap_flow_m3_s,rtol=1e-9)
    assert a.original_relative_residual<1e-8 and a.continuity_relative_error<1e-8
    q=pore.solve_matched_pore_geometry(b,replace(b,points=b.points*1.01),**KW,**AMG)
    np.testing.assert_allclose(q.relative_bulk_flow_change,1.01**4-1,rtol=1e-8)
    r=pore.solve_x_periodic_darcy(b,bulk_cross_section_m2=(1.4e-3)**2,
        viscosity_Pa_s=.002,pressure_gradient_Pa_per_m=-500.,**AMG)
    np.testing.assert_allclose(r.stokes.axial_flow_m3_s,-a.axial_flow_m3_s/2,rtol=1e-9)
    assert r.axial_permeability_m2>0

def test_optional_above_original_limit_analytic_square_duct():
    pytest.importorskip("skfem");pytest.importorskip("pyamg")
    b=_voxel_bundle(set(product(range(10),range(8),range(8))))
    with pytest.raises(ValueError,match="point/cell admission"):
        pore.solve_x_periodic_stokes(b,**KW)
    r=pore.solve_x_periodic_stokes(b,**KW,**AMG)
    span=1.6e-3;odd=sum(math.tanh(k*math.pi/2)/k**5 for k in range(1,101,2))
    exact=(500.*span**4/(12*.001))*(1.-192*odd/math.pi**5)
    np.testing.assert_allclose(r.axial_flow_m3_s,exact,rtol=3e-3)
    np.testing.assert_allclose(r.cap_flow_m3_s,exact,rtol=3e-3)
    assert r.cap_pair_relative_error<1e-9
    assert abs(r.power_relative_error)<1e-8

def test_amg_rejection_does_not_fall_back_to_lu(monkeypatch):
    pytest.importorskip("skfem");pytest.importorskip("pyamg")
    from fibernet.sim import _tet4_periodic_stokes_amg as owner
    def reject(*args,**kwargs):raise ValueError("amg test failure")
    def direct(*args,**kwargs):raise AssertionError("unexpected direct fallback")
    monkeypatch.setattr(owner,"solve_amg_minres",reject)
    monkeypatch.setattr(pore,"splu",direct)
    with pytest.raises(ValueError,match="amg test failure"):
        pore.solve_x_periodic_stokes(bundle(),**KW,**AMG)

def test_admission_fail_closed():
    b=bundle()
    with pytest.raises(ValueError,match="solver"):pore.solve_x_periodic_stokes(b,**KW,solver="unknown")
    with pytest.raises(TypeError,match="integer"):pore.solve_x_periodic_stokes(b,**KW,solver="amg-minres",workspace_limit_bytes=True)
    with pytest.raises(ValueError,match="planned work"):
        pore.solve_x_periodic_stokes(b,**KW,solver="amg-minres",workspace_limit_bytes=128*1024**2)


def test_missing_amg_provider_rejected_before_mesh_validation(monkeypatch):
    import sys
    b=bundle()
    monkeypatch.setitem(sys.modules,"pyamg",None)
    def forbidden(*args,**kwargs):raise AssertionError("unexpected expensive mesh validation")
    monkeypatch.setattr(pore.core,"_validate",forbidden)
    with pytest.raises(ImportError,match="solid-iterative"):
        pore.solve_x_periodic_stokes(b,**KW,**AMG)
    with pytest.raises(ImportError,match="solid-iterative"):
        pore.solve_matched_pore_geometry(b,b,**KW,**AMG)
