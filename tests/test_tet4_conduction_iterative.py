"""Contracts for opt-in sparse Tet4 conduction and same-mesh Joule transfer."""
from dataclasses import replace
from math import isclose

import numpy as np
import pytest

from fibernet.sim import _tet4_scalar, tet4_conduction, tet4_dc_thermal
from test_tet4_dc_iterative import cuboid, kw


@pytest.fixture(scope='module')
def preparation():
    g=cuboid((4,3,3))
    v=kw(g)['electrode_voltage_V_by_id']
    return g,v


def _source_args(g,v,source=1e4):
    return dict(conductivity_W_per_m_K_by_material={1:.25},
                prescribed_K_by_id=dict.fromkeys(v,300.),
                source_W_per_m3_by_cell=dict.fromkeys(map(int,g.cell_ids),source))


def test_bounds_and_default_remain_explicit(preparation,monkeypatch):
    g,v=preparation
    monkeypatch.setattr(tet4_conduction,'_CG_MAX_NODES',1)
    args=_source_args(g,v)
    default=tet4_conduction.solve_steady_conduction_tet4_with_source(g,**args)
    assert default.factor_entries>0
    with pytest.raises(ValueError,match='CG mesh limits'):
        tet4_conduction.solve_steady_conduction_tet4_with_source(g,**args,solver='cg')


def test_geometry_has_anchored_temperature_components(preparation):
    g,v=preparation
    args=_source_args(g,{})
    with pytest.raises(ValueError,match='requires a prescribed node'):
        tet4_conduction.solve_steady_conduction_tet4_with_source(g,**args,solver='cg')
    bad=g.tetrahedra.copy()
    bad[-1]=bad[0]
    with pytest.raises(ValueError,match='duplicate Tet4 connectivity'):
        tet4_conduction.solve_steady_conduction_tet4_with_source(
            replace(g,tetrahedra=bad),**_source_args(g,v),solver='cg')


def test_zero_source_and_false_iterative_success(preparation,monkeypatch):
    g,v=preparation
    t=tet4_conduction.solve_steady_conduction_tet4_with_source(g,**_source_args(g,v,0.),solver='cg')
    assert t.factor_entries==0 and t.balance_W==0.
    np.testing.assert_array_equal(t.temperature_difference_K,np.zeros(len(g.node_ids)))
    monkeypatch.setattr(_tet4_scalar,'cg',lambda A,rhs,**opts:(np.zeros_like(rhs),0))
    with pytest.raises(ValueError,match='scalar backward residual rejected'):
        tet4_conduction.solve_steady_conduction_tet4_with_source(g,**_source_args(g,v),solver='cg')


def test_same_mesh_joule_transfer_above_default_node_limit():
    g=cuboid((12,12,12))
    elect=kw(g)
    volts=elect['electrode_voltage_V_by_id']
    heat=dict(conductivity_W_per_m_K_by_material={1:.25},prescribed_K_by_id=dict.fromkeys(volts,300.))
    with pytest.raises(ValueError,match='DC-thermal pilot mesh limits'):
        tet4_dc_thermal.solve_dc_thermal_tet4(g,**elect,**heat)
    result=tet4_dc_thermal.solve_dc_thermal_tet4(g,**elect,**heat,solver='cg')
    e,t=result.electrical,result.thermal
    assert e.factor_entries==t.factor_entries==0
    np.testing.assert_array_equal(t.cell_ids,g.cell_ids)
    np.testing.assert_array_equal(t.node_ids,g.node_ids)
    np.testing.assert_array_equal(t.integrated_source_W_by_cell,e.joule_power_W_by_cell)
    assert isclose(t.total_source_W,e.total_joule_power_W,rel_tol=1e-13)
    assert np.max(t.temperature_difference_K)>0.
    assert abs(t.balance_W)<1e-8*t.total_source_W
