"""FN-AUD-275: actual solver-owned circular flexibility decomposition."""
from dataclasses import asdict
import numpy as np
import pytest
from fibernet import StructureGraph, Material
from fibernet.sim.geometrically_exact import (
    GeometricallyExactStrainEnergy, solve_geometrically_exact_frame_3d,
)


def _fixture(L, radius, E, nu):
    graph=StructureGraph(dimension=3)
    a=graph.add_node([0.,0.,0.]);b=graph.add_node([L,0.,0.])
    eid=graph.add_edge(a,b,radius=radius,material=Material(youngs_modulus=E,poissons_ratio=nu))
    return graph,a,b,eid


@pytest.mark.parametrize('subdivisions',[1,4])
def test_consistent_shear_partition_preserves_actual_cantilever_energy(subdivisions):
    pytest.importorskip('torch')
    L,r,E,nu=.01,.0002,1e7,.3
    A=np.pi*r*r;I=np.pi*r**4/4;G=E/(2*(1+nu))
    P=1e-4*E*I/L**2
    graph,a,b,eid=_fixture(L,r,E,nu)
    sol=solve_geometrically_exact_frame_3d(
        graph,length_unit='m',fixed_node_ids=[a],forces_by_id={b:np.array([0.,P,0.])},
        backend='compatible',shear_formulation='timoshenko_consistent',subdivisions=subdivisions,load_steps=6)
    original=sol.edge_strain_energy[eid]
    physical=sol.edge_physical_strain_energy[eid]
    assert original.shear_kind=='effective_including_span_bending'
    assert physical.shear_kind=='physical_circular_flexibility_partition_v1'
    assert sol.physical_energy_definition=='circular_flexibility_partition_v1'
    assert sol.physical_energy_unavailable_reason is None
    np.testing.assert_allclose([physical.shear_J,physical.bending_J],
                               [P*P*L/(2*.9*G*A),P*P*L**3/(6*E*I)],rtol=1e-6,atol=0)
    np.testing.assert_allclose(physical.total_J,original.total_J,rtol=1e-12,atol=0)
    assert original.shear_J>physical.shear_J
    # Result serialization labels both meanings; old numeric fields preserved.
    assert asdict(original)['shear_kind']!=asdict(physical)['shear_kind']
    previous=asdict(physical)
    graph.edges[eid].radius=2*r
    assert asdict(sol.edge_physical_strain_energy[eid])==previous


def test_actual_material_override_and_axial_limit():
    pytest.importorskip('torch')
    L,r=.01,.0002
    graph,a,b,eid=_fixture(L,r,1e7,.3)
    E,nu=2e7,.29
    P=1e-5*E*np.pi*r*r
    sol=solve_geometrically_exact_frame_3d(
        graph,length_unit='m',fixed_node_ids=[a],forces_by_id={b:np.array([P,0.,0.])},
        material_override=Material(youngs_modulus=E,poissons_ratio=nu),
        backend='compatible',shear_formulation='timoshenko_consistent',subdivisions=2,load_steps=6)
    out=sol.edge_physical_strain_energy[eid]
    np.testing.assert_allclose(out.axial_J,P**2*L/(2*E*np.pi*r*r),rtol=1e-6,atol=0)
    assert out.shear_J==0 and out.bending_J==0 and out.torsion_J==0
    assert GeometricallyExactStrainEnergy(1.,2.,3.,4.).shear_kind=='unknown'


@pytest.mark.parametrize('section_kind',['rectangle','screw'])
def test_physical_partition_unavailable_outside_proven_circular_model(section_kind):
    pytest.importorskip('torch')
    from fibernet.sim.sections import RectangularBeamSection
    graph,a,b,eid=_fixture(.01,.0002,1e7,.3)
    kwargs={} if section_kind=='screw' else {
        'section_override':{eid:RectangularBeamSection(.0004,.0003,(0.,1.,0.))}
    }
    sol=solve_geometrically_exact_frame_3d(
        graph,length_unit='m',fixed_node_ids=[a],
        prescribed_displacements_m_by_id={b:np.array([1e-8,0.,0.])},
        backend='compatible',
        shear_formulation='screw' if section_kind=='screw' else 'timoshenko_consistent',
        subdivisions=1,load_steps=4,**kwargs)
    assert sol.edge_physical_strain_energy=={}
    assert sol.physical_energy_definition is None
    assert sol.physical_energy_unavailable_reason
    assert sol.edge_strain_energy[eid].shear_kind==(
        'native_section_shear_mode' if section_kind=='screw' else 'effective_including_span_bending')
