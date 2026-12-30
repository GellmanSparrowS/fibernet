"""Independent section-energy checks for static geometrically exact frames."""
import dataclasses
import importlib.util
import numpy as np
import pytest

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d

pytestmark = pytest.mark.skipif(importlib.util.find_spec("exudyn") is None,
                                reason="optional Exudyn backend")


def _cantilever(radius=.0005, curve=False):
    g = StructureGraph.from_dict(dict(dimension=3,
        nodes=[dict(id=2**54+1,position=[0.,0.,0.]),
               dict(id=2**54+2,position=[.01,0.,0.])],
        edges=[dict(id=2**55+1,node_i=2**54+1,node_j=2**54+2,radius=radius,
                    **({"internal_points":[[.0025,.0004,0.],[.005,.0008,0.],
                                            [.0075,.0004,0.]]} if curve else {}))]))
    return g,2**54+1,2**54+2,2**55+1


def _assert_partition(result):
    vals=result.edge_strain_energy
    assert set(vals)==set(result.edge_geometry)==set(result.edge_section_fields)
    for eid,energy in vals.items():
        section=result.edge_section_fields[eid]
        n=len(result.edge_geometry[eid].initial_segment_arc_lengths_m)
        assert section.reference_length_m.shape==(n,)
        for a in (section.strain_local,section.curvature_change_local_per_m,
                  section.force_local_N,section.moment_local_Nm):
            assert a.shape==(n,3) and np.isfinite(a).all()
            with pytest.raises(ValueError):a.setflags(write=True)
        with pytest.raises(ValueError):section.reference_length_m.setflags(write=True)
        # Work-conjugate physical section fields reconstruct stored elastic energy.
        reconstructed=.5*np.sum(section.reference_length_m*(
            np.einsum('ij,ij->i',section.force_local_N,section.strain_local)+
            np.einsum('ij,ij->i',section.moment_local_Nm,section.curvature_change_local_per_m)))
        np.testing.assert_allclose(reconstructed,energy.total_J,rtol=5e-9,atol=1e-30)
        # Energy partition has four numerical values and a named shear
        # definition, not a fifth numeric component. Validate both explicitly.
        record=dataclasses.asdict(energy)
        names=("axial_J","shear_J","torsion_J","bending_J")
        assert set(record)==set(names)|{"shear_kind"}
        numeric=np.asarray([record[name] for name in names],dtype=float)
        assert np.isfinite(numeric).all()
        assert np.min(numeric)>=0
        assert record["shear_kind"]=="native_section_shear_mode"
        assert result.backend=="exudyn" and result.shear_formulation=="screw"
    np.testing.assert_allclose(sum(v.total_J for v in vals.values()),result.strain_energy_J,
                               rtol=5e-9,atol=0)
    assert result.edge_physical_strain_energy=={}
    assert result.physical_energy_definition is None
    assert result.physical_energy_unavailable_reason=="unsupported formulation or backend"


def test_axial_torsional_bending_energies():
    L=.01;r=.0005;E=1.e9;A=np.pi*r*r;I=np.pi*r**4/4;G=E/(2*1.3)
    g,a,b,e=_cantilever(r); material=Material(youngs_modulus=E,poissons_ratio=.3)
    cases=(
        ({b:[E*A*1e-4,0.,0.]},{},E*A*(1e-4)**2*L/2,"axial_J"),
        ({b:[-E*A*1e-5,0.,0.]},{},E*A*(1e-5)**2*L/2,"axial_J"),
        ({},{b:[2*G*I*.25/L,0.,0.]},2*G*I*.25**2/(2*L),"torsion_J"),
        ({},{b:[0.,0.,E*I*.35/L]},E*I*.35**2/(2*L),"bending_J"),
    )
    for forces,moments,expected,mode in cases:
        r0=solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[a],
             forces_by_id=forces,moments_by_id=moments,material_override=material,
             subdivisions=8,load_steps=16)
        _assert_partition(r0); value=r0.edge_strain_energy[e]
        np.testing.assert_allclose(getattr(value,mode),expected,rtol=1e-6)
        assert abs(value.total_J-getattr(value,mode))<1e-8*value.total_J
        fields=r0.edge_section_fields[e]
        np.testing.assert_allclose(fields.reference_length_m,L/8,rtol=1e-12)
        if mode=="axial_J":
            np.testing.assert_allclose(fields.strain_local[:,0],forces[b][0]/(E*A),rtol=1e-7)
            np.testing.assert_allclose(fields.force_local_N[:,0],forces[b][0],rtol=1e-7)
        elif mode=="torsion_J":
            np.testing.assert_allclose(fields.curvature_change_local_per_m[:,0],.25/L,rtol=1e-7)
            np.testing.assert_allclose(fields.moment_local_Nm[:,0],2*G*I*.25/L,rtol=1e-7)
        else:
            np.testing.assert_allclose(fields.curvature_change_local_per_m[:,2],.35/L,rtol=1e-7)
            np.testing.assert_allclose(fields.moment_local_Nm[:,2],E*I*.35/L,rtol=1e-7)
        with pytest.raises(dataclasses.FrozenInstanceError):
            value.axial_J=1.


def test_small_transverse_load_gives_bending_and_shear():
    L=.01;r=.0005;E=1.e9;A=np.pi*r*r;I=np.pi*r**4/4;G=E/2.6
    g,a,b,e=_cantilever(r)
    F=.005*E*I/L**2
    result=solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[a],
        forces_by_id={b:[0.,F,0.]},material_override=Material(youngs_modulus=E,poissons_ratio=.3),
        subdivisions=8,load_steps=16)
    _assert_partition(result); u=result.edge_strain_energy[e]
    # Small deflection Timoshenko beam: reference continuum section energies.
    np.testing.assert_allclose(u.shear_J,F**2*L/(2*.9*G*A),rtol=.01)
    np.testing.assert_allclose(u.bending_J,F**2*L**3/(6*E*I),rtol=.01)
    assert u.bending_J>u.shear_J>0


def test_curved_reference_is_stress_free():
    g,a,b,e=_cantilever(.0002,curve=True)
    result=solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[a],
        reference_tolerance_m=2e-6,subdivisions=4,load_steps=8)
    _assert_partition(result)
    assert result.edge_strain_energy[e].total_J<1e-20

def test_heterogeneous_series_energy_exact_si_and_stable_ids():
    ids=[2**54+101,2**54+103,2**54+105]
    edges=[2**55+117,2**55+109]
    lengths=[.004,.006]; radii=[.0002,.0004]; moduli=[8e8,1.6e9]
    F=.002
    expected=[F**2*L/(2*E*np.pi*r*r) for L,r,E in zip(lengths,radii,moduli)]
    for factor,unit in ((1.,"m"),(1000.,"mm")):
        node_rows=[dict(id=i,position=[float(x*factor),0.,0.])
                   for i,x in zip(ids,[0.,lengths[0],sum(lengths)])]
        edge_rows=[dict(id=e,node_i=ids[j+1],node_j=ids[j],radius=r*factor)
                   for j,(e,r) in enumerate(zip(edges,radii))]
        g=StructureGraph.from_dict(dict(dimension=3,nodes=node_rows[::-1],edges=edge_rows[::-1]))
        materials={e:Material(youngs_modulus=E,poissons_ratio=.3) for e,E in zip(edges,moduli)}
        result=solve_geometrically_exact_frame_3d(g,length_unit=unit,fixed_node_ids=[ids[0]],
                   forces_by_id={ids[-1]:[F,0.,0.]},material_override=materials,subdivisions=4,load_steps=12)
        _assert_partition(result)
        assert set(result.edge_strain_energy)==set(edges)
        for e,v in zip(edges,expected):
            u=result.edge_strain_energy[e]
            np.testing.assert_allclose(u.axial_J,v,rtol=1e-7)
            section=result.edge_section_fields[e];i=edges.index(e)
            np.testing.assert_allclose(section.force_local_N[:,0],F,rtol=1e-7)
            np.testing.assert_allclose(section.strain_local[:,0],F/(moduli[i]*np.pi*radii[i]**2),rtol=1e-7)
            assert u.shear_J+u.torsion_J+u.bending_J < v*1e-8

def test_crimped_spatial_network_elastic_energy_redistribution():
    # Two axial bays, interlinked ring nodes and crimped longitudinal fibers.
    points=[]; pairs=[]; curved=[]
    for layer in range(3):
        for j in range(4):
            angle=j*np.pi/2+.09*layer
            points.append([layer*.004,.001*np.cos(angle),.001*np.sin(angle)])
            pairs.append((4*layer+j,4*layer+(j+1)%4)); curved.append(False)
            if layer:
                pairs.append((4*(layer-1)+j,4*layer+j)); curved.append(True)
    p=np.array(points); ids=list(range(2**54+33,2**54+33+len(p)))
    entries=[]; materials={}
    for k,((a,b),is_curved) in enumerate(zip(pairs,curved)):
        eid=2**55+99+k
        d=p[b]-p[a]
        item=dict(id=eid,node_i=ids[a],node_j=ids[b],radius=6e-5*(.9+.1*(k%3)))
        if is_curved:
            radial=np.array([0.,p[a,1]+p[b,1],p[a,2]+p[b,2]])
            radial-=d*np.dot(radial,d)/np.dot(d,d);radial/=np.linalg.norm(radial)
            t=np.array([.25,.5,.75])[:,None]
            item["internal_points"]=(p[a]+t*d+.0004*np.sin(np.pi*t)*radial).tolist()
        entries.append(item)
        materials[eid]=Material(youngs_modulus=1e9*(.85+.1*(k%4)),poissons_ratio=.3)
    g=StructureGraph.from_dict(dict(dimension=3,
        nodes=[dict(id=i,position=x.tolist()) for i,x in zip(ids,p)],edges=entries))
    out=[]
    for load in (.001,.5):
        result=solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=ids[:4],
            forces_by_id={i:[load/4,0,0] for i in ids[-4:]},material_override=materials,
            reference_tolerance_m=4e-6,subdivisions=3,load_steps=48)
        _assert_partition(result)
        ax=sum(x.axial_J for x in result.edge_strain_energy.values())/result.strain_energy_J
        bend=sum(x.bending_J for x in result.edge_strain_energy.values())/result.strain_energy_J
        out.append((ax,bend))
    assert out[0][1]>.8 and out[1][0]>.5
    assert out[1][0]>out[0][0]+.35
