"""Synthetic controls for the opt-in finite compatible frame."""
import math

import numpy as np
import pytest

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d

pytest.importorskip("torch")


def _beam(reverse=False):
    a,b,e=2**54+5,2**54+1,2**54+8
    nodes=[dict(id=a,position=[0.,0.,0.]),dict(id=b,position=[1.,0.,0.])]
    if reverse:
        nodes.reverse()
    graph=StructureGraph.from_dict(dict(dimension=3,nodes=nodes,
        edges=[dict(id=e,node_i=a,node_j=b,radius=.06)]))
    material=Material(youngs_modulus=1e6,poissons_ratio=.3)
    return graph,a,b,e,material


def _run(case, *, prescribed=None, forces=None, rot=None, **kwargs):
    g,a,b,e,m=case
    return solve_geometrically_exact_frame_3d(
        g,length_unit="mm",fixed_node_ids=[a],material_override=m,
        prescribed_displacements_m_by_id=prescribed,forces_by_id=forces,
        fixed_rotation_node_ids=rot,backend="compatible",subdivisions=1,
        load_steps=4,shear_formulation="timoshenko_consistent",**kwargs)


@pytest.mark.parametrize("axis",[0,1])
def test_finite_consistent_reference_cantilever(axis):
    g,a,b,e,m=_beam()
    stroke=1e-9
    out=_run((g,a,b,e,m),prescribed={b:np.eye(3)[axis]*stroke})
    row=out.node_ids.index(b)
    L=.001;r=.00006;E=1e6;G=E/2.6;A=math.pi*r*r;I=math.pi*r**4/4
    expected=stroke*(E*A/L if axis==0 else 1/(L**3/(3*E*I)+L/(.9*G*A)))
    np.testing.assert_allclose(out.reaction_forces_N[row,axis],expected,rtol=1e-7,atol=0)
    np.testing.assert_allclose(out.displacements_m[row],np.eye(3)[axis]*stroke,atol=0,rtol=1e-15)
    np.testing.assert_allclose(out.strain_energy_J,.5*expected*stroke,rtol=1e-7,atol=0)
    np.testing.assert_allclose(out.prescribed_work_J,out.strain_energy_J,rtol=1e-7,atol=0)
    np.testing.assert_allclose(out.edge_strain_energy[e].total_J,out.strain_energy_J,rtol=1e-8,atol=0)
    assert out.force_residual_N<1e-15 and out.moment_residual_Nm<1e-18
    assert not out.stability_checked
    assert out.backend=="compatible" and out.shear_formulation=="timoshenko_consistent"
    assert out.minimum_chart_margin is None
    assert 0<out.minimum_screw_rotation_margin_rad<=math.pi


def test_finite_force_fixed_rotation_zero_and_ids():
    case=_beam()
    g,a,b,e,m=case
    force=1e-8
    out=_run(case,forces={b:[force,0.,0.]})
    expected=force*.001/(1e6*math.pi*.00006**2)
    np.testing.assert_allclose(out.displacements_m[out.node_ids.index(b),0],expected,atol=0,rtol=1e-10)
    np.testing.assert_allclose(out.applied_force_work_J,out.strain_energy_J,atol=0,rtol=1e-10)
    np.testing.assert_allclose(out.reaction_forces_N[out.node_ids.index(a)],[-force,0,0],atol=0,rtol=1e-10)
    zero=_run(case,prescribed={b:[0.,0.,0.]},rot=[b])
    assert zero.strain_energy_J==zero.prescribed_work_J==0.
    np.testing.assert_array_equal(zero.reaction_forces_N,0.)
    np.testing.assert_array_equal(zero.edge_geometry[e].deformed_segment_arc_lengths_m,zero.edge_geometry[e].initial_segment_arc_lengths_m)
    p={b:[2e-7,1e-7,0.]}
    first=_run(case,prescribed=p,rot=[b])
    second=_run(_beam(True),prescribed=p,rot=[b])
    assert first.node_ids==tuple(reversed(second.node_ids))
    for nid in first.node_ids:
        np.testing.assert_array_equal(first.displacements_m[first.node_ids.index(nid)],second.displacements_m[second.node_ids.index(nid)])
    np.testing.assert_allclose(first.reaction_forces_N,second.reaction_forces_N[::-1],rtol=1e-12,atol=0)
    np.testing.assert_allclose(first.reaction_moments_Nm,second.reaction_moments_Nm[::-1],rtol=1e-12,atol=0)


def test_finite_rejects_unsupported_controls():
    case=_beam();g,a,b,e,m=case
    with pytest.raises(ValueError,match="conflicts"):
        _run(case,prescribed={b:[0.,0,0]},forces={b:[1.,0,0]})
    with pytest.raises(ValueError,match="conflicting"):
        _run(case,rot=[b])
    with pytest.raises(ValueError,match="no applied moments"):
        _run(case,moments_by_id={b:[0.,0,1.]})
    with pytest.raises(ValueError,match="tangent diagnostic"):
        _run(case,tangent_diagnostic=True)
    with pytest.raises(ValueError,match="fully clamped"):
        solve_geometrically_exact_frame_3d(g,length_unit="mm",fixed_node_ids=[],
            material_override=m,backend="compatible",subdivisions=1,load_steps=4)


def test_finite_mixed_load_large_real_amg():
    pytest.importorskip("pyamg")
    side=4
    rng=np.random.default_rng(809)
    xyz=np.array(list(np.ndindex(side,side,side)))
    p=xyz.astype(float)+rng.uniform(-.08,.08,xyz.shape)*((xyz[:,0]>0)&(xyz[:,0]<side-1))[:,None]
    base=2**54+100
    ids=[base+len(p)-1-k for k in range(len(p))]
    edges=[];materials={}
    for k,a in enumerate(xyz):
        for d in [*np.eye(3,dtype=int),np.ones(3,dtype=int)]:
            b=a+d
            if np.any(b>=side):
                continue
            eid=base+len(p)+len(edges)
            edges.append(dict(id=eid,node_i=ids[k],node_j=ids[np.ravel_multi_index(tuple(b),(side,)*3)],radius=.06))
            materials[eid]=Material(youngs_modulus=rng.uniform(.7e6,1.3e6),poissons_ratio=.3)
    graph=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=k,position=v) for k,v in zip(ids,p)],edges=edges))
    assert len(edges)==171
    fixed=[k for k,x in zip(ids,p) if x[0]==0]
    prescribed={k:[2e-7,1e-7,0.] for k,x in zip(ids,p) if x[0]==side-1}
    free=next(k for k in ids if k not in fixed and k not in prescribed)
    force=np.array([0.,1e-8,2e-8])
    out=solve_geometrically_exact_frame_3d(graph,length_unit="mm",
        fixed_node_ids=fixed,prescribed_displacements_m_by_id=prescribed,
        forces_by_id={free:force},material_override=materials,subdivisions=2,
        load_steps=4,backend="compatible",shear_formulation="timoshenko_consistent")
    assert out.node_ids==tuple(ids)
    row={k:i for i,k in enumerate(ids)}
    for k in fixed:
        np.testing.assert_array_equal(out.displacements_m[row[k]],0.)
    for k,v in prescribed.items():
        np.testing.assert_allclose(out.displacements_m[row[k]],v,rtol=1e-15,atol=0)
    np.testing.assert_array_equal(out.reaction_forces_N[row[free]],0.)
    np.testing.assert_allclose(out.reaction_forces_N.sum(axis=0),-force,rtol=1e-6,atol=1e-13)
    work=out.prescribed_work_J+out.applied_force_work_J
    np.testing.assert_allclose(work,out.strain_energy_J,rtol=1e-4,atol=0)
    np.testing.assert_allclose(sum(x.total_J for x in out.edge_strain_energy.values()),
                               out.strain_energy_J,rtol=1e-8,atol=0)
    assert out.force_residual_N<1e-13 and out.moment_residual_Nm<1e-16
    assert all(np.all(x.deformed_segment_arc_lengths_m>0) for x in out.edge_geometry.values())


def test_finite_rejects_mutated_stable_identity():
    case=_beam()
    g,a,b,e,m=case
    g.edges[e].node_i=float(a)
    with pytest.raises(ValueError,match="stable edge identity"):
        _run(case)
    case=_beam()
    g,a,b,e,m=case
    g.nodes[b].position=np.ma.array(g.nodes[b].position,mask=[True,False,False])
    with pytest.raises(ValueError,match="masked"):
        _run(case)
