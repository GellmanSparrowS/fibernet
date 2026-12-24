"""Synthetic thermal relaxation to periodic conduction and solid DC."""
import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import homogenize_periodic_frame
from fibernet.sim.linear_transport import solve_periodic_linear_transport
from fibernet.sim.tet4_dc import solve_dc_tet4
from test_periodic_frame_homogenization import coupled, VOIGT
from test_tet4_dc_tensor import fixture, voltages


def test_thermal_fluctuations_to_periodic_and_solid_conduction():
    original, shifts, materials = coupled()
    # Scale the synthetic beam topology to millimetre size so the
    # homogenized electrical tensor fits the solid pilot's SI range.
    raw=original.to_dict()
    for n in raw['nodes']:n['position']=(1e-3*np.asarray(n['position'])).tolist()
    for e in raw['edges']:e['radius']*=1e-3
    g=StructureGraph.from_dict(raw)
    ids=sorted(g.nodes); eids=sorted(g.edges);cell=np.eye(3)*1e-3
    points=np.array([g.nodes[k].position for k in ids]);row={k:i for i,k in enumerate(ids)}
    ends=np.array([(row[g.edges[k].node_i],row[g.edges[k].node_j]) for k in eids])
    d=points[ends[:,1]]-points[ends[:,0]]+np.array([shifts[k] for k in eids])@cell.T
    L=np.linalg.norm(d,axis=1)
    conductance=5e-3*(1+.03*np.arange(len(eids)))
    alpha=np.linspace(1e-5,5e-5,len(eids))
    def mechanical(a):
        return homogenize_periodic_frame(g,cell,shifts,length_unit='m',
            material_override=materials,thermal_expansion_per_K_by_edge_id=dict(zip(eids,a)))
    def electrical(H,u,t,c):
        data=g.to_dict()
        for n in data["nodes"]:
            j=row[n['id']];n["position"]=(points[j]+t*(H@points[j]+u[j])).tolist()
        return solve_periodic_linear_transport(StructureGraph.from_dict(data),
            (np.eye(3)+t*H)@cell,shifts,dict(zip(eids,c)),length_unit='m')
    base=electrical(np.zeros((3,3)),np.zeros_like(points),0,conductance)
    K=base.conductivity_S_per_m
    assert base.edge_ids==tuple(eids) and base.winding_rank==3
    uniform=mechanical(np.full(len(eids),2e-5))
    H=np.einsum('a,aij->ij',uniform.stress_free_expansion_per_K,VOIGT)
    # Uniform geometrical scaling and constant material conductivity:
    # conductance scales by length, and effective spatial K stays unchanged.
    free=electrical(H,uniform.stress_free_translation_fluctuation_m_per_K,100.,conductance*1.002)
    np.testing.assert_allclose(free.conductivity_S_per_m,K,rtol=1e-10,atol=1e-10)
    thermal=mechanical(alpha)
    assert thermal.mechanical.fluctuation_node_ids==tuple(ids)
    I=base.edge_current_A_per_lattice_V@cell.T
    Q=np.einsum("mi,mj,m->mij",I,I,1/conductance)/np.linalg.det(cell)
    b=fixture(); v=voltages(b)
    def solid(C):
        return solve_dc_tet4(b,conductivity_S_per_m_by_material={1:C},electrode_voltage_V_by_id=v)
    result=solid(K)
    xyz=b.points*1e-3; V=np.abs(np.linalg.det(xyz[b.tetrahedra[:,1:]]-xyz[b.tetrahedra[:,0,None]]))/6
    grad=-np.linalg.solve(K,result.current_density_A_per_m2.T).T
    # Two thermal mechanical boundary conditions, explicit section expansion
    # and constant resistivity (not an inferred constitutive law).
    for H,u in ((np.zeros((3,3)),thermal.constrained_translation_fluctuation_m_per_K),
                (np.einsum('a,aij->ij',thermal.stress_free_expansion_per_K,VOIGT),
                 thermal.stress_free_translation_fluctuation_m_per_K)):
        dd=d@H.T+u[ends[:,1]]-u[ends[:,0]]
        dl=np.einsum('mi,mi->m',d,dd)/L**2
        deriv=H@K+K@H.T-np.trace(H)*K+np.einsum('m,mij->ij',2*alpha-dl,Q)
        h=.01;tensors=[]
        for t in (-h,h):
            c=conductance*(1+alpha*t)**2*L/np.linalg.norm(d+t*dd,axis=1)
            tensors.append(electrical(H,u,t,c).conductivity_S_per_m)
        np.testing.assert_allclose((tensors[1]-tensors[0])/(2*h),deriv,rtol=2e-6,atol=1e-9)
        target=np.einsum('m,mi,ij,mj',V,grad,deriv,grad)
        obtained=(solid(tensors[1]).total_joule_power_W-solid(tensors[0]).total_joule_power_W)/(2*h)
        np.testing.assert_allclose(obtained,target,rtol=2e-6,atol=1e-12)
