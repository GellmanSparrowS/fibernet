
"""Analytical checks of applied moments in the existing 3-D beam solve."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fibernet.ml.beam_frame_fem import BeamFrameFEM


@pytest.mark.parametrize("n", [1, 4, 12])
@pytest.mark.parametrize("length_scale", [1.0, 1e3, 1e6])
def test_combined_force_bending_moment_and_torsion(n, length_scale):
    e1,e2,e3=Rotation.from_euler("xyz", [22., 39., -31.], degrees=True).as_matrix().T
    L,r,E=125e-6*length_scale,2.1e-6*length_scale,240e6/(length_scale**2)
    I=np.pi*r**4/4
    beam=BeamFrameFEM(E, .33)
    pos=np.linspace(0,L,n+1)[:,None]*e1
    edges=np.array([np.arange(n),np.arange(1,n+1)])
    f,m,t=1.8e-9,2.5e-14*length_scale,1.2e-14*length_scale
    forces,moments=np.zeros_like(pos),np.zeros_like(pos)
    forces[-1]=f*e2
    moments[-1]=m*e3+t*e1
    out=beam.solve_3d(edges,pos,np.full(n,r),forces,fixed_nodes=[0],damping=0.,moments=moments)
    displacement=f*L**3/(3*E*I)+m*L**2/(2*E*I)
    theta=f*L**2/(2*E*I)+m*L/(E*I)
    twist=t*L/(beam.G*2*I)
    np.testing.assert_allclose(out["u"][-1,:3],e2*displacement,rtol=4e-8,atol=1e-14*length_scale)
    np.testing.assert_allclose(out["u"][-1,3:],e3*theta+e1*twist,rtol=4e-8,atol=1e-10)
    np.testing.assert_allclose(out["reactions"][0,:3],-f*e2,rtol=4e-8,atol=1e-18)
    np.testing.assert_allclose(out["reactions"][0,3:],-(f*L+m)*e3-t*e1,rtol=4e-8,atol=1e-20*length_scale)
    energy=.5*(f*displacement+m*theta+t*twist)
    np.testing.assert_allclose(.5*np.sum(forces*out["u"][:,:3]+moments*out["u"][:,3:]), energy,rtol=4e-8)


def _short_fixture():
    return np.array([[0],[1]]),np.array([[0.,0.,0.],[1.,0.,0.]]),np.array([.05])


def test_fixed_moment_reaction_and_zero_moments_backward_parity():
    beam=BeamFrameFEM(2e5,.3)
    args=_short_fixture()
    legacy=beam.solve_3d(*args,fixed_nodes=[0],damping=0.,forces=np.array([[0.,0.,0.],[0.,.25,0.]]))
    zero=beam.solve_3d(*args,fixed_nodes=[0],damping=0.,forces=np.array([[0.,0.,0.],[0.,.25,0.]]),moments=np.zeros((2,3)))
    for key in ("u","reactions","edge_forces","sigma_bending"):
        np.testing.assert_array_equal(legacy[key],zero[key])
    clamp=beam.solve_3d(*args,fixed_nodes=[0],damping=0.,moments=np.array([[2.,3.,4.],[0.,0.,0.]]))
    np.testing.assert_array_equal(clamp["u"],0.)
    np.testing.assert_array_equal(clamp["reactions"],[[0.,0.,0.,-2.,-3.,-4.],[0.,0.,0.,0.,0.,0.]])


@pytest.mark.parametrize("moments", [
    np.zeros((2,6)), [[1.,2.,3.],[1.,True,3.]], [[1.,2.,3.],[1.,float("nan"),3.]],
    [["1",2.,3.],[1.,2.,3.]], np.ones((2,3),dtype=complex), np.ma.masked_array(np.zeros((2,3)),mask=True)
])
def test_invalid_moments_rejected_before_assembly(moments,monkeypatch):
    beam=BeamFrameFEM(2e5,.3)
    def cannot_assemble(*args):
        raise AssertionError("must validate moments before assembly")
    monkeypatch.setattr(beam,"_assemble_3d_physical_stiffness",cannot_assemble)
    with pytest.raises(ValueError,match="moments"):
        beam.solve_3d(*_short_fixture(),fixed_nodes=[0],moments=moments)



def test_offset_force_preserves_work_and_support_couples_on_a_graph():
    from fibernet import StructureGraph
    from fibernet.sim.nodal_controls import prepare_nodal_controls

    ids=[2**54+7,2**54+11,2**54+3,2**54+53,2**54+25]
    points=np.array([[0.,0.,0.],[1.0,0.,0.],[0.,.8,0.],[.4,.3,1.1],[.7,.4,.8]])
    pairs=[(j,k) for j in range(len(ids)) for k in range(j+1,len(ids))]
    graph=StructureGraph.from_dict({
        "dimension":3,
        "nodes":[dict(id=i,position=p.tolist()) for i,p in zip(ids,points)],
        "edges":[dict(id=2**54+91+3*k,node_i=ids[i],node_j=ids[j],radius=.02)
                 for k,(i,j) in enumerate(pairs)],
    })
    F=np.array([.23,-.14,.51]); arm=np.array([.002,.004,-.006])
    controls=prepare_nodal_controls(graph,fixed_node_ids=ids[:3],forces_by_id={ids[3]:F})
    order=controls.node_ids
    row=order.index(ids[3])
    pos=np.array([graph.nodes[k].position for k in order])
    edges=np.array([[order.index(edge.node_i),order.index(edge.node_j)]
                    for edge in graph.edges.values()]).T
    moments=np.zeros_like(pos);moments[row]=np.cross(arm,F)
    result=BeamFrameFEM(8e6,.35).solve_3d(edges,pos,np.full(edges.shape[1],.02),
                 **controls.fem_kwargs(graph),moments=moments,damping=0.)
    u=result["u"]; reactions=result["reactions"]
    np.testing.assert_allclose(reactions[:3,:3].sum(0),-F,atol=2e-12)
    np.testing.assert_allclose(np.sum(np.cross(pos[:3],reactions[:3,:3])+reactions[:3,3:],axis=0),
                               -np.cross(pos[row]+arm,F),atol=2e-12)
    np.testing.assert_allclose(reactions[3:],0.,atol=2e-12)
    displacement=u[row,:3]+np.cross(u[row,3:],arm)
    np.testing.assert_allclose(.5*F@displacement,.5*u.ravel()@result["K"]@u.ravel(),rtol=2e-11)


def test_moments_only_physical_solution_and_default_regularization():
    beam=BeamFrameFEM(2e5,.3)
    args=_short_fixture()
    moments=np.array([[0.,0.,0.],[.08,0.,.13]])
    physical=beam.solve_3d(*args,fixed_nodes=[0],moments=moments,damping=0.)
    E,G,r=beam.E,beam.G,.05
    I=np.pi*r**4/4
    np.testing.assert_allclose(physical["u"][1],
          [0.,.13/(2*E*I),0.,.08/(2*G*I),0.,.13/(E*I)],rtol=5e-12,atol=3e-14)
    np.testing.assert_allclose(physical["reactions"][0],
          [0.,0.,0.,-.08,0.,-.13],rtol=5e-12,atol=3e-14)
    default=beam.solve_3d(*args,fixed_nodes=[0],moments=moments)
    np.testing.assert_array_equal(default["u"], physical["u"])
    np.testing.assert_array_equal(default["reactions"], physical["reactions"])
    with pytest.warns(UserWarning, match='artificial diagonal'):
        regularized=beam.solve_3d(*args,fixed_nodes=[0],moments=moments,damping=1e-6)
    np.testing.assert_allclose(regularized["reactions"][1],
                               -1e-6*regularized["u"][1],rtol=4e-8,atol=2e-15)

