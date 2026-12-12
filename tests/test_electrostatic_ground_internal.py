import numpy as np
import pytest

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim._electrostatic_collector import EPS0
from fibernet.sim._electrostatic_ground import ground_load
from fibernet.sim._electrostatic_loads import electrostatic_loads


K = 1.0/(4*np.pi*EPS0)


@pytest.mark.parametrize("ratio",[.3099, .3101, .9, 7.999999, 8., 8.000001])
def test_projected_distance_switch_preserves_closed_image_force(ratio):
    L,q=70e-6,2e-15
    h=ratio*L/2
    z=np.array([[0.,0.,h],[L,0.,h]])
    f,u=ground_load(z,np.array([[0,1]]),np.array([q]),0.,1.,K)
    separation=2*h
    aspect=L/separation
    known=2*K*(q/L)**2*aspect**2/(np.hypot(1.,aspect)+1.)
    energy=-K*(q/L)**2*(L*np.arcsinh(aspect)-L**2/(np.hypot(L,separation)+separation))
    np.testing.assert_allclose(f.sum(0),[0,0,-known],rtol=1e-10,atol=1e-26)
    np.testing.assert_allclose(u,energy,rtol=1e-11,atol=0.)


def test_vertical_self_image_and_reflecting_lower_eps():
    h,H,q=1e-6,100e-6,3e-15
    z=np.array([[0.,0.,h],[0.,0.,H]])
    edge=np.array([[0,1]])
    charge=np.array([q])
    f,_=ground_load(z,edge,charge,0.,1.,K)
    known=K*(q/(H-h))**2*np.log((h+H)**2/(4*h*H))
    np.testing.assert_allclose(f.sum(0),[0,0,-known],rtol=2e-10,atol=1e-25)
    # A low-permittivity layer with deep ground can be repulsive. Do not
    # force the result to be negative, or swap the material contrast sign.
    p,_=ground_load(z,edge,charge,1e-3,1/6,K)
    assert p.sum(0)[2]>0


def test_graph_slab_is_distinct_and_split_is_invariant():
    scale=1e-6
    g=StructureGraph(dimension=3,tolerance=1e-6)
    g._next_node_id=2**53+201
    a,b,c=[g.add_node([x,0,15.],merge=False) for x in (0.,40.,80.)]
    whole=g.add_edge(a,c,radius=1.)
    t1=g.add_edge(a,b,radius=1.)
    t2=g.add_edge(b,c,radius=1.)
    w=electrostatic_loads(g,{whole:4e-15},{whole:5},length_unit="um",grounded_slab=(150*scale,4.6))
    p=electrostatic_loads(g,{t1:2e-15,t2:2e-15},{t1:5,t2:5},length_unit="um",grounded_slab=(150*scale,4.6))
    assert w.node_ids==p.node_ids==(a,b,c)
    np.testing.assert_allclose(w.collector_reaction_N,p.collector_reaction_N,rtol=1e-10,atol=1e-24)
    np.testing.assert_allclose(w.potential_J,p.potential_J,rtol=1e-11,atol=0)
    z=electrostatic_loads(g,{whole:0.},{whole:5},length_unit="um",grounded_slab=(0.,1.))
    assert not np.any(z.forces_N) and z.potential_J==0.
    with pytest.raises(ValueError,match="not both"):
        electrostatic_loads(g,{whole:4e-15},{whole:5},length_unit="um",grounded_slab=(0.,1.),sheet=(.001,.001,0.))
    g.nodes[c].position=np.array([80.,0.,.8])
    with pytest.raises(ValueError,match="overlaps"):
        electrostatic_loads(g,{whole:4e-15},{whole:5},length_unit="um",grounded_slab=(0.,1.))


def test_thin_many_near_images_is_bounded_before_quadrature(monkeypatch):
    from fibernet.sim import _electrostatic_ground as ground
    def fail(*unused):
        raise AssertionError("must reject before entering near loop")
    monkeypatch.setattr(ground,"distribution",fail)
    n=6
    z=np.zeros((2*n,3));z[:,2]=2.5e-6; z[1::2,0]=800e-6
    with pytest.raises(ValueError,match="too many near-image integrals"):
        ground_load(z,np.arange(2*n).reshape(n,2),np.full(n,4e-15),1e-9,6.,K)



def test_near_budget_uses_same_classification_at_rounded_boundary(monkeypatch):
    from fibernet.sim import _electrostatic_ground as ground
    def fail(*unused):
        raise AssertionError("must reject before entering near loop")
    monkeypatch.setattr(ground,"distribution",fail)
    n=44
    z=np.zeros((2*n,3))
    z[:,1]=np.repeat(.02*np.arange(n),2)
    z[:,2]=.08288269983940355
    z[1::2,0]=.696635155750157
    with pytest.raises(ValueError,match="too many near-image integrals"):
        ground_load(z,np.arange(2*n).reshape(n,2),np.full(n,4e-15),
                    .025095749301870786,2.,K)
