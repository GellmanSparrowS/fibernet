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


@pytest.mark.parametrize("length_um", [2., 100.])
@pytest.mark.parametrize("thickness_um, eps_r", [(0., 1.), (150., 1.), (150., 4.6), (150., 0.7)])
def test_net_neutral_fibers_are_not_locally_uncharged(length_um, thickness_um, eps_r):
    h, spacing, q = 30., 60., 2e-15
    graph = StructureGraph(dimension=3, tolerance=1e-7)
    nodes = [graph.add_node([x, y, h], merge=False)
             for y in (-spacing/2, spacing/2) for x in (0., length_um)]
    first = graph.add_edge(nodes[0], nodes[1], radius=0.1)
    second = graph.add_edge(nodes[2], nodes[3], radius=0.1)
    edge_rows = {first: 4, second: 5}
    kwargs = dict(length_unit="um", grounded_slab=(thickness_um*1e-6, eps_r))
    neutral = electrostatic_loads(graph, {first: q, second: -q}, edge_rows, **kwargs)
    zero = electrostatic_loads(graph, {first: 0., second: 0.}, edge_rows, **kwargs)
    assert not np.any(zero.forces_N) and zero.potential_J == 0.
    assert not np.any(zero.collector_reaction_N)
    # Average inverse-cube kernel over all pairs of points on parallel,
    # uniformly charged segments. A single image plane gives the
    # self-image attraction minus the opposite-charge cross-image term.
    L, a = length_um*1e-6, spacing*1e-6

    def mean_kernel(d):
        return 2/(d*d*(np.hypot(d,L)+d))

    def ideal_ground_reaction(z):
        return 2*K*q*q*z*(mean_kernel(z)-mean_kernel(np.hypot(z,a)))

    # Reflection coefficient expanded by powers of the dielectric contrast:
    # r - (1-r**2) * sum(r**(n-1) * exp(-2*n*t*k), n>=1).
    r=(1-eps_r)/(1+eps_r)
    z, t = 2*h*1e-6, thickness_um*1e-6
    want = -r*ideal_ground_reaction(z) + (1-r*r)*sum(
        r**(n-1)*ideal_ground_reaction(z+2*n*t) for n in range(1,161))
    np.testing.assert_allclose(neutral.collector_reaction_N, [0.,0.,want], rtol=2e-8, atol=5e-24)
    np.testing.assert_allclose(neutral.forces_N.sum(0), -np.asarray(neutral.collector_reaction_N), atol=5e-24)
    assert abs(want) > 1e-14


def test_unequal_height_lateral_screening_through_public_api():
    from fibernet.sim.electrostatics import GroundedPlanarCollector, evaluate_electrostatic_loads

    length, spacing, lower, q = 100e-6, 40e-6, 5e-6, 5e-15
    nodes, weights = np.polynomial.legendre.leggauss(96)
    u = 0.5 * length * (1 + nodes)

    def lateral_kernel(dz):
        # Integrate the triangular overlap of two parallel line charges.
        return length * np.dot(weights, (length - u) / (spacing**2 + dz**2 + u**2)**1.5)

    def observe(upper, upper_sign, collector):
        graph = StructureGraph(dimension=3, tolerance=1e-14)
        graph._next_node_id = 2**53 + 201
        graph._next_edge_id = 2**53 + 401
        charge, parent, upper_nodes = {}, {}, set()
        for line, (y, z, sign) in enumerate(((0., lower, 1), (spacing, upper, upper_sign))):
            r = (0., 0.25, 0.625, 1.)
            ids = [graph.add_node([t*length, y, z], merge=False) for t in r]
            if line:
                upper_nodes.update(ids)
            for i, (a, b) in enumerate(zip(ids, ids[1:])):
                eid = graph.add_edge(a, b, radius=1e-6)
                charge[eid] = sign * q * (r[i+1] - r[i])
                parent[eid] = 2**53 + 501 + line
        loads = evaluate_electrostatic_loads(graph, charge, parent, length_unit="m", collector=collector)
        return sum(f[1] for n, f in zip(loads.node_ids, loads.forces_N) if n in upper_nodes)

    cases = [(None, lambda z: 0.),
             (GroundedPlanarCollector(), lambda z: -lateral_kernel(z + lower))]
    r, t = -0.6, 20e-6
    cases.append((GroundedPlanarCollector(t, 4.), lambda z:
        r*lateral_kernel(z + lower) - (1-r*r)*sum(
            r**(j-1)*lateral_kernel(z + lower + 2*j*t) for j in range(1, 100))))
    results = []
    for collector, correction in cases:
        samples = []
        for upper in (6e-6, 30e-6):
            wanted = K * (q/length)**2 * spacing * (lateral_kernel(upper-lower) + correction(upper))
            for sign in (1, -1):
                measured = observe(upper, sign, collector)
                np.testing.assert_allclose(measured, sign*wanted, rtol=2e-9, atol=0.)
                if sign == 1:
                    samples.append(measured)
        results.append(samples[1] / samples[0])
    assert results[0] < 1 < results[2] < results[1]

@pytest.mark.parametrize("shift",[0.,64.])
@pytest.mark.parametrize("fraction",[0.,1.9999,2.0001])
def test_lateral_image_routing_keeps_signed_endpoint_loads(monkeypatch, shift, fraction):
    from fibernet.sim import _electrostatic_ground as ground

    length=50e-6
    x=np.array([[0.,0.,.07],[1.,0.,.07],[0.,fraction,.08],
                [.6,fraction+.45,.12]])*length
    x[:,:2]+=shift
    edges=np.array([[0,1],[2,3]])
    q=np.array([4e-15,-6e-15])
    def adaptive(rule, a, b):
        image=b*np.array([1.,1.,-1.])
        return rule(a,image,1e-12)
    integrate=ground.distribution
    expected=np.zeros_like(x)
    work=0.
    unsigned=0.
    for i,j in ((0,0),(0,1),(1,1)):
        u,f,_=adaptive(integrate,x[edges[i]],x[edges[j]])
        weight=-K*q[i]*q[j]*(.5 if i==j else 1.)
        expected[edges[i]]+=weight*f[:2]
        expected[edges[j]]+=weight*f[2:]*np.array([1.,1.,-1.])
        work+=weight*u
        unsigned+=np.sum(np.abs(weight*f))
    calls=[]
    def record(a,b,limit):
        calls.append(1)
        return integrate(a,b,limit)
    monkeypatch.setattr(ground,"distribution",record)
    result,energy=ground_load(x,edges,q,0.,1.,K)
    assert len(calls)==(2 if fraction>2. else 3)
    np.testing.assert_allclose(result,expected,rtol=0.,atol=1e-10*unsigned)
    np.testing.assert_allclose(energy,work,rtol=1e-10,atol=1e-30)


def test_lateral_routing_preserves_the_near_length_ratio_guard():
    x=np.array([[0.,0.,2e-6],[.002,0.,2e-6],[0.,.005,3e-6],[1e-9,.005,3e-6]])
    with pytest.raises(ValueError,match="lengths differ by more than"):
        ground_load(x,np.array([[0,1],[2,3]]),np.array([2e-15,-2e-15]),0.,1.,K)

