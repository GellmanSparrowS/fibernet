"""Private verification for the prospective interlayer fiber-contact operator."""
import math
import numpy as np
import pytest
from scipy.integrate import quad
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim import interlayer_fiber_contact as contact
from fibernet.sim.interlayer_fiber_contact import InterlayerFiberContact

_A=.020
_R=.003
_S=.001
_K=2e6
_W=.05

def rods(h,perpendicular):
    g=StructureGraph(dimension=3,tolerance=1e-10)
    p=[[-_A/2,0,0],[_A/2,0,0]]
    p+=([[0,-_A/2,h],[0,_A/2,h]] if perpendicular else [[-_A/2,0,h],[_A/2,0,h]])
    ids=[g.add_node(q) for q in p]
    a=g.add_edge(ids[0],ids[1],radius=.0014)
    b=g.add_edge(ids[2],ids[3],radius=.0016)
    return g,[a],[b]

def solver(g,a,b,**opts):
    return InterlayerFiberContact(g,group_a_edge_ids=a,group_b_edge_ids=b,
               repulsion_stiffness_J_per_m4=_K,work_per_pair_length_J_per_m2=opts.pop('w',_W),
               interaction_range_m=_S,**opts)

def independent_rod_energy(h,cross,work):
    """Use the separation measure, not the moment quadrature or its kernel."""
    cut=max(0,(_R+_S)**2-h*h)
    if cut==0:
        return 0.
    def d2_density(t):
        d2=h*h+t
        g=(d2-_R**2)/(2*_R)
        if g<0:
            return .5*_K*g*g-work
        z=min(1.,(d2-_R**2)/((_R+_S)**2-_R**2))
        return work*(-1+10*z**3-15*z**4+6*z**5)
    br=max(0.,_R**2-h*h)
    if cross:
        return math.pi*quad(d2_density,0,cut,epsabs=1e-18,points=[br])[0]
    return 2*quad(lambda u:(_A-u)*d2_density(u*u),0,math.sqrt(cut),epsabs=1e-18,points=[math.sqrt(br)])[0]

@pytest.mark.parametrize('perp',(True,False))
@pytest.mark.parametrize('h',(.0027,.0032,.00395,.00405))
def test_pair_has_independent_energy_and_zero_net_force_or_torque(h,perp):
    g,a,b=rods(h,perp)
    m=solver(g,a,b,quadrature_order=12)
    x=m.evaluate()
    e=independent_rod_energy(h,perp,_W)
    assert x.energy_J==pytest.approx(e,rel=2e-5,abs=1e-14)
    assert x.energy_J==pytest.approx(x.repulsive_energy_J+x.cohesive_energy_J,abs=1e-18)
    p=np.array([n.position for n in g.nodes.values()])
    np.testing.assert_allclose(np.sum(x.forces_N,axis=0),0,atol=1e-14)
    np.testing.assert_allclose(np.sum(np.cross(p,x.forces_N),axis=0),0,atol=1e-14)
    if h>_R+_S:
        assert x.energy_J==0 and not x.forces_N.any()
    elif h>_R:
        assert x.repulsive_energy_J==0 and x.cohesive_energy_J<0
        assert x.forces_N[2:,2].sum()<0.
        z=solver(g,a,b,w=0.).evaluate()
        assert z.energy_J==0 and not z.forces_N.any()
    else:
        assert x.repulsive_energy_J>0 and x.cohesive_energy_J<0

def test_finite_difference_is_nodal_force_with_frozen_positions():
    g,a,b=rods(.0033,True)
    p={i:n.position for i,n in g.nodes.items()}
    M=solver(g,a,b)
    q=M.evaluate(p)
    for row,i in enumerate(q.node_ids):
        for d in range(3):
            dx=2e-8*np.eye(3)[d]
            u=M.evaluate({**p,i:p[i]+dx}).energy_J
            v=M.evaluate({**p,i:p[i]-dx}).energy_J
            assert q.forces_N[row,d]==pytest.approx(-(u-v)/4e-8,abs=2e-11)
    with pytest.raises(ValueError,match='WRITEABLE'):
        q.forces_N.setflags(write=True)

def test_both_graph_work_budgets_fail_closed(monkeypatch):
    from fibernet.sim import interlayer_fiber_contact as m
    g,a,b=rods(.0032,True)
    c=solver(g,a,b)
    with monkeypatch.context() as patch:
        patch.setattr(m,'MAX_PANEL_SCANS',1)
        with pytest.raises(ValueError,match='graph panel-scan budget'):
            c.evaluate()
    with monkeypatch.context() as patch:
        patch.setattr(m,'MAX_QUADRATURE_SAMPLES',1)
        with pytest.raises(ValueError,match='graph quadrature budget'):
            c.evaluate()

def test_refuses_curved_or_shared_graph_partitions_and_invalid_parameters():
    g,a,b=rods(.0031,False)
    with pytest.raises(ValueError,match='partition'):
        solver(g,a,a)
    with pytest.raises(ValueError,match='quadrature_order'):
        solver(g,a,b,quadrature_order=8.0)
    g.edges[b[0]].internal_points=np.array([[0.,.0001,.0031]])
    with pytest.raises(ValueError,match='straight'):
        solver(g,a,b)
    g.edges[b[0]].internal_points=None
    g.edges[b[0]].node_i=g.edges[a[0]].node_i
    with pytest.raises(ValueError,match='must not share'):
        solver(g,a,b)


def test_grazing_zero_samples_do_not_certify_absence_of_interaction():
    g,a,b=rods(.004-1e-10,True)
    for order in (8,12):
        r=solver(g,a,b,quadrature_order=order).evaluate()
        assert .004-1e-10 < _R+_S
        assert r.candidate_pairs==1 and r.zero_sampled_energy_candidates==1
        assert r.energy_J==0 and not r.forces_N.any()


def test_centerline_crossing_is_soft_not_a_hard_collision():
    g,a,b=rods(0.,True)
    r=solver(g,a,b,w=0.).evaluate()
    assert r.repulsive_energy_J>0 and np.isfinite(r.forces_N).all()
    # A symmetric coincidence gives no relative rigid-body push to untangle it.
    assert np.max(abs(r.forces_N[:2].sum(axis=0)))<1e-14
    assert np.max(abs(r.forces_N[2:].sum(axis=0)))<1e-14


R = 3e-3
REACH = 8e-6
WORK = 0.02
K = 2e6


def _fixture(height, endpoint, rotated, order):
    a = 20e-3
    xyz = np.array([[0 if endpoint else -a, 0, 0], [a, 0, 0],
                    [0, -a, height], [0, a, height]], dtype=float)
    rotation = np.eye(3)
    if rotated:
        rotation = np.array([[.8, -.6, 0.], [.36, .48, -.8], [.48, .64, .60]])
        xyz = xyz @ rotation + np.array([.003, -.002, .001])
    graph = StructureGraph(dimension=3, tolerance=1e-12)
    node_ids = [graph.add_node(p) for p in xyz]
    edge_a = graph.add_edge(node_ids[0], node_ids[1], radius=R/2)
    edge_b = graph.add_edge(node_ids[2], node_ids[3], radius=R/2)
    model = contact.InterlayerFiberContact(
        graph, group_a_edge_ids=[edge_a], group_b_edge_ids=[edge_b],
        repulsion_stiffness_J_per_m4=K, work_per_pair_length_J_per_m2=WORK,
        interaction_range_m=REACH, quadrature_order=order,
    )
    return model, node_ids, xyz, rotation


def _reference(height, endpoint):
    # For crossed straight axes, polar integration gives a disk, halved
    # when the projected intersection lies at one end of a segment.
    diameter_band = REACH*(2*R+REACH)
    inner = (R-height)*(R+height)
    outer = (R+REACH-height)*(R+REACH+height)
    if outer <= 0:
        return 0., 0., 0.
    positive = max(inner,0.)
    t = min(1.,outer/diameter_band)
    shape = t**3*(10-15*t+6*t*t)
    integral = t**4*(2.5-3*t+t*t)
    area = math.pi*(.5 if endpoint else 1.)
    return (area*K*positive**3/(24*R**2),
            -area*WORK*(positive+diameter_band*integral),
            area*height*(K*positive**2/(4*R**2)-2*WORK*shape))


@pytest.mark.parametrize("overlap_um", [-10., -7.99, -3., 0., 1., 40.])
@pytest.mark.parametrize("endpoint", [False, True])
@pytest.mark.parametrize("rotation,order", [(False,8),(True,12)])
def test_narrow_support_matches_independent_crossed_axis_integral(overlap_um, endpoint, rotation, order):
    height = R-overlap_um*1e-6
    m,ids,xyz,frame = _fixture(height,endpoint,rotation,order)
    report = m.evaluate()
    rep,coh,normal = _reference(height,endpoint)
    assert report.repulsive_energy_J == pytest.approx(rep, rel=3e-8, abs=1e-25)
    assert report.cohesive_energy_J == pytest.approx(coh, rel=3e-8, abs=1e-25)
    pair_force = report.forces_N[2:].sum(axis=0)
    assert np.dot(pair_force,frame[2]) == pytest.approx(normal, rel=3e-8, abs=1e-20)
    np.testing.assert_allclose(report.forces_N.sum(axis=0), 0., atol=1e-14)
    np.testing.assert_allclose(np.cross(xyz,report.forces_N).sum(axis=0),0.,atol=1e-16)
    if not endpoint:
        step=4e-10
        moved=np.zeros_like(xyz); moved[2:]=step*frame[2]
        minus=m.evaluate(dict(zip(ids,xyz-moved))).energy_J
        plus=m.evaluate(dict(zip(ids,xyz+moved))).energy_J
        assert (minus-plus)/(2*step)==pytest.approx(normal,rel=4e-3,abs=2e-14)


@pytest.mark.parametrize("limit, phrase", [
    ("MAX_PANEL_SCANS", "panel-scan budget"),
    ("MAX_QUADRATURE_SAMPLES", "quadrature budget"),
])
def test_narrow_support_keeps_existing_work_limits(monkeypatch,limit,phrase):
    model,*_=_fixture(R-1e-6,False,False,12)
    monkeypatch.setattr(contact,limit,0)
    with pytest.raises(ValueError,match=phrase):
        model.evaluate()



def test_segmented_curve_resolves_both_separated_normal_contact_patches():
    """Curve by straight subdivisions, with an independent line-measure reference."""
    from scipy.optimize import brentq

    length = .04
    amplitude = .00065

    def height(t):
        return _R + .00021 + amplitude * np.cos(4 * np.pi * t) + .00031 * (t - .5)

    def reference(lo, mid, hi):
        entry = brentq(lambda t: height(t) - _R, lo, mid)
        exit_ = brentq(lambda t: height(t) - _R, mid, hi)

        def terms(t):
            slope = -.00065 * 4 * np.pi * np.sin(4 * np.pi * t) + .00031
            gap2 = max(0., _R**2 - height(t)**2)
            # Exact integral along the straight fiber: support is safely away
            # from either end. The curved fiber uses reference arclength.
            measure = np.hypot(length, slope)
            return (2 * _K / (15 * _R**2) * measure * gap2**2.5,
                    2 * _K / (3 * _R**2) * measure * height(t) * gap2**1.5)

        return [quad(lambda t: terms(t)[i], entry, exit_, epsabs=1e-18)[0] for i in (0, 1)]

    expected = np.array([reference(0., .25, .5), reference(.5, .75, 1.)])
    g = StructureGraph(dimension=3, tolerance=1e-10)
    a, b = [g.add_node([x, 0., 0.]) for x in (0., length)]
    lower = [g.add_edge(a, b, radius=_R / 2)]
    t = np.linspace(0., 1., 129)
    nodes = [g.add_node([length * s, 0., height(s)]) for s in t]
    upper = [g.add_edge(i, j, radius=_R / 2) for i, j in zip(nodes[:-1], nodes[1:])]
    result = solver(g, lower, upper, w=0., quadrature_order=12).evaluate()
    rows = {node: i for i, node in enumerate(result.node_ids)}
    z_forces = np.array([result.forces_N[rows[node], 2] for node in nodes])

    assert result.cohesive_energy_J == 0.
    assert result.energy_J == pytest.approx(expected[:, 0].sum(), rel=.004)
    np.testing.assert_allclose([z_forces[t < .5].sum(), z_forces[t > .5].sum()],
                               expected[:, 1], rtol=.004, atol=0.)
    assert z_forces[t == .5].item() == 0.
    np.testing.assert_allclose(result.forces_N.sum(axis=0), 0., atol=1e-13)


@pytest.mark.parametrize("order", (8, 12))
def test_repulsion_resolves_a_narrow_strip_between_parallel_fibers(order):
    h = _R - 3e-8
    half = math.sqrt((_R-h)*(_R+h))
    length = 300 * half
    graph = StructureGraph(dimension=3, tolerance=1e-10)
    point = np.array([[0., 0., 0.], [length, 0., 0.],
                      [0., 0., h], [length, 0., h]])
    ids = [graph.add_node(p) for p in point]
    a = graph.add_edge(ids[0], ids[1], radius=_R/2)
    b = graph.add_edge(ids[2], ids[3], radius=_R/2)
    model = solver(graph, [a], [b], w=0., quadrature_order=order)
    # Integrate the difference of axial coordinates first. The overlap
    # measure at signed offset x is length - abs(x).
    coeff = _K/(8*_R*_R)
    reference_e = coeff*(16*length*half**5/15 - half**6/3)
    reference_f = 4*coeff*h*(4*length*half**3/3 - half**4/2)
    result = model.evaluate()
    rows = [result.node_ids.index(i) for i in ids[2:]]
    assert result.cohesive_energy_J == 0.
    assert result.energy_J / reference_e == pytest.approx(1., rel=2e-7)
    assert result.forces_N[rows, 2].sum()/reference_f == pytest.approx(1., rel=2e-7)
    rotation = np.array([[.8, 0., -.6], [0., 1., 0.], [.6, 0., .8]])
    transformed = model.evaluate(dict(zip(ids, point@rotation.T+[.01, -.018, .02])))
    assert transformed.energy_J / reference_e == pytest.approx(1., rel=2e-7)
    np.testing.assert_allclose(transformed.forces_N, result.forces_N@rotation.T,
                               rtol=2e-7, atol=2e-7*reference_f)
