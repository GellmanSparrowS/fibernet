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


@pytest.mark.parametrize("work", (0.0, 0.05))
def test_transverse_screen_skips_disjoint_parallel_fibers(monkeypatch, work):
    graph = StructureGraph(dimension=3, tolerance=1e-10)
    axis = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    normal = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2.0)
    first = np.array([-0.015 * axis, 0.015 * axis])
    second = first + 0.0018 * normal
    ids = [graph.add_node(q) for q in np.vstack((first, second))]
    left = graph.add_edge(*ids[:2], radius=0.0005)
    right = graph.add_edge(*ids[2:], radius=0.0005)
    model = InterlayerFiberContact(
        graph, group_a_edge_ids=[left], group_b_edge_ids=[right],
        repulsion_stiffness_J_per_m4=2e6, work_per_pair_length_J_per_m2=work,
        interaction_range_m=0.0003, quadrature_order=8,
    )

    def unexpected_pair(*args, **kwargs):
        pytest.fail("transversely separated segments reached the pair kernel")

    monkeypatch.setattr(contact, "_pair", unexpected_pair)
    result = model.evaluate()
    assert result.candidate_pairs == result.zero_sampled_energy_candidates == 1
    assert result.scanned_panels == result.quadrature_samples == 0
    assert result.energy_J == 0.0
    assert not np.any(result.forces_N)


def test_projection_keeps_repulsive_panel_admission():
    graph = StructureGraph(dimension=3, tolerance=1e-10)
    first = np.array([[-0.15, -0.15, 0], [0.15, 0.15, 0]])
    second = first + [-0.002, 0.002, 0]
    ids = [graph.add_node(q) for q in np.vstack((first, second))]
    left = graph.add_edge(*ids[:2], radius=0.0005)
    right = graph.add_edge(*ids[2:], radius=0.0005)
    model = InterlayerFiberContact(
        graph, group_a_edge_ids=[left], group_b_edge_ids=[right],
        repulsion_stiffness_J_per_m4=2e6, work_per_pair_length_J_per_m2=0,
        interaction_range_m=0.001, quadrature_order=8,
    )
    with pytest.raises(ValueError, match="requires too many panels"):
        model.evaluate()


def test_projection_preserves_rotated_network_forces_and_stable_ids(monkeypatch):
    graph = StructureGraph(dimension=3, tolerance=1e-11)
    groups = []
    for layer, angle in enumerate((0.4, 0.49)):
        grid = np.indices((5, 5)).reshape(2, -1).T * 0.006 - 0.012
        rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        xy = grid @ rotate.T + layer * np.array([0.0025, -0.0008])
        ids = np.array([graph.add_node([x, y, 0.00298 * layer]) for x, y in xy]).reshape(5, 5)
        group = []
        for i in range(5):
            for j in range(5):
                for di, dj in ((1, 0), (0, 1)):
                    if i + di < 5 and j + dj < 5:
                        group.append(graph.add_edge(ids[i, j], ids[i + di, j + dj], radius=0.0015))
        groups.append(group)

    record = graph.to_dict()
    node_offset, edge_offset = 2**53 + 149, 2**54 + 91
    record["next_node_id"] += node_offset
    record["next_edge_id"] += edge_offset
    for node in record["nodes"]:
        node["id"] += node_offset
    for edge in record["edges"]:
        edge["id"] += edge_offset
        edge["node_i"] += node_offset
        edge["node_j"] += node_offset
    graph = StructureGraph.from_dict(record)
    model = InterlayerFiberContact(
        graph, group_a_edge_ids=[i + edge_offset for i in groups[0]],
        group_b_edge_ids=[i + edge_offset for i in reversed(groups[1])],
        repulsion_stiffness_J_per_m4=2e6, work_per_pair_length_J_per_m2=0.0,
        interaction_range_m=0.001, quadrature_order=8,
    )
    pose = {
        i: np.array([0.8 * x - 0.6 * z, y, 0.6 * x + 0.8 * z]) + [0.03, -0.04, 0.06]
        for i, (x, y, z) in reversed([(k, node.position) for k, node in graph.nodes.items()])
    }
    screened = model.evaluate(pose)
    monkeypatch.setattr(
        InterlayerFiberContact, "_projected_contact_pairs",
        lambda self, segments, radii, reaches, ratios, candidates: (np.argwhere(candidates), 0),
    )
    full = model.evaluate(pose)
    assert full.node_ids == screened.node_ids == tuple(graph.nodes)
    assert full.energy_J == screened.energy_J and full.energy_J > 0
    assert np.array_equal(full.forces_N.view("u8"), screened.forces_N.view("u8"))
    assert screened.candidate_pairs == full.candidate_pairs
    assert screened.zero_sampled_energy_candidates == full.zero_sampled_energy_candidates
    assert screened.quadrature_samples < full.quadrature_samples


@pytest.mark.parametrize("endpoint,current", [
    ((0.004336508433849505, 0.004321307240667848, 0.0054050759813425945),
     (0.0028620955663406734, 0.00285206277884078, 0.0035673501476861124)),
    ((0.004714619889585427, 0.0054279238417241195, 0.005378030033142318),
     (0.005893274861981783, 0.006784904802155149, 0.006722537541427897)),
])
def test_projection_preserves_scalar_stretch_boundary(monkeypatch, endpoint, current):
    graph = StructureGraph(dimension=3, tolerance=1e-11)
    radius = 0.0005
    end = np.array(endpoint)
    normal = np.cross(end, [0, 0, 1])
    shift = 0.0016 * normal / np.linalg.norm(normal)
    angle = 0.025
    q = np.array([[np.cos(angle), -np.sin(angle), 0],
                  [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    base = np.array([[0, 0, 0], end, shift, shift + q @ end])
    ids = [graph.add_node(row) for row in base]
    left = graph.add_edge(*ids[:2], radius=radius)
    right = graph.add_edge(*ids[2:], radius=radius)
    model = InterlayerFiberContact(
        graph, group_a_edge_ids=[left], group_b_edge_ids=[right],
        repulsion_stiffness_J_per_m4=2e6, work_per_pair_length_J_per_m2=0,
        interaction_range_m=0.001, quadrature_order=8,
    )
    positions = dict(zip(ids, base))
    positions[ids[1]] = current
    seen = []
    def witness(*args, **kwargs):
        seen.append(True)
        return 0.0, np.zeros((4, 3)), (0, 0), (0.0, 0.0)

    # Some BLAS/CPU builds round these exact witnesses to the accepted side.
    # The portable contract is deferral to the original per-pair validator if
    # the graph-level check admits them, rather than assuming that rounding.
    monkeypatch.setattr(contact, "_pair", witness)
    try:
        model.evaluate(positions)
    except ValueError as exc:
        assert "current/reference edge length" in str(exc)
    else:
        assert seen == [True]


@pytest.mark.parametrize("order", (8, 12))
def test_mixed_contact_resolves_narrow_repulsion_through_attraction(order):
    length, radius, reach, stiffness = 20e-6, 4e-6, 4e-6, 1e12
    h = radius - 3e-9
    # The supported disk in material-coordinate space lies fully inside the
    # two orthogonal segments, so the normal force is 2*pi*h times the
    # pair-potential density at the minimum squared distance.
    penetration = (radius-h)*(radius+h)/(2*radius)
    density = 0.5 * stiffness * penetration**2
    work = 0.9 * density
    expected = 2*np.pi*h*(density-work)
    expected_repulsive_energy = np.pi/3 * (radius-h)*(radius+h)*density
    graph = StructureGraph(dimension=3, tolerance=1e-13)
    pts = [[-length/2, 0., 0.], [length/2, 0., 0.],
           [0., -length/2, h], [0., length/2, h]]
    ids = [graph.add_node(p, merge=False) for p in pts]
    a = graph.add_edge(*ids[:2], radius=radius/2)
    b = graph.add_edge(*ids[2:], radius=radius/2)
    model = InterlayerFiberContact(
        graph, group_a_edge_ids=[a], group_b_edge_ids=[b],
        repulsion_stiffness_J_per_m4=stiffness, work_per_pair_length_J_per_m2=work,
        interaction_range_m=reach, quadrature_order=order,
    )
    result = model.evaluate()
    measured = sum(result.forces_N[result.node_ids.index(key), 2] for key in ids[2:])
    assert result.repulsive_energy_J == pytest.approx(expected_repulsive_energy, rel=1e-7, abs=0.)
    assert measured == pytest.approx(expected, rel=2e-5, abs=0.)


@pytest.mark.parametrize("order", (8, 12))
def test_mixed_core_counts_reservation_with_cohesive_panels(order):
    r, reach, length, k, w = 4e-6, 4e-6, 20e-6, 1e12, 4e-6
    h = r-3e-9
    a = np.array([[-length/2,0.,0.],[length/2,0.,0.]])
    b = np.array([[0.,-length/2,h],[0.,length/2,h]])
    args = (a,b,r,reach,k,w,(length,length),order)
    before = contact._pair(*args)
    panels, samples = before[2][1], before[2][0]*order**2
    assert contact._pair(*args,panel_allowance=panels,sample_allowance=samples)[2] == before[2]
    with pytest.raises(ValueError,match="panel-scan budget"):
        contact._pair(*args,panel_allowance=panels-1,sample_allowance=samples)
    with pytest.raises(ValueError,match="quadrature budget"):
        contact._pair(*args,panel_allowance=panels,sample_allowance=samples-1)


def test_interior_core_closed_formula_matches_nonorthogonal_held_out_geometries():
    r, h, k, length = 4e-6, 3.92e-6, 1e12, 40e-6
    rotation = np.array([[.8, 0., -.6], [0., 1., 0.], [.6, 0., .8]])
    for phi in (.41,.7,1.1,1.51,2.01):
        t = np.array([np.cos(phi),np.sin(phi),0.])
        a = np.array([[-.62*length,0.,0.],[.38*length,0.,0.]])
        b = np.array([-.48*length*t,.52*length*t])+[0.,0.,h]
        for offset in (0.,.023):
            X,Y = a@rotation.T+offset,b@rotation.T+offset
            result = contact._interior_repulsion(X,Y,r,k,(length,length),1e-12)
            assert result is not None
            e,f,_,_=contact._bounded_support_pair(X,Y,r,r,k,0.,(length,length),8,400000,250000)
            np.testing.assert_allclose(result[0],e,rtol=5e-9,atol=0.)
            np.testing.assert_allclose(result[1],f,rtol=5e-9,atol=1e-17)
            p=np.vstack((X,Y))
            net_torque=np.cross(p-p.mean(axis=0),result[1]).sum(0)
            np.testing.assert_allclose(net_torque,0.,atol=1e-20)
    ordinary = np.array([[0.,0.,0.],[length,0.,0.]])
    near_parallel=ordinary + [0.,0.,h]
    assert contact._interior_repulsion(ordinary,near_parallel,r,k,(length,length),1e-12) is None
    clipped=np.array([[0.,-length/2,h],[0.,length/2,h]])
    assert contact._interior_repulsion(ordinary,clipped,r,k,(length,length),1e-12) is None


def test_mixed_core_crossing_has_continuous_normal_force():
    r, reach, length,k,w = 4e-6,4e-6,20e-6,1e12,4e-6
    a=np.array([[-length/2,0.,0.],[length/2,0.,0.]])
    def pair(h):
        b=np.array([[0.,-length/2,h],[0.,length/2,h]])
        e,f,_,_=contact._pair(a,b,r,reach,k,w,(length,length),12)
        return e,f[2:,2].sum()
    dy=3e-11
    vals=[pair(h) for h in (r-dy,r,r+dy)]
    for how in (0,1):
        # Two one-sided differences across the branch boundary approximate
        # the same local force. Compare against the common value at touching.
        trial=-(vals[how+1][0]-vals[how][0])/dy
        assert trial==pytest.approx(vals[1][1],rel=2e-4,abs=0.)


@pytest.mark.parametrize("split_and_rotate", [False, True])
def test_finite_skew_fibers_enter_and_leave_contact_support_twice(split_and_rotate):
    """Sample both contact episodes of a prescribed path, not a time solver."""
    # Dimensionless geometry; the scale maps both coordinates and cutoffs to m.
    scale = 0.01
    radius, reach = 0.21, 0.045
    a_positions = [-1.0, -0.4, 0.1, 0.6, 1.0] if split_and_rotate else [-1.0, 1.0]
    a = np.column_stack((a_positions, np.zeros((len(a_positions), 2))))
    rotate = np.array([[0.36, -0.48, 0.8],
                       [0.8, 0.6, 0.0],
                       [-0.48, 0.64, 0.6]]) if split_and_rotate else np.eye(3)

    def pose(t):
        x = 0.6 + 0.8 * t
        z = 0.08 + 50.0 * ((t - 0.25) * (t - 0.75)) ** 2
        b = np.array([[x - 0.6, -0.8, z], [x + 0.6, 0.8, z]])
        return scale * (np.vstack((a, b)) @ rotate.T), x, z

    graph = StructureGraph(dimension=3, tolerance=1e-10)
    node_ids = [graph.add_node(p) for p in pose(0.5)[0]]
    a_node_ids = node_ids[:-2]
    a_ids = [graph.add_edge(i, j, radius=scale * 0.1)
             for i, j in zip(a_node_ids, a_node_ids[1:])]
    b_id = graph.add_edge(*node_ids[-2:], radius=scale * 0.11)
    contact = InterlayerFiberContact(
        graph,
        group_a_edge_ids=a_ids,
        group_b_edge_ids=[b_id],
        repulsion_stiffness_J_per_m4=_K,
        work_per_pair_length_J_per_m2=_W,
        interaction_range_m=scale * reach,
        quadrature_order=12,
    )
    # Start/mid/end samples alone would see neither episode. The second
    # approach passes beyond the end of A: treating both lines as infinite
    # there would predict repulsion after the actual repulsive interval.
    times = [0.0, 0.157, 0.20, 0.42, 0.5, 0.59, 0.72, 0.80, 1.0]
    expected = [(False, False), (False, True), (True, True), (False, True),
                (False, False), (False, True), (True, True), (False, True),
                (False, False)]
    for t, support in zip(times, expected):
        points, x, z = pose(t)
        # To the left of A's right endpoint the perpendicular gap is z.
        # Beyond it the nearest point on B is its perpendicular projection,
        # still in the interior of B, and the transverse in-plane gap is
        # sin(theta) times the distance beyond that endpoint.
        distance = math.hypot(z, 0.8 * max(x - 1.0, 0.0))
        assert (distance < radius, distance < radius + reach) == support
        if t == 0.8:
            assert z < radius < distance
        result = contact.evaluate(dict(zip(node_ids, points)))
        assert (result.repulsive_energy_J > 0, result.cohesive_energy_J < 0) == support
        if not any(support):
            assert not result.forces_N.any()
        np.testing.assert_allclose(result.forces_N.sum(axis=0), 0.0, atol=1e-14)
        if t == 0.20:
            radius_m = scale * radius
            area_factor = radius_m**2 - (scale * z)**2
            # The repulsive ellipse lies inside both physical fibers.
            expected_energy = math.pi * _K * area_factor**3 / (24 * radius_m**2 * 0.8)
            assert result.repulsive_energy_J == pytest.approx(expected_energy, rel=2e-8)


@pytest.mark.parametrize("half_patch", [False, True])
@pytest.mark.parametrize("cohesion", [False, True])
def test_thin_crossing_support_preserves_resolvable_load(half_patch, cohesion):
    """Use exact vertical input neighbors, not a rounded 3D rotation."""
    radius = .001 + .0011
    reach = .0004
    cutoff = radius + reach if cohesion else radius
    band = reach * (2 * radius + reach)
    factor = .5 if half_patch else 1.
    a = np.array([[-.01, 0., 0.], [0. if half_patch else .01, 0., 0.]])
    for height in [np.nextafter(cutoff, np.inf), cutoff, np.nextafter(cutoff, 0.),
                   cutoff - 1024 * np.spacing(cutoff)]:
        b = np.array([[0., -.01, height], [0., .01, height]])
        graph = StructureGraph(dimension=3, tolerance=1e-10)
        ids = [graph.add_node(x) for x in np.vstack((a, b))]
        i = graph.add_edge(ids[0], ids[1], radius=.001)
        j = graph.add_edge(ids[2], ids[3], radius=.0011)
        result = InterlayerFiberContact(
            graph, group_a_edge_ids=[i], group_b_edge_ids=[j],
            repulsion_stiffness_J_per_m4=_K,
            work_per_pair_length_J_per_m2=_W if cohesion else 0.,
            interaction_range_m=reach, quadrature_order=12,
        ).evaluate()
        if height >= cutoff:
            assert result.energy_J == 0.0
            assert not result.forces_N.any()
            continue
        # Orthogonal spans give a full/half disk in separation coordinates.
        width2 = (cutoff - height) * (cutoff + height)
        if cohesion:
            c = width2 / band
            energy = -_W * math.pi * band * c**4 * (2.5 - 3*c + c*c) * factor
            normal = -2 * _W * math.pi * height * c**3 * (10 - 15*c + 6*c*c) * factor
            assert result.repulsive_energy_J == 0.0
        else:
            energy = math.pi * _K * width2**3 / (24 * radius**2) * factor
            normal = math.pi * _K * height * width2**2 / (4 * radius**2) * factor
            assert result.cohesive_energy_J == 0.0
        assert result.energy_J == pytest.approx(energy, rel=2e-7, abs=0.)
        assert result.forces_N[2:, 2].sum() == pytest.approx(normal, rel=2e-7, abs=0.)


@pytest.mark.parametrize("swap", [False, True])
def test_thin_oblique_crossing_uses_the_encoded_cutoff_sign(swap):
    from fractions import Fraction

    radius = .001 + .0011
    a = np.array([[-3/128, 0., -4/128], [3/128, 0., 4/128]])
    for height, reach, supported in [
        (.004171666666666667, .00040300000000000004, True),
        (.004168333333333334, .00040100000000000004, False),
    ]:
        b = np.array([[0., -1/32, height], [0., 1/32, height]])
        first, second = (b, a) if swap else (a, b)
        graph = StructureGraph(dimension=3, tolerance=1e-10)
        ids = [graph.add_node(x) for x in np.vstack((first, second))]
        i = graph.add_edge(ids[0], ids[1], radius=.001)
        j = graph.add_edge(ids[2], ids[3], radius=.0011)
        result = InterlayerFiberContact(
            graph, group_a_edge_ids=[i], group_b_edge_ids=[j],
            repulsion_stiffness_J_per_m4=_K,
            work_per_pair_length_J_per_m2=_W,
            interaction_range_m=reach, quadrature_order=12,
        ).evaluate()
        h = Fraction(height) * 3 / 5
        reserve = Fraction(radius + reach)**2 - h*h
        assert (reserve > 0) == supported
        if not supported:
            assert result.energy_J == 0.0
            assert not result.forces_N.any()
            continue
        band = reach * (2 * radius + reach)
        c = float(reserve) / band
        energy = -_W * math.pi * band * c**4 * (2.5 - 3*c + c*c)
        normal = 2 * _W * math.pi * float(h) * c**3 * (10 - 15*c + 6*c*c)
        assert result.energy_J == pytest.approx(energy, rel=2e-7, abs=0.)
        assert np.linalg.norm(result.forces_N[2:].sum(axis=0)) == pytest.approx(normal, rel=2e-7, abs=0.)
