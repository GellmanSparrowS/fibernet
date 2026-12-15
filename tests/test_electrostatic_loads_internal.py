import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from fibernet.core.structure_graph import StructureGraph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim._electrostatic_loads import electrostatic_loads

def case(scale,rev=False):
    g=StructureGraph(dimension=3,tolerance=1e-12/scale)
    for j in range(3):
        a,b=[g.add_node([i/scale,j*64e-6/scale,(75.+j*5+.2*i/.001)*1e-6/scale],merge=False) for i in (0,0.00033)]
        g.add_edge(a,b,radius=6e-6/scale)
    d=g.to_dict(); shift=2**53+87
    for k in d['nodes']:k['id']+=shift
    for k in d['edges']:
        k['id']+=shift;k['node_i']+=shift;k['node_j']+=shift
    d['next_node_id']+=shift; d['next_edge_id']+=shift
    if rev:
        d['nodes'].reverse();d['edges'].reverse()
    return StructureGraph.from_dict(d)

def test_graph_loads_and_existing_beam_entry():
    g=case(1); before=g.to_dict(); order=tuple(sorted(g.edges))
    q=dict(zip(order,[1.e-13,-1.1e-13,1.e-13]));f=dict(zip(order,[9,23,11]));S=(.0003,.0003,-8e-8)
    a=electrostatic_loads(g,q,f,length_unit='m',sheet=S)
    b=electrostatic_loads(case(1e-6,True),dict(reversed(list(q.items()))),f,length_unit='um',sheet=S)
    assert a.node_ids==b.node_ids and min(a.node_ids)>2**53 and len(set(a.node_ids))==6
    assert np.allclose(a.forces_N,b.forces_N,rtol=2e-12,atol=1e-22)
    assert abs(a.potential_J-b.potential_J)<1e-22
    assert np.linalg.norm(a.forces_N.sum(0)+a.collector_reaction_N)<1e-21
    assert g.to_dict()==before and not a.forces_N.flags.writeable
    node_idx={nid:k for k,nid in enumerate(a.node_ids)}
    coords=np.array([g.nodes[k].position for k in a.node_ids]);edges=np.array([(node_idx[g.edges[k].node_i],node_idx[g.edges[k].node_j]) for k in order])
    r=np.array([g.edges[k].radius for k in order])
    bm=BeamFrameFEM(18e6,.29)
    x=bm.solve_3d(edges.T,coords,r,forces=a.forces_N,fixed_nodes=edges[:,0].tolist(),damping=0)
    print('existing native beam outputs',sorted(x),'endpoint load norm nN',np.linalg.norm(a.forces_N)*1e9,'node IDs preserved',a.node_ids)
    assert x['K'].shape==(36,36)
    for charges,groups in [({float(order[0]):1e-14},{order[0]:0}),({True:1e-14},{True:0}),({order[0]:np.nan},{order[0]:0}),({order[0]+120:1e-9},{order[0]+120:0}),(q,{})]:
        try:electrostatic_loads(g,charges,groups,length_unit='m')
        except ValueError:pass
        else:raise AssertionError('invalid input accepted')
    assert np.count_nonzero(electrostatic_loads(g,{}, {},length_unit='m').forces_N)==0
    print('unit, high-ID, order, collector reaction, immutability and invalid data controls passed')
    from scipy.sparse.linalg import spsolve
    fixed=(6*edges[:,0,None]+np.arange(6)).ravel()
    free=np.setdiff1d(np.arange(6*len(coords)),fixed)
    p=np.pad(a.forces_N,[(0,0),(0,3)]).ravel()
    d=np.zeros_like(p);d[free]=spsolve(x['K'][free,:][:,free].tocsc(),p[free])
    assert np.max(abs(np.asarray(x['u']).ravel()-d))<1e-15
    one=electrostatic_loads(g,q,{k:123 for k in order},length_unit='m')
    assert not one.forces_N.any() and one.potential_J==0
    mod=g.to_dict();mod['nodes'][2]['position']=mod['nodes'][0]['position']
    mod['nodes'][3]['position']=mod['nodes'][1]['position']
    overlap=StructureGraph.from_dict(mod)
    try: electrostatic_loads(overlap,q,f,length_unit='m')
    except ValueError as err: assert 'overlap' in str(err)
    else: raise AssertionError('overlap should be rejected')
    print('verified displacement against independent sparse solve, parent grouping and overlap guard')


def test_near_and_far_batches_close_force_energy_without_clipping():
    from fibernet.sim._electrostatic_pairs import interactions
    import pytest

    edges=np.arange(4).reshape(2,2)
    for gap in (1e-3, .251, .35, 2.):
        x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,gap,0.],[1.,gap,0.]])
        r=np.full(2, .4*gap)
        q=np.ones(2)
        f,u,n,far=interactions(x,edges,q,r,[1,2],1.,batch=1)
        ref,energy,_,_=interactions(x,edges,q,r,[1,2],1.,reference=True)
        expect=2*(np.hypot(1.,gap)-gap)/gap
        assert n==1 and far==(gap>.3)
        assert np.isclose(f[2:,1].sum(),expect,rtol=2e-10)
        assert np.allclose(f,ref,rtol=2e-10,atol=2e-11)
        assert np.isclose(u,energy,rtol=2e-11)
        with pytest.raises(ValueError,match='overlap'):
            interactions(x,edges,q,np.full(2,.6*gap),[1,2],1.)


def test_finite_collector_distance_and_edge_force():
    from fibernet.sim._electrostatic_collector import EPS0, field_potential
    from fibernet.sim._electrostatic_collector import segment_rectangle_distance, sheet_line

    d=segment_rectangle_distance([1.5,0,.04],[1.5,.4,.04],[1.,1.])
    assert np.isclose(d,np.hypot(.5,.04))
    A=np.array([1.01e-3,.79e-3,1.1e-6]);B=np.array([1.39e-3,1.07e-3,2.2e-6])
    h=[1.2e-3,.9e-3]
    q,s=3e-12,-2e-7
    F,U=sheet_line(A,B,h,q,s,1.)
    point=np.array([0.,0.,3e-4])
    e,_=field_potential(point,h,s)
    a,b=h;z=point[-1]
    assert np.isclose(e[-1],s*np.arctan(a*b/(z*np.sqrt(a*a+b*b+z*z)))/(np.pi*EPS0))
    dr=np.array([0.,0.,1e-8])
    fd=(sheet_line(A-dr,B,h,q,s,1.)[1]-sheet_line(A+dr,B,h,q,s,1.)[1])/(2*dr[-1])
    assert np.isclose(fd,F[0,2],rtol=2e-6)


def test_identical_touching_geometry_in_meters_and_micrometers():
    def fixture(unit):
        fac=1. if unit=='um' else 1e-6
        g=StructureGraph(dimension=3,tolerance=1e-15)
        for y,r in ((0,1),(10,9)):
            a=g.add_node([0,y*fac,12*fac],merge=False)
            b=g.add_node([25*fac,y*fac,12*fac],merge=False)
            g.add_edge(a,b,radius=r*fac)
        return electrostatic_loads(g,{0:1e-13,1:-1e-13},{0:99,1:100},length_unit=unit)
    x=fixture('um')
    y=fixture('m')
    assert np.allclose(x.forces_N,y.forces_N,rtol=1e-12,atol=1e-21)


def test_rejects_extreme_scale_before_inverse_cube_overflow():
    from fibernet.sim._electrostatic_pairs import interactions
    import pytest
    x=np.array([[0.,0.,0.],[1e109,0.,0.],[0.,1e110,0.],[1e109,1e110,0.]])
    e=np.arange(4).reshape((2,2))
    with pytest.raises(ValueError,match='SI numerical range'):
        interactions(x,e,np.full(2,1e110),np.full(2,.01),[1,2],1.)


def test_extreme_unequal_near_pair_fails_with_work_bound_under_python_o():
    import subprocess
    import sys
    from textwrap import dedent

    code=dedent("""
        import numpy as np
        from fibernet.sim import _electrostatic_line
        from fibernet.sim._electrostatic_pairs import interactions

        def forbidden_quadrature(*args, **kwargs):
            raise RuntimeError('unsupported near geometry reached quadrature')

        _electrostatic_line.quad_vec = forbidden_quadrature
        for L, ratio, offset in ((1.e-3,1.01e-9,-.00012),(1.,1.01e-12,-.0001)):
            x=np.array([[0.,0.,0.],[1.,0.,0.],
                        [offset,.001,0.],[offset+ratio,.001,0.]])*L
            e=np.array([[0,1],[2,3]])
            try:
                interactions(x,e,np.array([1e-12,-1e-12]),np.full(2,.4e-6),[1,2],8.98e9)
            except ValueError as exc:
                if 'segment lengths differ' not in str(exc):
                    raise
            else:
                raise RuntimeError('extreme near geometry unexpectedly accepted')
    """)
    # The sentinel checks the work bound; the timeout only catches a hung child.
    subprocess.run([sys.executable,'-O','-c',code],check=True,timeout=60)


def _connected_fixture(scale, rev):
    g = StructureGraph(dimension=3, tolerance=1e-14 / scale)
    q = {}
    group = {}
    ids = []
    n = 8
    for fiber in range(3):
        t = np.linspace(0.0, 1.0, n + 1)
        x = np.stack([0.00035 * t + fiber * 3e-06, 4e-05 * fiber + 3e-06 * np.sin(np.pi * t), (35 + fiber * 6) * 1e-06 - 4e-06 * t + np.sin(2 * np.pi * t) * 3e-06], axis=1)
        nn = [g.add_node(p / scale, merge=False) for p in x]
        ids.append(nn)
        for j in range(n):
            e = g.add_edge(nn[j], nn[j + 1], radius=6e-06 / scale)
            q[e] = (-1) ** fiber * 5e-11 * np.linalg.norm(x[j + 1] - x[j])
            group[e] = 100 + fiber
    for a, b in zip(ids, ids[1:]):
        g.add_edge(a[2], b[4], radius=5e-07 / scale)
    shift = 2 ** 53 + 91
    d = g.to_dict()
    for node in d['nodes']:
        node['id'] += shift
    for edge in d['edges']:
        edge['id'] += shift
        edge['node_i'] += shift
        edge['node_j'] += shift
    d['next_node_id'] += shift
    d['next_edge_id'] += shift
    if rev:
        d['nodes'].reverse()
        d['edges'].reverse()
    return (StructureGraph.from_dict(d), {k + shift: v for k, v in q.items()}, {k + shift: v for k, v in group.items()}, [int(nn[0]) + shift for nn in ids])

def _solve_connected_snapshot(scale, unit, rev):
    g, q, group, anchor = _connected_fixture(scale, rev)
    st = g.to_dict()
    a = electrostatic_loads(g, q, group, length_unit=unit, sheet=(0.0006, 0.00012, -2e-07))
    i = {node: j for j, node in enumerate(a.node_ids)}
    edge = [g.edges[k] for k in sorted(g.edges)]
    elems = np.array([[i[e.node_i], i[e.node_j]] for e in edge])
    xyz = np.array([g.nodes[k].position for k in a.node_ids]) * scale
    radius = np.array([e.radius for e in edge]) * scale
    sparse = coo_matrix((np.ones(len(elems)), tuple(elems.T)), shape=(len(i), len(i))).tocsr()
    assert connected_components(sparse, directed=False, return_labels=False) == 1
    fix = [i[n] for n in anchor]
    f = np.pad(a.forces_N, ((0, 0), (0, 3))).ravel()
    free = np.setdiff1d(np.arange(len(f)), (np.array(fix)[:, None] * 6 + np.arange(6)).ravel())

    def at_modulus(modulus):
        out = BeamFrameFEM(modulus, 0.29).solve_3d(elems.T, xyz, radius, forces=a.forces_N, fixed_nodes=fix, damping=0)
        ui = out['u'].ravel()
        K = out['K'][free, :][:, free].tocsc()
        ref = spsolve(K, f[free])
        assert np.max(abs(ui[free][free % 6 < 3] - ref[free % 6 < 3])) < 1e-14
        assert np.max(abs(ui[free][free % 6 >= 3] - ref[free % 6 >= 3])) < 2e-12
        residual = K @ ui[free] - f[free]
        assert np.linalg.norm(residual[free % 6 < 3]) < 1e-15  # N
        assert np.linalg.norm(residual[free % 6 >= 3]) < 1e-19  # N m
        return ui.reshape(-1, 6)[:, :3]
    low, high = (at_modulus(19000000.0), at_modulus(38000000.0))
    np.testing.assert_allclose(low, 2 * high, rtol=2e-10, atol=1e-14)
    assert g.to_dict() == st and min(a.node_ids) > 2 ** 53
    assert np.linalg.norm(a.forces_N.sum(axis=0) + a.collector_reaction_N) < 1e-21
    assert np.min((xyz + low)[:, 2] - 6e-06) > 1e-05
    return (a, low)

def test_connected_3d_snapshot_is_unit_and_order_invariant():
    a, u = _solve_connected_snapshot(1.0, 'm', False)
    b, v = _solve_connected_snapshot(1e-06, 'um', True)
    assert a.node_ids == b.node_ids
    np.testing.assert_allclose(a.forces_N, b.forces_N, rtol=2e-12, atol=1e-23)
    np.testing.assert_allclose(u, v, rtol=2e-10, atol=1e-14)
    assert abs(a.potential_J - b.potential_J) < 1e-23

def test_connected_3d_snapshot_differential_work():
    # Vary the entire connected shape, with both the fiber and collector loads enabled.
    g, q, p, _ = _connected_fixture(1.0, False)
    opts = {'length_unit': 'm', 'sheet': (0.0006, 0.00012, -2e-07)}
    r = electrostatic_loads(g, q, p, **opts)
    js = {k: i for i, k in enumerate(r.node_ids)}
    dx = np.zeros_like(r.forces_N)
    for i in range(len(r.node_ids)):
        theta = 0.3 * i
        dx[i] = [np.cos(theta), 0.7 * np.sin(theta), 0.4 * np.cos(2 * theta)]
    work = np.sum(dx * r.forces_N)
    assert abs(work) > 1e-15
    diff = []
    for step in (2e-08, 1e-08, 5e-09):
        U = []
        for sign in (-1, 1):
            d = g.to_dict()
            for node in d['nodes']:
                node['position'] = (np.array(node['position']) + sign * step * dx[js[node['id']]]).tolist()
            U.append(electrostatic_loads(StructureGraph.from_dict(d), q, p, **opts).potential_J)
        slope = -(U[1] - U[0]) / (2 * step)
        err = abs((slope - work) / work)
        diff.append(err)
    assert max(diff) < 2e-6


def test_connected_snapshot_applies_charge_to_tagged_edges():
    """Check edge→charge and node→force association against separate quadrature."""
    from itertools import combinations
    from numpy.polynomial.legendre import leggauss

    graph, charges, parents, _ = _connected_fixture(1.0, True)
    tagged = sorted(charges)
    tags = (tagged[2], tagged[len(tagged) // 2], tagged[-3])
    charge = dict(zip(tags, (3.1e-14, -5.3e-14, 7.9e-14)))
    result = electrostatic_loads(
        graph, charge, {key: parents[key] for key in tags}, length_unit="m"
    )
    assert tuple(sorted(result.node_ids)) == tuple(sorted(graph.nodes))
    edges = [graph.edges[key] for key in tags]
    ends = [(edge.node_i, edge.node_j) for edge in edges]
    coordinates = [np.array([graph.nodes[key].position for key in end]) for end in ends]

    abscissas, weights = leggauss(24)
    t, weights = (abscissas + 1.0) / 2.0, weights / 2.0
    shape = np.column_stack((1.0 - t, t))
    positions = [shape @ segment for segment in coordinates]
    weighted = (weights[:, None] * weights[None, :])[:, :, None]
    coulomb = 1.0 / (4.0 * np.pi * 8.8541878128e-12)
    expected = {key: np.zeros(3) for end in ends for key in end}
    for i, j in combinations(range(len(tags)), 2):
        delta = positions[i][:, None, :] - positions[j][None, :, :]
        samples = (
            coulomb
            * charge[tags[i]]
            * charge[tags[j]]
            * weighted
            * delta
            / np.linalg.norm(delta, axis=-1)[:, :, None] ** 3
        )
        for key, force in zip(ends[i], shape.T @ samples.sum(axis=1)):
            expected[key] += force
        for key, force in zip(ends[j], -shape.T @ samples.sum(axis=0)):
            expected[key] += force
    for key, force in zip(result.node_ids, result.forces_N):
        if key in expected:
            np.testing.assert_allclose(force, expected[key], rtol=1e-10, atol=1e-24)
        else:
            assert not force.any()
