"""Independent geometry, material-volume and transport controls for audit P0."""
import math
from collections import defaultdict
import numpy as np
import pytest
import fibernet as fn
from fibernet import gen
from fibernet.core.fiber import Fiber, CrossSection
from fibernet.core.network import FiberNetwork, Crosslink
from fibernet.gen import pattern, variants, metamaterials, laminates, advanced
from fibernet.gen.solid_export import FiberSolid, PrintSettings, export_solid, export_route
from fibernet.gen.manufacturing import ManufacturingNetwork


def _conductance(g, probes):
    ids=[next(i for i,n in g.nodes.items() if np.linalg.norm(n.position-p)<1e-7) for p in probes]
    c={eid:100*math.pi*e.radius**2/math.dist(g.nodes[e.node_i].position,g.nodes[e.node_j].position)
       for eid,e in g.edges.items()}
    return fn.solve_linear_transport(g,c,dict(zip(ids,[1.,0.])),length_unit='mm').dissipated_power_W


def test_voronoi_canonical_case_controls_and_repair_provenance(tmp_path):
    props=dict(material=fn.Material(name='custom',youngs_modulus=4e9),radius=.03)
    common=dict(grid=1,box=(10.,10.),seed=42)
    graphs=[fn.pattern_2d(unit=unit,**common,
              **(dict(unit_kwargs=props) if inner else props))
            for unit,inner in [('voronoi',False),('VORONOI',False),('Voronoi',True)]]
    expected=graphs[0].to_dict()
    assert all(g.to_dict()==expected for g in graphs)
    g=graphs[0]
    assert g.num_edges==73 and len(g.connected_components())==1
    record=g.metadata['voronoi_connectivity_repair']
    assert record['component_count_before']==2
    assert len(record['added_edge_ids'])==1
    eid=record['added_edge_ids'][0]
    edge=g.edges[eid]
    assert edge.metadata['connectivity_repair']=='voronoi_small_component'
    assert edge.radius==.03 and edge.material.youngs_modulus==4e9
    probes=[g.nodes[e].position.copy() for e in (edge.node_i,edge.node_j)]
    power=_conductance(g,probes)
    assert power==pytest.approx(.2620045008137139,rel=1e-10)
    g.remove_edge(eid)
    assert len(g.connected_components())==2
    assert _conductance(g,probes)==pytest.approx(0.)
    path=tmp_path/'voronoi.json'
    graphs[1].save_json(str(path))
    assert fn.StructureGraph.load_json(str(path)).to_dict()==expected


def test_effective_factory_values_drive_boundary_repair(monkeypatch):
    def interior(**kw):
        g=fn.StructureGraph(dimension=2,box_size=kw['box'])
        g.add_polyline([(2,2),(8,2),(8,8),(2,8)],closed=True,
                       material=kw['material'],radius=kw['radius'],n_internal=kw['n_internal'])
        return g
    monkeypatch.setitem(pattern._UNIT_FACTORIES,'audit_inner',interior)
    props=dict(radius=.03,material=fn.Material(youngs_modulus=4e9),n_internal=2,n_pts_per_side=1)
    a=fn.pattern_2d(unit='audit_inner',box=(10,10),grid=1,boundary_mode='extend',**props)
    b=fn.pattern_2d(unit='audit_inner',box=(10,10),grid=1,boundary_mode='extend',unit_kwargs=props)
    assert a.to_dict()==b.to_dict()
    assert len([e for e in b.edges.values() if e.metadata.get('boundary_extension')])==4
    assert all(e.radius==.03 and e.material.youngs_modulus==4e9 for e in b.edges.values())
    assert all(len(e.internal_points)==2 for e in b.edges.values())
    assert b.metadata['pattern']['n_internal']==2 and b.metadata['pattern']['n_pts_per_side']==1


@pytest.mark.parametrize('n',[0,1,2])
def test_no_duplicate_boundary_material(n):
    g=fn.pattern_2d(unit='square',box=(10,10),grid=1,boundary_mode='extend',
                    n_pts_per_side=n,point_displacements=[(0.,0.)]*(4*n) or None)
    assert g.total_edge_length()==pytest.approx(40.)
    assert all(g.degree(i)==2 for i in g.nodes)
    assert not any(e.metadata.get('boundary_extension') for e in g.edges.values())


@pytest.mark.parametrize('unit',['square','hexagon'])
@pytest.mark.parametrize('perturbation',[0.,.05])
def test_polygon_perturbation_scale_equivalent(unit,perturbation):
    gs=[fn.pattern_2d(unit=unit,grid=1,box=(L,L),radius=.01*L,
                      n_pts_per_side=1,perturbation=perturbation,seed=42)
        for L in (10.,.01,10000.)]
    for L,g in zip((10.,.01,10000.),gs):
        np.testing.assert_allclose(g.node_positions()*10/L,gs[0].node_positions(),rtol=1e-13,atol=1e-12)
        assert g.total_edge_length()*10/L==pytest.approx(gs[0].total_edge_length(),rel=1e-13)
        np.testing.assert_allclose([e.radius*10/L for e in g.edges.values()],.1)


def _nominal_volume(net):
    return math.fsum(math.pi*f.radius**2*math.dist(f.start_point,f.end_point)
                     for f in net.fibers)


def test_composite_short_and_woven_use_actual_inventory():
    box=(2.,.2,.2)
    n=gen.fiber_reinforced_composite(matrix_size=box,fiber_volume_fraction=.2,
                                     fiber_diameter=.1,fiber_length=.5,seed=42)
    assert n.num_fibers==4
    assert n.metadata['composite_volume_budget']['repair_fiber_count']==0
    for f in n.fibers:
        assert f.length==pytest.approx(.5)
        assert np.all(f.centerline>=0) and np.all(f.centerline<=np.array(box))
    v=_nominal_volume(n)
    assert 0<=.2*math.prod(box)-v<math.pi*.05**2*.5
    assert v/math.prod(box)==pytest.approx(.19634954084936204)
    n=gen.fiber_reinforced_composite(matrix_size=(3,2,1),fiber_orientation='woven',
                                      fiber_volume_fraction=.12,fiber_diameter=.2,seed=42)
    np.testing.assert_allclose([f.length for f in n.fibers], [3.,2.]*4)
    assert n.metadata['composite_volume_budget']['repair_fiber_count']==0
    assert _nominal_volume(n)/6==pytest.approx(.10471975511965977)


def test_composite_continuous_seed_and_overbudget_repair():
    n=gen.fiber_reinforced_composite(matrix_size=(10,1,1),fiber_volume_fraction=.04,
                                      fiber_diameter=.2,seed=42)
    assert n.num_fibers==1
    np.testing.assert_allclose(n.fibers[0].centerline,[[0,.3745401188473625,.9507143064099162],
                                                    [10,.3745401188473625,.9507143064099162]])
    for length in (10.,2.,.5):
        with pytest.raises(ValueError,match='repair exceeds'):
            gen.fiber_reinforced_composite(matrix_size=(10,2,2),fiber_volume_fraction=.1,
                                           fiber_diameter=.5,fiber_length=length,seed=42)
    with pytest.raises(ValueError,match='cannot exceed'):
        gen.fiber_reinforced_composite(matrix_size=(10,2,2),fiber_length=11.)


def _base_network():
    net=FiberNetwork(dimension=3)
    for i,y in enumerate((0.,1.,2.)):
        net.add_fiber(Fiber.straight([0,y,0],[1,y,0],radius=.1,material=fn.Material(name=str(i))))
    net.add_crosslink(Crosslink(0,1,.5,.5,np.array([.5,.5,0.])))
    net.add_crosslink(Crosslink(0,1,.7,.7,np.array([.7,.5,0.]),crosslink_type='pinned'))
    return net


def test_composite_fractions_refuse_unimplemented_design():
    a,b=_base_network(),_base_network()
    for fracs in ([1,0],[0,1],[.2,.8],[0,0],[-1,2],[1]):
        with pytest.raises(ValueError,match='volume_fractions'):
            gen.composite_network([a,b],volume_fractions=fracs)
    n=gen.composite_network([a,b])
    assert n.num_fibers==6
    assert _nominal_volume(n)==pytest.approx(_nominal_volume(a)+_nominal_volume(b))


def test_graded_radius_only_and_defect_joints_preserved():
    a=advanced.graded_network(_base_network,{},gradient_axis=1,value_range=(.1,.3))
    np.testing.assert_allclose([f.radius for f in a.fibers],[.1,.2,.3])
    for kw in [{'property_name':'length'},{'property_name':'density'},
               {'gradient_func':'typo'},{'num_bins':3}]:
        with pytest.raises(ValueError):
            advanced.graded_network(lambda: pytest.fail('constructed unsupported request'),{},**kw)
    n=advanced.defected_lattice(_base_network,{},defect_fraction=0.,seed=1)
    assert n.to_dict()==_base_network().to_dict()
    with pytest.raises(ValueError,match='unsupported'):
        advanced.defected_lattice(lambda:pytest.fail('constructed unsupported request'),{},
                                  defect_type='substitution',defect_fraction=1.)
    with pytest.raises(ValueError,match='crosslinks'):
        advanced.defected_lattice(_base_network,{},defect_type='displacement',defect_fraction=1.,seed=1)


@pytest.mark.parametrize('length',[1.,2.,5.,10.])
@pytest.mark.parametrize('curl',[0.,.3])
def test_paper_arc_length_and_section(length,curl):
    n=gen.paper_network(num_fibers=1,fiber_length=length,curliness=curl,
                        fiber_width=.05,fiber_thickness=.02,seed=1)
    f=n.fibers[0]
    assert f.length==pytest.approx(length,rel=1e-12)
    assert f.cross_section==CrossSection.RECTANGULAR
    assert f.cross_section_area==pytest.approx(.05*.02)
    np.testing.assert_allclose(f.second_moment_area,[.05*.02**3/12,.02*.05**3/12])


@pytest.mark.parametrize('spacing',[.5,3.])
def test_UD_spacing_is_perpendicular_and_centered(spacing):
    angle=.47
    n=laminates.unidirectional_laminate(num_layers=1,fibers_per_layer=4,
                                       fiber_spacing=spacing,orientation=angle)
    perp=np.array([-np.sin(angle),np.cos(angle),0.])
    centers=np.array([(f.start_point+f.end_point)/2 for f in n.fibers[:4]])
    projection=(centers-np.array([25.,25.,0.]))@perp
    np.testing.assert_allclose(projection,np.array([-1.5,-.5,.5,1.5])*spacing,atol=1e-12)
    with pytest.raises(ValueError,match='box_width'):
        laminates.unidirectional_laminate(num_layers=1,fibers_per_layer=4,fiber_spacing=18.)


@pytest.mark.parametrize('grid',[(2,2,2),(3,3,3)])
def test_diamond_integer_inventory_and_coordination(grid):
    reference=None
    for generator in (variants.diamond_lattice_3d,metamaterials.diamond_lattice_3d):
        for a in (5.,1e-6):
            net=generator(spacing=a,grid_size=grid,radius=.02*a)
            nodes=defaultdict(int);edges=set()
            for f in net.fibers:
                keys=tuple(tuple(np.rint(4*p/a).astype(int)) for p in [f.start_point,f.end_point])
                assert np.linalg.norm(f.end_point-f.start_point)==pytest.approx(a*np.sqrt(3)/4,rel=1e-12)
                edges.add(tuple(sorted(keys)))
                for key in keys:nodes[key]+=1
            assert len(edges)==net.num_fibers
            assert all(degree==4 for key,degree in nodes.items() if all(1<=v<=4*g-2 for v,g in zip(key,grid)))
            assert max(nodes.values())==4
            if reference is None:reference=edges
            assert edges==reference
            # Graph connectivity independent of the generated crosslink chain.
            adjacency=defaultdict(set)
            for u,v in edges:adjacency[u].add(v);adjacency[v].add(u)
            reachable=set();pending=[next(iter(adjacency))]
            while pending:
                q=pending.pop()
                if q not in reachable:reachable.add(q);pending.extend(adjacency[q]-reachable)
            assert reachable==set(adjacency)


FACES=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
@pytest.mark.parametrize('dtype,origin', [(np.int16,0),(np.float16,0),(np.float64,1e12),(np.uint64,2**63)])
def test_solid_volume_storage_and_translation(dtype,origin):
    v=np.array([[origin,origin,origin],[origin+50,origin,origin],
                [origin,origin+50,origin],[origin,origin,origin+50]],dtype=dtype)
    for faces in (FACES,FACES[:,[0,2,1]]):
        solid=FiberSolid(v,faces.copy(),v,.01,PrintSettings())
        assert solid.validate()==pytest.approx(50**3/6)
        np.testing.assert_array_equal(solid.faces,FACES)


def test_manufacturing_masks_refused_before_export(tmp_path):
    p=np.array([[0.,0,0],[10,0,0],[10,10,0],[0,10,0]])
    e=np.array([[0,1],[1,2],[2,3],[3,0]])
    for hidden in (999.,-999.):
        m=np.ma.array(p.copy(),mask=False);m.data[1,0]=hidden;m.mask[1,0]=True
        with pytest.raises(ValueError,match='masked'):
            ManufacturingNetwork(p,m,e)
        network=ManufacturingNetwork(p,p,e)
        path=tmp_path/'route.csv';path.write_bytes(b'old destination')
        with pytest.raises(ValueError,match='masked'):
            export_route(path,network,m)
        assert path.read_bytes()==b'old destination'
    me=np.ma.array(e,mask=False);me.mask[1,0]=True
    with pytest.raises(ValueError,match='masked'):
        ManufacturingNetwork(p,p,me)
