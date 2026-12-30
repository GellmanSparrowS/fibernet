"""Real geometry, RNG and parameter-admission regressions."""
from types import SimpleNamespace
import numpy as np
import pytest
import fibernet as fn
from fibernet.gen import gradient, bundles, curved, laminates, tpms, metamaterials, variants
from fibernet.gen.pattern import _unit_displacement_count, list_units
from fibernet.core.fiber import Fiber
from fibernet.core.network import FiberNetwork
from fibernet.core.material import Material
from fibernet.gen.solid_export import PrintSettings, build_solid, build_voxel_solid

CASES = [
    (gradient.density_gradient_2d, dict(num_fibers=8)),
    (gradient.property_gradient_2d, dict(num_fibers=8)),
    (gradient.multi_zone_2d, dict(zones=[dict(region=(0,0,10,10),num_fibers=4,fiber_length=2)])),
    (bundles.parallel_bundle_2d, dict(num_fibers=8)),
    (bundles.twisted_bundle_2d, dict(num_fibers=3)),
    (bundles.random_bundle_3d, dict(num_fibers=4)),
    (bundles.braided_bundle_3d, dict(num_strands=3,fibers_per_strand=1)),
    (bundles.tendon_like_bundle_3d, dict(num_fibers=4)),
    (curved.sinusoidal_fiber_2d, {}),
    (curved.random_curved_network_3d, dict(num_fibers=4)),
    (curved.crimped_network_2d, dict(num_fibers=4)),
    (laminates.unidirectional_laminate, dict(num_layers=1,fibers_per_layer=3)),
    (laminates.crossply_laminate, dict(num_layers=2,fibers_per_layer=3)),
    (laminates.angle_ply_laminate, dict(num_layers=2,fibers_per_layer=3)),
    (laminates.quasi_isotropic_laminate, dict(num_fibers_per_layer=3)),
    (laminates.custom_laminate, dict(stacking_sequence=[0,1],fibers_per_layer=3)),
    (laminates.sandwich_laminate, dict(face_fibers_per_layer=3,num_face_layers=1)),
    (tpms.tpms_sheet, dict(resolution=5)),
    (tpms.tpms_lattice, dict(resolution=5)),
    (tpms.tpms_gradient, dict(num_segments=1,resolution=4)),
]

@pytest.mark.parametrize("factory,options", CASES, ids=[f.__name__ for f,k in CASES])
def test_explicit_seed_isolated_and_reproducible(factory,options):
    old = np.random.get_state()
    try:
        outputs=[]
        for ambient in (1,921):
            np.random.seed(ambient)
            before=np.random.get_state()
            result=factory(seed=83,**options)
            after=np.random.get_state()
            assert before[0]==after[0]
            np.testing.assert_array_equal(before[1],after[1])
            assert before[2:]==after[2:]
            outputs.append(result.to_dict())
        assert outputs[0]==outputs[1]
    finally:
        np.random.set_state(old)

@pytest.mark.parametrize("nu",[0.,0.3,-0.4])
def test_stiffness_gradient_retains_zero_or_signed_poisson(nu):
    material=Material(youngs_modulus=100.,poissons_ratio=nu)
    def base():
        net=FiberNetwork(dimension=2)
        for i in (0,2):
            net.add_fiber(Fiber.straight([i,0,0],[i+1,0,0],material=material))
        return net
    net=variants.variable_stiffness_network(base,{},E_range=(100,300))
    for f in net.fibers:
        expected=f.material.youngs_modulus/(2*(1+nu))
        assert f.material.poissons_ratio==nu
        assert f.material.shear_modulus==pytest.approx(expected)
    assert material.youngs_modulus==100.

@pytest.mark.parametrize('unit',list_units())
def test_exact_primitive_displacement_slots(unit):
    box=(10.,10.)
    kwargs={'n_seeds':8} if unit=='voronoi' else {'n_arms':5} if unit=='star' else {}
    count=_unit_displacement_count(unit,box=box,unit_kwargs=kwargs,seed=83)
    assert count>0
    for n in (0,1,2):
        slots=count*n
        options=dict(unit=unit,legacy_geometry=unit=="kagome",grid=1,box=box,n_pts_per_side=n,unit_kwargs=kwargs,seed=83)
        g=fn.pattern_2d(**options,point_displacements=[(0.,0.)]*slots)
        assert g.num_edges>0
        for wrong in ({slots-1,slots+1} if slots else {1}):
            with pytest.raises(ValueError,match=f'Expected {slots} point_displacements.*got {wrong}'):
                fn.pattern_2d(**options,point_displacements=[(0.,0.)]*wrong)
    # Verify all slots are consumed, by changing the last one and checking a new node exists.
    base=fn.pattern_2d(unit=unit,legacy_geometry=unit=="kagome",grid=1,box=box,n_pts_per_side=1,unit_kwargs=kwargs,seed=83,point_displacements=[(0.,0.)]*count)
    displaced=fn.pattern_2d(unit=unit,legacy_geometry=unit=="kagome",grid=1,box=box,n_pts_per_side=1,unit_kwargs=kwargs,seed=83,point_displacements=[(0.,0.)]*(count-1)+[(.123,.234)])
    assert any(not any(np.allclose(node.position, b.position) for b in base.nodes.values())
               for node in displaced.nodes.values())

def test_3d_unknown_builtin_parameters_and_custom():
    from fibernet.gen.pattern import _UNIT_FACTORIES_3D
    from unittest.mock import patch
    for key in list(_UNIT_FACTORIES_3D):
        with pytest.raises(ValueError,match='unknown unit_kwargs.*typo'):
            fn.pattern_3d(unit=key,legacy_geometry=key in {"octet","bcc","diamond_3d"},grid=1,unit_kwargs={'typo':1})
    a=fn.pattern_3d(unit='reentrant_3d',grid=1,unit_kwargs={'angle':5})
    b=fn.pattern_3d(unit='reentrant_3d',grid=1,unit_kwargs={'angle':35})
    assert a.metadata['reentrant_angle']==5 and b.metadata['reentrant_angle']==35
    factory=_UNIT_FACTORIES_3D['cubic']
    def custom(extra,**kwargs):
        result=factory(**kwargs)
        result.metadata['extra']=extra
        return result
    with patch.dict(_UNIT_FACTORIES_3D,custom=custom):
        g=fn.pattern_3d(unit='custom',grid=1,unit_kwargs={'extra':91})
        assert g.metadata['extra']==91

def test_reentrant_legacy_axis_coverage_is_recorded():
    g=fn.pattern_3d(unit='reentrant_3d',grid=1,box=(10,10,10),unit_kwargs={'angle':15})
    intervals=[]
    for e in g.edges.values():
        a,b=[g.nodes[i].position for i in (e.node_i,e.node_j)]
        if np.allclose(a[:2],[5,5]) and np.allclose(b[:2],[5,5]):
            intervals.append(tuple(sorted([a[2],b[2]])))
    expected=sorted(tuple(sorted(x)) for x in g.metadata['legacy_center_axis']['intervals'])
    np.testing.assert_allclose(sorted(intervals), expected)
    assert sum(hi-lo for lo,hi in intervals)==pytest.approx(20+5*np.tan(np.deg2rad(15)))
    assert sum(lo<5<hi for lo,hi in intervals)==3
    assert g.num_edges==49

@pytest.mark.parametrize('n',[0,1,2])
def test_zero_span_chiral_primitive_never_adds_free_end(n):
    for explicit in (None,[(0,0,0)]*(60*n)):
        g=fn.pattern_3d(unit='chiral_3d',grid=1,n_pts_per_side=n,
                       point_displacements=explicit,unit_kwargs={'chirality':0})
        degree={nid:0 for nid in g.nodes}
        for e in g.edges.values():
            degree[e.node_i]+=1
            degree[e.node_j]+=1
        assert g.num_edges==36*(n+1)
        assert min(degree.values())>=2
    if n:
        with pytest.raises(ValueError,match='zero-span'):
            fn.pattern_3d(unit='chiral_3d',grid=1,n_pts_per_side=n,point_displacements=[(.1,0,0)]*(60*n),unit_kwargs={'chirality':0})

@pytest.mark.parametrize('factory,arg,bad',[
 (metamaterials.reentrant_honeycomb_2d,'vertical_thickness',2),
 (metamaterials.chiral_honeycomb_2d,'num_node_points',12),
 (metamaterials.star_honeycomb_2d,'star_inner_angle',50),
 (metamaterials.arrowhead_auxetic_2d,'arm_angle',65),
 (metamaterials.hierarchical_lattice_2d,'base_type','square'),
 (metamaterials.missing_rib_auxetic_2d,'rib_angle',60),
 (metamaterials.gyroid_lattice_3d,'threshold',.8),
 (metamaterials.plate_lattice_3d,'plate_thickness',.05)])
def test_ignored_factory_options_refuse(factory,arg,bad):
    with pytest.raises(ValueError,match=arg):
        factory(**{arg:bad})

def test_multizone_domain_retains_area_and_rejects_outside():
    zones=[dict(region=(0,0,10,10),num_fibers=4,fiber_length=2)]
    a=gradient.multi_zone_2d(zones,box_size=(10,10),seed=83)
    b=gradient.multi_zone_2d(zones,box_size=(20,10),seed=83)
    assert a.to_dict()['fibers']==b.to_dict()['fibers']
    assert a.density()==pytest.approx(2*b.density())
    with pytest.raises(ValueError,match='inside box_size'):
        gradient.multi_zone_2d(zones,box_size=(9,10),seed=83)

def test_nonplanar_print_requires_explicit_mode():
    net=SimpleNamespace(positions=np.array([[0.,0.,0.],[1.,1.,.5],[2.,0.,1.]]), edges=np.array([[0,1],[1,2]]))
    with pytest.raises(ValueError,match='Non-planar'):
        PrintSettings().coordinates(net)
    for make in (build_solid,build_voxel_solid):
        with pytest.raises(ValueError,match='Non-planar'):
            make(net)
    spatial=PrintSettings(width=10,depth=10,diameter=1,curved=True).coordinates(net)
    projected=PrintSettings(width=10,depth=10,diameter=1,curved=False).coordinates(net)
    assert np.ptp(spatial[:,2])>0 and np.ptp(projected[:,2])==0
    scale=np.linalg.norm(spatial[1]-spatial[0])/np.linalg.norm(net.positions[1]-net.positions[0])
    np.testing.assert_allclose(np.diff(spatial,axis=0),scale*np.diff(net.positions,axis=0))
    planar=SimpleNamespace(positions=net.positions*np.array([1,1,0]))
    np.testing.assert_array_equal(projected,PrintSettings(width=10,depth=10,diameter=1).coordinates(planar))

def test_3d_absolute_automatic_offsets_preserved_explicit_scale_is_consistent():
    def length(g):
        return sum(np.linalg.norm(g.nodes[e.node_i].position-g.nodes[e.node_j].position)
                   for e in g.edges.values())
    rng=np.random.default_rng(83)
    offsets=rng.uniform(-.3,.3,(12,3))
    a=fn.pattern_3d(unit='cubic',box=(10,10,10),seed=83,n_pts_per_side=1,grid=1)
    b=fn.pattern_3d(unit='cubic',box=(.01,.01,.01),seed=83,n_pts_per_side=1,grid=1)
    c=fn.pattern_3d(unit='cubic',box=(10,10,10),point_displacements=offsets,n_pts_per_side=1,grid=1)
    d=fn.pattern_3d(unit='cubic',box=(.01,.01,.01),point_displacements=offsets/1000,n_pts_per_side=1,grid=1)
    assert length(a)==pytest.approx(length(c))
    assert length(d)*1000==pytest.approx(length(c))
    assert length(b)*1000>10*length(a)
    assert b.metadata['automatic_displacement']=={'seed':83,'coordinate_amplitude':.3,'semantics':'absolute per axis'}
