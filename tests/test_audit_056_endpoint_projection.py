"""Regression tests for explicit legacy endpoint projection."""
import numpy as np
import pytest
from fibernet import StructureGraph, Material
from fibernet.core.fiber import Fiber, CrossSection
from fibernet.core.network import FiberNetwork, Crosslink
from fibernet.core.single_junction_import import convert_exact_welded_crosslinks
from fibernet.core.sampled_weld_import import convert_sampled_welded_fibers

def network(points,dim=3):
    n=FiberNetwork(dimension=dim)
    n.add_fiber(Fiber(np.array(points,dtype=float),radius=.1,material=Material()))
    return n

@pytest.mark.parametrize("scale",[1e-3,1.,1e3])
def test_straight_nonuniform_samples_do_not_require_optin(scale):
    n=network(np.array([[0,0,0],[.1,.2,.3],[.8,1.6,2.4],[1,2,3]])*scale)
    g=StructureGraph.from_fiber_network(n,tolerance=1e-8*scale)
    assert g.num_edges==1 and g.num_nodes==2
    np.testing.assert_allclose(g.node_positions(),np.array([[0,0,0],[1,2,3]])*scale)

@pytest.mark.parametrize("scale",[1e-3,1.,1e3])
def test_curves_refused_at_all_scales_and_exact_sampled_retained(scale):
    n=network(np.array([[0,0,0],[.5,.2,0],[1,0,0]])*scale)
    with pytest.raises(ValueError,match="curved or backtracking"):
        StructureGraph.from_fiber_network(n,tolerance=1e-8*scale)
    assert StructureGraph.from_fiber_network(n,tolerance=1e-8*scale,allow_approximate=True).num_edges==1
    g,_=convert_sampled_welded_fibers(n)
    assert g.num_edges==2 and g.num_nodes==3

def test_backtracking_and_collapsed():
    n=network([[0,0,0],[.8,0,0],[.4,0,0],[1,0,0]])
    with pytest.raises(ValueError,match="backtracking"):StructureGraph.from_fiber_network(n)
    n=network([[0,0,0],[1,0,0],[0,0,0]])
    with pytest.raises(ValueError,match="collapse"):StructureGraph.from_fiber_network(n)
    n=network([[0,0,0],[1e-7,0,0]])
    with pytest.raises(ValueError,match="collapse"):StructureGraph.from_fiber_network(n)
    assert StructureGraph.from_fiber_network(n,allow_approximate=True).num_edges==0

def test_explicit_interior_weld_default_refuses_and_exact_keeps_shared_node():
    n=network([[-1,0,0],[0,0,0],[1,0,0]],dim=2)
    n.add_fiber(Fiber(np.array([[0,-1,0],[0,0,0],[0,1,0]]),radius=.2,material=Material()))
    n.add_crosslink(Crosslink(0,1,.5,.5,np.zeros(3)))
    before=n.to_dict()
    with pytest.raises(ValueError,match="crosslinks"):StructureGraph.from_fiber_network(n)
    g=StructureGraph.from_fiber_network(n,allow_approximate=True)
    assert (g.num_nodes,g.num_edges)==(4,2)
    exact,_=convert_exact_welded_crosslinks(n)
    assert (exact.num_nodes,exact.num_edges)==(5,4)
    assert n.to_dict()==before

@pytest.mark.parametrize("variant",["periodic","section","out_of_plane","integer","invalid_option"])
def test_other_unsupported_projection(variant):
    n=network([[0,0,0],[1,0,0]])
    if variant=="periodic":n.periodic=True
    elif variant=="section":n.fibers[0].cross_section=CrossSection.RECTANGULAR
    elif variant=="out_of_plane":
        n.dimension=2;n.fibers[0].centerline=np.array([[0.,0.,0.1],[1.,0.,0.1]])
    elif variant=="integer":
        n.fibers[0].centerline=np.array([[2**53+1,0,0],[2**53+3,0,0]],dtype=np.int64)
    else:
        with pytest.raises(TypeError):StructureGraph.from_fiber_network(n,allow_approximate=1)
        return
    with pytest.raises(ValueError):StructureGraph.from_fiber_network(n)

def test_other_fiber_endpoints_cannot_silently_collapse_a_valid_rod():
    n=network([[0,0,0],[0,1,0]])
    n.add_fiber(Fiber(np.array([[-.75e-6,0,0],[.75e-6,0,0]]),radius=.1,material=Material()))
    with pytest.raises(ValueError,match="merging would collapse"):StructureGraph.from_fiber_network(n,tolerance=1e-6)
    assert StructureGraph.from_fiber_network(n,tolerance=1e-6,allow_approximate=True).num_edges==1

@pytest.mark.parametrize("span,tolerance",[(1e-200,1e-220),(1e200,1e-6)])
def test_extreme_norm_domain_refuses(span,tolerance):
    n=network([[0,0,0],[span,0,0]])
    with pytest.raises(ValueError,match="resolved"):StructureGraph.from_fiber_network(n,tolerance=tolerance)

def test_float_extended_precision_not_silently_rounded():
    if np.finfo(np.longdouble).nmant <= 52:pytest.skip("longdouble is float64")
    n=network([[0,0,0],[1,0,0]])
    n.fibers[0].centerline=np.array([[2**53+1,0,0],[2**53+3,0,0]],dtype=np.longdouble)
    with pytest.raises(ValueError,match="not exactly representable"):StructureGraph.from_fiber_network(n)

@pytest.mark.parametrize("bad",[-1.,True,np.bool_(False),np.nan,np.inf])
def test_invalid_tolerance_refuses_default_only(bad):
    n=network([[0,0,0],[1,0,0]])
    with pytest.raises(ValueError):StructureGraph.from_fiber_network(n,tolerance=bad)

def test_exact_tolerance_boundary_uses_existing_strict_merge():
    n=network([[0,0,0],[1e-6,0,0]])
    assert StructureGraph.from_fiber_network(n,tolerance=1e-6).num_edges==1
    assert StructureGraph.from_fiber_network(n,tolerance=0.).num_edges==1

@pytest.mark.parametrize("offset,span",[(1.,.001),(1000.,1.),(1e3,.001),(1e-3,1e-6)])
def test_translated_native_straight_samples(offset,span):
    n=FiberNetwork(dimension=3)
    a=np.full(3,offset);b=a+span*np.array([1.,2.,3.])
    n.add_fiber(Fiber.straight(a,b,radius=.1,segments=20,material=Material()))
    g=StructureGraph.from_fiber_network(n,tolerance=span*1e-6)
    assert g.num_edges==1
    np.testing.assert_array_equal(g.node_positions(),[a,b])

def test_real_curvature_not_erased_by_offset_roundoff():
    n=network([[1000.,1000.,1000.],[1000.5,1000.1,1000.],[1001.,1000.,1000.]])
    with pytest.raises(ValueError,match="curved"):StructureGraph.from_fiber_network(n)

def test_falsey_material_retained_in_default_only():
    class Falsey(Material):
        def __bool__(self):return False
    n=network([[0,0,0],[1,0,0]])
    n.fibers[0].material=Falsey(name="explicit",youngs_modulus=123.)
    g=StructureGraph.from_fiber_network(n)
    assert g.edges[0].material.youngs_modulus==123 and g.edges[0].material is not n.fibers[0].material
    assert StructureGraph.from_fiber_network(n,allow_approximate=True).edges[0].material.youngs_modulus!=123

def test_manually_replaced_mixed_list_checked_before_numpy_promotion():
    n=network([[0,0,0],[1,0,0]])
    n.fibers[0].centerline=[[2**53+1,0.,0.],[2**53+3,0.,0.]]
    with pytest.raises(ValueError,match="exactly representable"):
        StructureGraph.from_fiber_network(n)
    n.fibers[0].centerline=[[0,0.,0.],[1,0.,0.]]
    assert StructureGraph.from_fiber_network(n).num_edges==1

def test_constant_high_coordinate_does_not_erase_precise_micro_curvature():
    p=np.zeros((100002,3),dtype=float)
    p[:,2]=1e9;p[-1,0]=1.;p[1:-1,0]=.5
    p[1:-1,1]=9e-9*np.where(np.arange(len(p)-2)%2==0,1,-1)
    n=network(p)
    assert np.linalg.norm(np.diff(p,axis=0),axis=1).sum()>1.001
    with pytest.raises(ValueError,match="curved"):StructureGraph.from_fiber_network(n,tolerance=1e-12)
    # Historic explicit projection stays available as a deliberately lossy tool.
    assert StructureGraph.from_fiber_network(n,tolerance=1e-12,allow_approximate=True).num_edges==1

def test_componentwise_coordinate_ulp_does_not_mask_small_transverse_deflection():
    n=network([[0,0,1e9],[.5,2e-9,1e9],[1,0,1e9]])
    with pytest.raises(ValueError,match="curved"):StructureGraph.from_fiber_network(n)
