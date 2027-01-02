"""Independent review 279/280: endpoint and CSV physical definitions."""
import csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from fibernet import Fiber, FiberNetwork, StructureGraph


def _net(*lines):
    return FiberNetwork(fibers=[Fiber(np.asarray(line, float), radius=.1) for line in lines])


def test_oblique_exact_boundary_matches_strict_merge():
    endpoint = [9.863939238321437e-7, 1.6439898730535728e-7, 0]
    assert np.linalg.norm(endpoint) == 1e-6
    g = StructureGraph.from_fiber_network(_net([[0,0,0],endpoint]))
    assert g.num_edges == 1 and g.num_nodes == 2


@pytest.mark.parametrize('shift',[0., 1e-6, -1e-6])
def test_interfiber_ambiguous_boundary_refused_at_translated_positions(shift):
    n = _net([[shift,0,0],[shift+4.5e-6,0,0]],
             [[shift+5.5e-6,0,0],[shift+11e-6,0,0]])
    with pytest.raises(ValueError, match='coincidence.*unresolved'):
        StructureGraph.from_fiber_network(n)


@pytest.mark.parametrize('shift',[0., 1e-6,-1e-6])
@pytest.mark.parametrize('gap,n_nodes',[(.9e-6,3),(1.1e-6,4)])
def test_unambiguous_near_endpoints_preserve_merge_behavior(shift,gap,n_nodes):
    n = _net([[shift,0,0],[shift+4.5e-6,0,0]],
             [[shift+4.5e-6+gap,0,0],[shift+11e-6,0,0]])
    g=StructureGraph.from_fiber_network(n)
    assert g.num_nodes == n_nodes and g.num_edges == 2


def test_true_vector_transverse_cap():
    b=2**23;h=5*np.spacing(b)
    with pytest.raises(ValueError, match='curved'):
        StructureGraph.from_fiber_network(_net([[0,b,b],[.5,b+h,b+h],[1,b,b]]))


def test_one_shot_iterator_explicitly_rejected_not_empty_network():
    n=FiberNetwork(fibers=iter([Fiber([[0,0,0],[1,0,0]])]))
    with pytest.raises(ValueError, match='reusable sequence'):
        StructureGraph.from_fiber_network(n)


@pytest.mark.parametrize('box',[np.ma.array([1.,2.,3.],mask=[0,1,0]),[1.,np.nan,2.],[1.,np.inf,2.],[1.,-1.,2.]])
def test_invalid_boxes_rejected(box):
    n=_net([[0,0,0],[1,0,0]]);n.box_size=box
    with pytest.raises(ValueError, match='box_size'):
        StructureGraph.from_fiber_network(n)


@pytest.mark.parametrize('constructor',[lambda p:Fiber(p),lambda p:Fiber.straight(p[0],p[1])])
@pytest.mark.parametrize('dtype',[np.int64,np.uint64,object])
def test_inexact_native_integer_rejected_before_rounding(dtype,constructor):
    raw=np.array([[2**53+1,0,0],[2**53+3,0,0]],dtype=dtype)
    with pytest.raises(ValueError,match='exactly representable'):
        constructor(raw)
    exact=np.array([[2**53+2,0,0],[2**53+6,0,0]],dtype=dtype)
    f=constructor(exact)
    assert f.length == 4.0


def test_export_keeps_force_sign_and_legacy_ratio(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'FiberScope'))
    from fslab.exporter import export_run_csv
    x=np.array([.9,1.,1.1]);z=np.zeros(3)
    run=SimpleNamespace(strain_levels=x,force_curve=np.array([-10.,0,10.]),n_frames=3,
        energies={name:z for name in ('axial','bend','contact','kinetic','work')},contact_counts=z)
    path=export_run_csv(run,tmp_path/'mechanics.csv')
    with open(path,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    np.testing.assert_allclose([float(r['stretch_ratio']) for r in rows],x)
    np.testing.assert_allclose([float(r['strain']) for r in rows],x)
    np.testing.assert_allclose([float(r['engineering_strain']) for r in rows],x-1)
    np.testing.assert_allclose([float(r['force']) for r in rows],[-10,0,10])


def test_dictionary_import_rejects_integer_before_mixed_array_promotion():
    payload=Fiber([[0,0,0],[1,0,0]]).to_dict()
    payload['centerline']=[[2**53+1,0.,0.],[2**53+3,0.,0.]]
    with pytest.raises(ValueError, match='exactly representable'):
        Fiber.from_dict(payload)


def test_sequence_and_buffer_first_conversion_no_rounding():
    from array import array
    from collections.abc import Sequence
    class Rows(Sequence):
        def __len__(self):return 2
        def __getitem__(self,index):return [[2**53+1,0,0],[2**53+3,0,0]][index]
    q=[array('q',[2**53+1,0,0]),array('q',[2**53+3,0,0])]
    for points in (q,list(map(memoryview,q)),Rows()):
        with pytest.raises(ValueError,match='exactly representable'):
            Fiber(points)
    class Provider:
        def __array__(self,dtype=None,copy=None):
            return np.asarray(list(q),dtype=dtype)
    with pytest.raises(ValueError,match='exactly representable'):
        Fiber(Provider())
    if np.finfo(np.longdouble).nmant>52:
        with pytest.raises(ValueError,match='exactly representable'):
            Fiber(np.array([[2**53+1,0,0],[2**53+3,0,0]],dtype=np.longdouble))


def test_nested_array_provider_validated_before_outer_promotion():
    class Provider:
        calls=0
        def __array__(self,dtype=None,copy=None):
            self.calls+=1
            return np.asarray([2**53+1,0,0],dtype=np.int64 if dtype is None else dtype)
    p=Provider()
    with pytest.raises(ValueError,match='exactly representable'):
        Fiber([p,[float(2**53+3),0.,0.]])
    assert p.calls==1


def test_provider_returning_masked_array_does_not_lose_mask():
    class Provider:
        calls=0
        def __init__(self,data,mask):self.data=data;self.mask=mask
        def __array__(self,dtype=None,copy=None):
            self.calls+=1
            return np.ma.array(self.data,dtype=dtype,mask=self.mask)
    for p,nested in [(Provider([[0,0,0],[9,0,0]],[[0,0,0],[1,0,0]]),False),
                     (Provider([2,0,0],[1,0,0]),True)]:
        with pytest.raises(ValueError,match='masked'):
            Fiber([[0,0,0],p] if nested else p)
        assert p.calls==1
    p=Provider([2,0,0],[0,0,0]);assert Fiber([[0,0,0],p]).length==2 and p.calls==1
