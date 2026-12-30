"""Legacy periodic projection refuses crossing fibers instead of changing length."""
import numpy as np
import pytest
from fibernet import Fiber, FiberNetwork, Crosslink
from fibernet.core.pbc import PeriodicBox, apply_pbc

def test_crossing_rod_never_becomes_wrong_chord():
    g=FiberNetwork(fibers=[Fiber([[.9,0,0],[1.1,0,0]])])
    before=g.to_dict()
    assert g.total_length==pytest.approx(.2)
    for call in (lambda:PeriodicBox([1,1,1]).wrap_network(g),
                 lambda:apply_pbc(g,box_size=[1,1,1])):
        with pytest.raises(NotImplementedError,match='periodic face'):
            call()
    assert g.to_dict()==before

def test_same_cell_translation_preserves_length_and_named_junction():
    g=FiberNetwork(fibers=[Fiber([[1.2,.2,0],[1.8,.2,0]],radius=.1),
                           Fiber([[1.5,.1,0],[1.5,.3,0]],radius=.2)],
                   crosslinks=[Crosslink(0,1,.5,.5,np.array([1.5,.2,0]))])
    before=g.to_dict()
    box=PeriodicBox([1,1,1])
    result=box.wrap_network(g)
    assert result.total_length==pytest.approx(g.total_length)
    assert result.num_crosslinks==1
    assert result.crosslinks[0].param_i==result.crosslinks[0].param_j==.5
    np.testing.assert_allclose(result.crosslinks[0].position,[.5,.2,0])
    for old,new in zip(g.fibers,result.fibers):
        np.testing.assert_allclose(new.centerline-old.centerline, np.tile([-1.,0,0],(2,1)))
        assert new.radius==old.radius
    assert g.to_dict()==before
    one=box.replicate(g,(1,1,1))
    assert one.to_dict()==result.to_dict()
    with pytest.raises(NotImplementedError,match='junction mapping'):
        box.replicate(g,(2,1,1))

def test_distinct_image_contact_refuses_instead_of_disconnect():
    g=FiberNetwork(fibers=[Fiber([[.2,.2,0],[.8,.2,0]]),
                           Fiber([[1.5,.1,0],[1.5,.3,0]])],
                   crosslinks=[Crosslink(0,1,.5,.5,np.array([.5,.2,0]))])
    with pytest.raises(NotImplementedError,match='junction spans'):
        PeriodicBox([1,1,1]).wrap_network(g)

@pytest.mark.parametrize("direction", [1,-1])
def test_wrap_aliased_fibers_and_junctions_once(direction):
    # Both repeated objects and different objects sharing an ndarray are legal
    # in this legacy list model. Keep list slots, crosslink indices and aliases.
    offset=np.array([10.*direction,-20.*direction,0.])
    points=np.array([[1.,2.,0.],[2.,2.,0.]])+offset
    fiber=Fiber(points,radius=.2)
    other=Fiber(np.array([[1.5,1.,0.],[1.5,3.,0.]])+offset,radius=.3)
    distinct=Fiber(points,radius=.4)
    link=Crosslink(0,1,.5,.5,np.array([1.5,2.,0.])+offset)
    g=FiberNetwork(fibers=[fiber,other,fiber,distinct], crosslinks=[link,link])
    before=g.to_dict()
    wrapped=PeriodicBox([10,10,10]).wrap_network(g)
    assert wrapped.fibers[0] is wrapped.fibers[2]
    assert wrapped.fibers[0] is not wrapped.fibers[3]
    assert wrapped.crosslinks[0] is wrapped.crosslinks[1]
    assert wrapped.fibers[0] is not g.fibers[0]
    for original,actual in zip(g.fibers,wrapped.fibers):
        np.testing.assert_array_equal(actual.centerline, original.centerline-offset)
    for actual in wrapped.crosslinks:
        np.testing.assert_array_equal(actual.position,[1.5,2.,0.])
        assert (actual.fiber_i,actual.fiber_j)==(0,1)
    assert wrapped.total_length==g.total_length
    assert g.to_dict()==before
    # A second application within the same box must be idempotent.
    assert PeriodicBox([10,10,10]).wrap_network(wrapped).to_dict()==wrapped.to_dict()
