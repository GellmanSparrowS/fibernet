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
