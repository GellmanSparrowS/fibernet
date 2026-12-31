"""Native vacancy generation: exact induced joint records and atomic guards."""
from collections import Counter
import numpy as np
import pytest
from fibernet.core.network import FiberNetwork, Crosslink
from fibernet.core.fiber import Fiber
from fibernet.gen.advanced import defected_lattice


def make(cls=FiberNetwork, size=12):
    net=cls(dimension=3)
    for i in range(size):
        net.add_fiber(Fiber.straight([i,0,0],[i,1,0],radius=.1+.01*i))
    for i in range(size-1):
        link=Crosslink(i,i+1,.2,.7,np.array([i+.5,.5,0.]),'pinned',.3,4.)
        net.add_crosslink(link)
        if i%3==0:net.add_crosslink(link)
        net.add_crosslink(Crosslink(i+1,i,.8,.1,np.array([i+.5,.5,0.]),'welded'))
    return net


def inventory(net):
    ids=[int(f.centerline[0,0]) for f in net.fibers]
    rows=[(ids[c.fiber_i],ids[c.fiber_j],c.param_i,c.param_j,c.crosslink_type,
           c.strength,c.stiffness,tuple(c.position)) for c in net.crosslinks]
    return ids,rows


@pytest.mark.parametrize('fraction',[0.,.01,.25,.5,1.])
@pytest.mark.parametrize('seed',[0,1,4])
def test_native_vacancy_historical_exact_and_identity(fraction,seed):
    actual=make();ref=make();old_list=actual.fibers;ids,rows=inventory(actual)
    selected=np.random.default_rng(seed).choice(len(ids),int(len(ids)*fraction),replace=False)
    removed=set(selected);keep=[f for i,f in enumerate(actual.fibers) if i not in removed]
    retained=[c for c in actual.crosslinks if c.fiber_i not in removed and c.fiber_j not in removed]
    expected=[r for r in rows if r[0] not in removed and r[1] not in removed]
    for i in sorted(selected,reverse=True):ref.remove_fiber(i)
    out=defected_lattice(lambda:actual,{},defect_fraction=fraction,seed=seed)
    assert out is actual and out.fibers is old_list
    assert all(a is b for a,b in zip(out.fibers,keep)) and len(out.fibers)==len(keep)
    assert all(a is b for a,b in zip(out.crosslinks,retained)) and len(out.crosslinks)==len(retained)
    assert inventory(out)==([i for i in ids if i not in removed],expected)
    assert out.to_dict()==ref.to_dict()


def test_subclass_remove_hooks_are_preserved():
    class Custom(FiberNetwork):
        seen=[]
        def remove_fiber(self,index):
            self.seen.append(int(index))
            super().remove_fiber(index)
    c=make(Custom);out=defected_lattice(lambda:c,{},defect_fraction=.25,seed=4)
    assert out is c and c.seen==sorted(np.random.default_rng(4).choice(12,3,replace=False),reverse=True)


@pytest.mark.parametrize('bad',[[-1],[12],[1,1],[True],np.ma.array([1],mask=[True])])
def test_invalid_indices_do_not_mutate(bad):
    a=make();original=a.to_dict()
    with pytest.raises(ValueError):a._remove_fibers_bulk(bad)
    assert a.to_dict()==original


def test_invalid_original_joint_fails_closed_before_any_mutation():
    a=make();a.crosslinks[-1].fiber_j=12;original=a.to_dict()
    with pytest.raises(ValueError,match='incidence'):
        defected_lattice(lambda:a,{},defect_fraction=.25,seed=4)
    assert a.to_dict()==original


def test_instance_remove_hook_is_preserved():
    c=make();seen=[];original=c.remove_fiber
    def hook(i):
        seen.append(int(i));original(i)
    c.remove_fiber=hook
    out=defected_lattice(lambda:c,{},defect_fraction=.25,seed=4)
    assert out is c and seen==sorted(np.random.default_rng(4).choice(12,3,replace=False),reverse=True)
