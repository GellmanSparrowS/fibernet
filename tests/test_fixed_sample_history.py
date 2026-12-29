import numpy as np
import pytest
from fibernet.sim._contact_friction_path import FixedSampleHistory

def test_stable_ids_preserve_nonzero_history_and_readonly_state():
    ids=np.array([2**54+1,2**54+3,2**54+10],np.int64);s=np.array([[1e-6,0,0],[0,2e-6,0],[0,0,3e-6]])
    h=FixedSampleHistory(2**55,ids,s);ids[:]=0;s[:]=0
    out=h.gather(np.array([2**54,2**54+1,2**54+2,2**54+3],np.int64),start=2**54,stop=2**54+5)
    np.testing.assert_array_equal(out,[[0,0,0],[1e-6,0,0],[0,0,0],[0,2e-6,0]])
    assert not h.ids.flags.writeable and not h.spring_m.flags.writeable
    with pytest.raises(ValueError):h.gather(np.array([2**54+2],np.int64),start=2**54,stop=2**54+5)
    with pytest.raises(ValueError):h.gather(np.array([],np.int64),start=2**54,stop=2**54+5)

def test_reject_malformed_and_no_history_at_opening():
    s=np.array([[1e-6,0.,0.]])
    for ids in (np.array([1.]),np.array([True]),np.array([-1]),np.array([10]),np.ma.array([1],mask=[True])):
        with pytest.raises(ValueError):FixedSampleHistory(10,ids,s)
    for spring in (np.zeros((1,3)),np.array([[np.nan,0.,0.]]),np.array([[np.nextafter(0.,1.),0.,0.]]),np.ones((1,3),np.float32)):
        with pytest.raises(ValueError):FixedSampleHistory(10,np.array([1]),spring)
    h=FixedSampleHistory(10,np.array([1]),s)
    for live in (np.array([1,1]),np.array([2,1]),np.array([1.]),np.array([10]),np.array([2])):
        with pytest.raises(ValueError):h.gather(live,start=0,stop=10)
    # Committed physical opening produces a new empty snapshot. Trial
    # snapshots remain immutable and no old nonzero state is inferred.
    new=FixedSampleHistory(10,np.empty(0,np.int64),np.empty((0,3)))
    np.testing.assert_array_equal(new.gather(np.array([1]),start=0,stop=10),0.)
    np.testing.assert_array_equal(h.spring_m,s)


def test_unsigned_live_ids_above_exact_float_integer_range():
    base=2**54;h=FixedSampleHistory(2**55,np.array([base+1,base+3],dtype=np.uint64),np.array([[1e-6,0.,0.],[2e-6,0.,0.]]))
    live=np.array([base,base+1,base+2,base+3],dtype=np.uint64)
    np.testing.assert_array_equal(h.gather(live,start=base,stop=base+4),[[0,0,0],[1e-6,0,0],[0,0,0],[2e-6,0,0]])
    with pytest.raises(ValueError):h.gather(np.array([base,base+2,base+3],np.uint64),start=base,stop=base+4)


def test_returned_array_metadata_cannot_mutate_snapshot():
    h=FixedSampleHistory(10,np.array([1,3],dtype=np.int64),np.array([[1e-6,0,0],[0,2e-6,0]],dtype=float))
    x=h.spring_m;x.dtype=np.int64;x.shape=(6,);x.strides=(0,)
    k=h.ids;k.dtype=np.int32;k.shape=(2,2);k.strides=(0,0)
    np.testing.assert_array_equal(h.gather(np.array([1,3]),start=0,stop=10),[[1e-6,0,0],[0,2e-6,0]])
    np.testing.assert_array_equal(h.ids,[1,3]);assert h.ids.shape==(2,) and h.spring_m.dtype==np.float64
    with pytest.raises(AttributeError):h._capacity=11
