import math
import numpy as np
import pytest
from fibernet import Fiber,FiberNetwork

@pytest.mark.parametrize("scale",[1e-250,1e-13,1e-9,1.,1e3,1e250])
def test_scale_invariant_bent_fiber(scale):
 p=np.array([[0.,0.,0.],[1.,1.,0.],[2.,0.,0.]])*scale
 f=Fiber(p,radius=.01*scale)
 assert f.tortuosity()==pytest.approx(math.sqrt(2),rel=2e-15)

def test_true_closed_and_nearly_closed():
 f=Fiber(np.array([[0.,0.,0.],[1.,1.,0.],[0.,0.,0.]]));assert math.isinf(f.tortuosity())
 p=np.array([[0.,0.,0.],[1.,0.,0.],[1e-15,0.,0.]])
 f=Fiber(p);assert f.tortuosity()==pytest.approx((2-1e-15)/1e-15,rel=1e-15)

def test_zero_length_and_nonfinite_rejected():
 for p in (np.zeros((2,3)),np.array([[0.,0.,0.],[float('inf'),0.,0.]])):
  with pytest.raises(ValueError):Fiber(p).tortuosity()

def test_public_summary_tiny_scale_is_not_infinite():
 f=Fiber(np.array([[0.,0.,0.],[1.,1.,0.],[2.,0.,0.]])*1e-13)
 text=FiberNetwork(fibers=[f]).describe()
 assert 'Tortuosity:\n  Mean: 1.414' in text
