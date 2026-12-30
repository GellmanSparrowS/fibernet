import math,numpy as np,pytest
from fibernet import Fiber,FiberNetwork
from fibernet.core.pbc import PeriodicBox
@pytest.mark.parametrize('scale',[1e-100,1e-16,1e-6,1.,1e3])
def test_periodic_positive_axes_and_measure(scale):
 b=PeriodicBox([scale,scale,0.])
 np.testing.assert_allclose(b.wrap_point([1.2*scale,-.3*scale,2*scale])/scale,[.2,.7,2.],rtol=2e-15,atol=1e-15)
 np.testing.assert_allclose(b.minimum_image([.8*scale,-.9*scale,2*scale])/scale,[-.2,.1,2.],rtol=2e-15,atol=1e-15)
 assert b.distance([.9*scale,.6*scale,0],[.1*scale,.6*scale,0])/scale==pytest.approx(.2)
 assert b.volume()/scale**2==pytest.approx(1.)
def test_tiny_positive_axis_not_ignored_when_another_is_large():
 b=PeriodicBox([1e-16,3.,0]);assert b.volume()==pytest.approx(3e-16,rel=1e-14,abs=0)
 np.testing.assert_allclose(b.wrap_point([1.2e-16,1.,0]),[.2e-16,1.,0],rtol=2e-15,atol=0)
def test_tiny_whole_translation_and_crossing_rejection():
 s=1e-16;b=PeriodicBox([s,s,0]);a=Fiber(np.array([[1.2,.2,0],[1.4,.4,0]])*s,radius=.01*s);n=FiberNetwork(fibers=[a],dimension=2)
 r=b.wrap_network(n)
 np.testing.assert_allclose(r.fibers[0].centerline/s,[[.2,.2,0],[.4,.4,0]],rtol=2e-15,atol=1e-15)
 assert r.fibers[0].length/a.length==pytest.approx(1.)
 bad=FiberNetwork(fibers=[Fiber(np.array([[.9,.2,0],[1.1,.3,0]])*s)],dimension=2)
 with pytest.raises(NotImplementedError):b.wrap_network(bad)
