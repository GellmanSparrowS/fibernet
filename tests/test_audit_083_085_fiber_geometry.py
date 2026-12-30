"""Analytical section moments and nonuniform sampling controls."""
import numpy as np
import pytest
from fibernet import Fiber
from fibernet.core.fiber import CrossSection

@pytest.mark.parametrize('scale',[1e-6,1.,1e3])
def test_sections_and_dimension_fourth_power(scale):
    a,b=2*scale,.3*scale
    f=Fiber([[0,0,0],[1,0,0]],radius=a,cross_section=CrossSection.ELLIPTICAL,
            cross_section_params={'semi_minor':b})
    np.testing.assert_allclose(f.second_moment_area,[np.pi*a*b**3/4,np.pi*a**3*b/4],rtol=1e-13,atol=0)
    r,ri=1.2*scale,1.1*scale
    h=Fiber([[0,0,0],[1,0,0]],radius=r,cross_section=CrossSection.HOLLOW_CIRCULAR,
            cross_section_params={'inner_radius':ri})
    np.testing.assert_allclose(h.second_moment_area,[np.pi*(r**4-ri**4)/4]*2,rtol=1e-13,atol=0)
    h.cross_section_params['inner_radius']=r
    with pytest.raises(ValueError,match='smaller'):
        _=h.second_moment_area

@pytest.mark.parametrize('radius',[1e-6,1.,7.,1000.])
def test_nonuniform_circle_curvature_and_sampling_order(radius):
    for theta in (np.linspace(0,2,80), np.linspace(0,1,80)**2*2,
                  np.array([0.,.1,.101,.2,1.,1.1,2.])):
        p=radius*np.c_[np.cos(theta),np.sin(theta),np.zeros(len(theta))]
        k=Fiber(p).curvature()
        np.testing.assert_allclose(k,np.full(len(theta),1/radius),rtol=2e-9,atol=0)
        np.testing.assert_allclose(Fiber(p[::-1]).curvature(),k[::-1],rtol=2e-9,atol=0)

def test_true_line_and_cusp_and_coincidence():
    assert np.array_equal(Fiber([[0,0,0],[.001,0,0],[2,0,0]]).curvature(),np.zeros(3))
    for p in [[[0,0,0],[1,0,0],[.5,0,0]],[[0,0,0],[0,0,0],[1,0,0]]]:
        with pytest.raises(ValueError,match='curvature'):
            Fiber(p).curvature()
