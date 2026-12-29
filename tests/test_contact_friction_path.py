"""Synthetic analytic and independent numerical path oracles."""
import numpy as np
import pytest
from fibernet.sim._contact_friction_path import integrate_tangential_friction_path as integrate

def run(s,d,a,b):
    return integrate(np.array([s],float),np.array([d],float),np.array([a]),np.array([b]),1.)

@pytest.mark.parametrize('s,d,a,b,expected,loss',[
    ([0,0,0],[.4,0,0],1,1,[.4,0,0],0),([0,0,0],[3,0,0],1,1,[1,0,0],2),
    ([1,0,0],[-4,0,0],1,1,[-1,0,0],2),([1,0,0],[0,0,0],1,0,[0,0,0],.5),
    ([.8,0,0],[0,0,0],1,.2,[.2,0,0],.3),([1,0,0],[2,0,0],1,.5,[.5,0,0],1.875),
    ([0,0,0],[3,0,0],0,0,[0,0,0],0),([1,0,0],[-4,0,0],1,.5,[-.5,0,0],1.5972222222222223),
    ([1,0,0],[-4,0,0],1,.2,[-.2,0,0],1.2133333333333332)])
def test_analytic_slip_and_reverse(s,d,a,b,expected,loss):
    S,D=run(s,d,a,b);np.testing.assert_allclose(S[0],expected,atol=1e-12);np.testing.assert_allclose(D[0],loss,atol=1e-12)


def test_analytic_transverse_rotation_and_near_cone():
    S,D=run([0,1,0],[2,0,0],1,1)
    np.testing.assert_allclose(S[0],[np.tanh(2.),1/np.cosh(2.),0.],rtol=1e-12,atol=1e-12);np.testing.assert_allclose(D[0],np.log(np.cosh(2.)),rtol=1e-12)
    S,_=run([0,1,0],[1e-4,0,0],1,1e-18);z=1e-4*np.log(1e18)/(1-1e-18)
    np.testing.assert_allclose(S[0]/1e-18,[np.tanh(z),1/np.cosh(z),0.],rtol=1e-10,atol=1e-13)
    S,_=run([-1,1e-14,0],[.99,0,0],1,1e-15);z=np.arcsinh(-1/1e-14)+.99*np.log(1e15)/(1-1e-15)
    np.testing.assert_allclose(S[0]/1e-15,[np.tanh(z),1/np.cosh(z),0.],rtol=1e-8,atol=1e-10)


def test_variable_pressure_independent_fine_step_and_rotation():
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(218);N=24;a=rng.uniform(.2,2,N);b=rng.uniform(.05,2.5,N);b[:4]=0.;a[4:8]=0.
    s=rng.normal(size=(N,3));s=s/np.linalg.norm(s,axis=1)[:,None]*(rng.uniform(0,1,N)*a)[:,None];d=rng.normal(size=s.shape)*2
    S,D=integrate(s,d,a,b,1.);p=s.copy();loss=np.zeros(N);steps=20000
    for i in range(steps):
        trial=p+d/steps;r=a+(b-a)*((i+1)/steps);mag=np.linalg.norm(trial,axis=1);factor=np.minimum(1.,np.divide(r,mag,out=np.ones(N),where=mag>0));p=trial*factor[:,None];loss+=r*np.linalg.norm(trial-p,axis=1)
    np.testing.assert_allclose(S,p,rtol=0.,atol=5e-5);np.testing.assert_allclose(D,loss,rtol=0.,atol=5e-4)
    Q=Rotation.from_rotvec([.7,-.35,.5]).as_matrix();Sr,Dr=integrate(s@Q.T,d@Q.T,a,b,1.)
    np.testing.assert_allclose(Sr,S@Q.T,rtol=1e-9,atol=1e-10);np.testing.assert_allclose(Dr,D,rtol=1e-9,atol=1e-10)


def test_closed_domains_and_trial_state():
    for s,a in (([1e-200,0,0],0),([1e-40,0,0],0),([1e-35,0,0],1e-100)):
        with pytest.raises(ValueError):run(s,[0,0,0],a,a)
    with pytest.raises(ValueError):integrate(np.ma.array([[0.,0,0]],mask=False),np.zeros((1,3)),[1.],[1.],1.)
    with pytest.raises(ValueError):integrate(np.zeros((1,3)),np.zeros((1,3)),[1.],[1.],True)
    s=np.array([[.7,0,0]]);d=np.array([[-2.4,1.3,0]]);a=np.array([1.]);b=np.array([.1]);S,D=integrate(s,d,a,b,1.);trial,_=integrate(s,d,a,b,1.,compute_loss=False)
    np.testing.assert_array_equal(trial,S);assert D[0]>0
    np.testing.assert_array_equal(s,[[.7,0,0]])
