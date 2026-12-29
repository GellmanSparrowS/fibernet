import math
from decimal import Decimal as D,localcontext
import numpy as np,pytest
torch=pytest.importorskip("torch")
from fibernet.ml.neural_ode import CreepODE,ODESolver

@pytest.mark.parametrize("model,m,t0,t1",[
 ("power_law",1e-6,1000.,1001.),
 ("logarithmic",.3,1e6,1e6+.125),
 ("power_law",.3,1e8,1e8+.01),
 ("power_law",1e-12,1e12,1e12+.001),
 ("logarithmic",.3,1e12,1e12+.001),
])
def test_creep_small_increment_decimal(model,m,t0,t1):
    with localcontext() as context:
        context.prec=80
        a,b,exponent=D.from_float(t0),D.from_float(t1),D.from_float(m)
        if model=="power_law":
            expected=float(D(".001")*((b/D(1000))**exponent-(a/D(1000))**exponent)/exponent)
        else:
            expected=float(D(".001")*((1+b/D(1000)).ln()-(1+a/D(1000)).ln()))
    law=CreepODE(E=1e9,eta=1e12,model_type=model,n_creep=m)
    t,v=law.predict_creep(0.,1e6,(t0,t1),1)
    assert t.dtype==v.dtype==torch.float64
    assert float(v[-1])==pytest.approx(expected,rel=1e-13,abs=0.)
    _,neg=law.predict_creep(0.,-1e6,(t0,t1),1)
    assert torch.equal(neg,-v)
    _,zero=law.predict_creep(.001,0.,(t0,t1),1)
    assert torch.equal(zero,torch.full_like(zero,.001))

def test_creep_rejects_unrepresentable_time_and_strain():
    m=CreepODE()
    with pytest.raises(ValueError,match="binary64"):
        m.predict_creep(0.,1e6,(2**53+1,2**53+2),1)
    with pytest.raises(ValueError,match="resolved binary64"):
        m.predict_creep(1e20,1e6,(1000.,1001.),1)

@pytest.mark.parametrize("time_dtype",[torch.float32,torch.float64])
def test_ode_stage_time_precision(time_dtype):
    x=torch.zeros(1,dtype=torch.float64)
    t=torch.tensor([0.,.25,1.],dtype=time_dtype)
    a=torch.tensor(1.,dtype=torch.float64,requires_grad=True)
    f=lambda t,x: torch.ones_like(x)*a*t.double()**2
    ans=ODESolver("dopri5",rtol=1e-10,atol=1e-10).solve(f,x,t)
    assert float(ans[-1])==pytest.approx(1/3,rel=1e-12,abs=0.)
    ans[-1].sum().backward()
    assert float(a.grad)==pytest.approx(1/3,rel=1e-12,abs=0.)
    assert float(ans[1])==pytest.approx(.25**3/3,rel=1e-12,abs=0.)

def test_ode_time_controls_reject_unavailable_gradients():
    x=torch.zeros(1,dtype=torch.float64)
    solver=ODESolver()
    with pytest.raises(NotImplementedError,match="output times"):
        solver.solve(lambda t,x:x,x,torch.tensor([0.,1.],requires_grad=True))
    with pytest.raises(ValueError,match="intervals"):
        solver.solve(lambda t,x:x,x,torch.tensor([-1.7e308,1.7e308],dtype=torch.float64))
