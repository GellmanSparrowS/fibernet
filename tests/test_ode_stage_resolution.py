import math,pytest
torch=pytest.importorskip("torch")
from fibernet.ml.neural_ode import ODESolver

@pytest.mark.parametrize("dt",[.125,.375,-.125,-.375])
@pytest.mark.parametrize("method",["rk4","dopri5"])
def test_large_offset_stage_cannot_be_misplaced(dt,method):
    origin=1e15
    x=torch.zeros(1,dtype=torch.float64)
    t=torch.tensor([origin,origin+dt],dtype=torch.float64)
    solver=ODESolver(method,rtol=1e-10,atol=1e-10)
    with pytest.raises(ValueError,match="stage times"):
        solver.solve(lambda t,x:torch.ones_like(x)*(t-origin),x,t)
    # A re-based RHS of the same problem is now accurate.
    out=solver.solve(lambda t,x:torch.ones_like(x)*t,x,torch.tensor([0.,dt],dtype=torch.float64))
    assert float(out[-1])==pytest.approx(dt*dt/2,rel=1e-13)

@pytest.mark.parametrize("dt",[1.,-1.])
def test_large_offset_exact_representable_rk4_stage_is_admitted(dt):
    x=torch.zeros(1,dtype=torch.float64);origin=1e15
    ans=ODESolver("rk4").solve(lambda t,x:torch.ones_like(x)*(t-origin),x,
                                torch.tensor([origin,origin+dt],dtype=torch.float64))
    assert float(ans[-1])==.5

@pytest.mark.parametrize("method",["rk4","dopri5"])
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_small_clock_irregular_time_dependent_output(method,dtype):
    t=torch.linspace(0.,10.,1001,dtype=dtype)
    x=torch.zeros(1,dtype=dtype)
    y=ODESolver(method).solve(lambda t,x:torch.ones_like(x)*t,x,t)
    assert float(y[-1])==pytest.approx(50.,rel=5e-6)
