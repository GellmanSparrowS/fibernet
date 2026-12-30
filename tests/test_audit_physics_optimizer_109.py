"""Hard reference-volume feasibility for the public PhysicsOptimizer."""
import math

import pytest

t = pytest.importorskip("torch")
from fibernet.ml import DifferentiableFEA, PhysicsOptimizer


def _fixture(dtype):
    x = t.tensor([[0.,0],[1.,0],[3.,0]],dtype=dtype)
    e = t.tensor([[0,1],[1,2]])
    f = t.zeros_like(x)
    f[-1,0] = 1000.
    return e,x,f,t.tensor([0])


@pytest.mark.parametrize("dtype",[t.float32,t.float64])
@pytest.mark.parametrize("initial",[.0001,.2])
def test_hard_volume_feasible_with_bounds_and_post_step_history(dtype,initial):
    e,x,f,fixed = _fixture(dtype)
    budget = .002
    result = PhysicsOptimizer(DifferentiableFEA(1e9,"spring"),lr=.03,
                              volume_constraint=budget,penalty_weight=0.).optimize(
        e,x,t.full((2,),initial,dtype=dtype),f,fixed,
        n_iterations=5,min_radius=.005,max_radius=.05,verbose=False)
    r = result["optimized_radii"]
    assert bool((r >= .005).all() and (r <= .05).all())
    actual = math.pi * (r.double().square()*t.tensor([1.,2.],dtype=t.float64)).sum().item()
    assert actual <= budget*(1+2e-7)
    assert result["final_result"]["volume"].item() <= budget
    assert len(result["history"]["volume"]) == 5
    assert all(v <= budget for v in result["history"]["volume"])
    assert result["history"]["volume"][-1] == result["final_result"]["volume"].item()
    assert result["history"]["objective"][-1] == result["final_result"]["compliance"].item()
    assert result["history"]["max_stress"][-1] == result["final_result"]["max_stress"].item()


def test_impossible_lower_bound_rejected_before_optimizer():
    e,x,f,fixed = _fixture(t.float64)
    with pytest.raises(ValueError,match="infeasible"):
        PhysicsOptimizer(DifferentiableFEA(1e9,"spring"),volume_constraint=.0001).optimize(
            e,x,t.full((2,),.01,dtype=t.float64),f,fixed,
            min_radius=.005,max_radius=.05,verbose=False)


@pytest.mark.parametrize("budget,lo,hi", [(float("nan"),.005,.05),(.001,.01,.005)])
def test_invalid_volume_and_bounds_rejected(budget,lo,hi):
    e,x,f,fixed = _fixture(t.float64)
    with pytest.raises(ValueError,match="invalid volume budget"):
        PhysicsOptimizer(DifferentiableFEA(1e9,"spring"),volume_constraint=budget).optimize(
            e,x,t.full((2,),.01,dtype=t.float64),f,fixed,min_radius=lo,max_radius=hi,verbose=False)


def test_exact_minimum_budget():
    e,x,f,fixed = _fixture(t.float64)
    min_radius = .005
    r = t.full((2,),min_radius,dtype=t.float64)
    model = DifferentiableFEA(1e9,"spring")
    budget = model(e,x,r,f,fixed)["volume"].item()
    result = PhysicsOptimizer(model,lr=.03,volume_constraint=budget).optimize(
        e,x,t.full((2,),.02,dtype=t.float64),f,fixed,
        n_iterations=3,min_radius=min_radius,max_radius=.05,verbose=False)
    assert t.equal(result["optimized_radii"],r)
    assert result["history"]["volume"] == [budget]*3
