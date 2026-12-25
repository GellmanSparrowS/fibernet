"""Analytic reference for the larger periodic transport resource envelope."""
import pytest
from examples.large_periodic_linear_transport import run
from fibernet.sim import linear_transport as transport

def test_heterogeneous_periodic_analytic_reference():
    result=run(8)
    assert result["winding_rank"]==3 and result["stable_ids"]
    assert result["fibers"]==2048
    assert result["tensor_error"]<1e-10
    assert result["conductivity_error"]<1e-10
    assert result["current_rel_max"]<1e-7

def test_benchmark_refuses_unbounded_inputs():
    for bad in (True,2,65,4.5):
        with pytest.raises(ValueError,match="side must be an integer"):
            run(bad)
    assert transport._PERIODIC_MAX_NODES==288000
    assert transport._PERIODIC_MAX_EDGES==1050000
