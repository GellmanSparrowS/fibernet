"""Numerical controls for dimensional-extreme ensemble moments and R²."""
import numpy as np
import pytest

from fibernet.ml.physical_surrogate import r2_score
from fibernet.utils.ensemble import EnsembleResult, ensemble_analysis


@pytest.mark.parametrize("float64_only", [False, True])
def test_r2_keeps_small_variation_at_large_offset(float64_only, monkeypatch):
    if float64_only:
        # Emulate the Windows ABI where long double has binary64 precision/range.
        monkeypatch.setattr(np, "longdouble", np.float64)
    true = 1e16 + 2 * np.arange(4)
    predicted = true + 2
    assert r2_score(true, predicted) == pytest.approx(.2, abs=1e-14)
    assert r2_score(true, true) == 1.
    # Each column has the same physical shift error after appropriate units;
    # centered input range is [0,2,4,6], SSE=16 and SST=20.
    y = np.column_stack([true, 2e-200 * np.arange(4)])
    p = np.column_stack([predicted, 2e-200 * (np.arange(4) + 1)])
    assert r2_score(y, p) == pytest.approx(.2, abs=1e-14)
    # Difference from the chosen reference would overflow binary64.
    extreme = np.array([-1e308, 1e308])
    assert r2_score(extreme, np.zeros(2)) == pytest.approx(0., abs=1e-14)
    assert r2_score(extreme, extreme) == 1.


@pytest.mark.parametrize("float64_only", [False, True])
@pytest.mark.parametrize("values,mean,std", [
    ([1e-200, 2e-200], 1.5e-200, 5e-201),
    ([1e200, 2e200], 1.5e200, 5e199),
    ([1e308, 1e308], 1e308, 0.),
    ([-1e308, 1e308], 0., 1e308),
    ([1e16, 1e16+2], 1e16, 1.),
])
def test_ensemble_moments_keep_units_and_finite_variance(float64_only, values, mean, std, monkeypatch):
    if float64_only:
        monkeypatch.setattr(np, "longdouble", np.float64)
    result = ensemble_analysis(
        EnsembleResult(networks=list(values), seeds=[41,42]),
        lambda value: {"metric": value},
        show_progress=False,
    )["metric"]
    assert result["num_valid"] == 2
    assert result["seeds"] == [41,42]
    # Absolute tolerance zero: tiny nonzero variance must never pass as zero.
    assert result["mean"] == pytest.approx(mean, rel=1e-14, abs=0.)
    assert result["std"] == pytest.approx(std, rel=1e-14, abs=0.)
