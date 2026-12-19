"""Physical row checks for the electrostatic fixed-stop example."""

import numpy as np
import pytest

from examples import electrostatic_contact_feedback as example


def test_weak_stop_recovers_physical_balance(monkeypatch):
    # Compliance of three stops on the reference 3-D beam fixture, in m/N.
    c = np.array([
        [32.31386899504152, 7.028866583931651, .9814096113712127],
        [7.028866583931651, 23.786933509014965, 6.629389693027272],
        [.9814096113712127, 6.629389693027272, 32.59948813663948],
    ])
    expected = np.array([4.916133807863702e-14, 0., 2.5949088646525974e-11])
    free = np.array([0., 3.2899933137038544e-6, 0.]) - c @ expected
    # Reproduce a resolved NNLS support with roundoff in transformed
    # coordinates, independently of the version of scipy.optimize.nnls.
    approximate = expected.copy()
    approximate[0] *= 1 - 3e-10
    chol = np.linalg.cholesky(c)
    target = np.linalg.solve(chol, -free)
    scale = np.max(np.abs(target)) / np.max(np.abs(chol))
    monkeypatch.setattr(example, "nnls", lambda *args, **kwargs: (approximate / scale, 0.))
    result = example._normal_reactions(c, free)
    np.testing.assert_allclose(result, expected, rtol=5e-13, atol=0)
    assert result[1] == 0
    assert (free + c @ result)[1] > 3e-6


def test_accepted_nnls_reaction_does_not_use_the_retry(monkeypatch):
    def unnecessary(*args, **kwargs):
        raise AssertionError("a balanced result must not be polished")

    monkeypatch.setattr(example.np.linalg, "solve", unnecessary)
    np.testing.assert_array_equal(
        example._normal_reactions(np.diag([1., 1.]), np.array([-1e-10, 2e-6])),
        [1e-10, 0.0],
    )


def test_missing_active_contact_is_not_silently_accepted(monkeypatch):
    # The suggested set leaves an independent row penetrated.
    monkeypatch.setattr(example, "nnls", lambda *args, **kwargs: (np.array([1., 0., 0.]), 0.))
    with pytest.raises(RuntimeError, match="normal-contact balance did not close"):
        example._normal_reactions(np.eye(3), np.array([-1e-8, -1e-12, 100e-8]))
