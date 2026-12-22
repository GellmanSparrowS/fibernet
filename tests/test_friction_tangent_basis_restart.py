"""Synthetic restart regression for the example's coupled Coulomb solve."""

import numpy as np

from examples.preloaded_fiber_friction import _project_tractions


def _update(operator, drive, caps, traction, slip):
    lipschitz = float(np.linalg.eigvalsh(operator)[-1])
    updated = _project_tractions(operator, drive-slip, traction, caps, lipschitz)
    return updated, drive-operator @ updated


def test_restarted_friction_history_uses_current_tangent_coordinates():
    operator = np.array([
        [2.0, .18, .23, -.16],
        [.18, 1.5, -.12, .20],
        [.23, -.12, 1.8, .30],
        [-.16, .20, .30, 2.3],
    ])
    caps = np.array([.65, .75])
    first = np.array([2.0, .5, -.35, .6])
    traction, slip = _update(operator, first, caps, np.zeros(4), np.zeros(4))
    assert np.linalg.norm(slip) > .1
    terminal = first + np.array([-.48, .29, .16, -.51])
    expected, expected_slip = _update(operator, terminal, caps, traction, slip)

    # The same two physical tangent planes, encoded in different bases.
    basis = np.zeros((4, 4))
    for i, angle in enumerate((.94, -.61)):
        c, s = np.cos(angle), np.sin(angle)
        basis[2*i:2*i+2, 2*i:2*i+2] = [[c, -s], [s, c]]
    local_operator = basis.T @ operator @ basis
    local_terminal = basis.T @ terminal
    restarted, restarted_slip = _update(
        local_operator, local_terminal, caps, basis.T @ traction, basis.T @ slip,
    )
    np.testing.assert_allclose(basis @ restarted, expected, atol=4e-12, rtol=0.)
    np.testing.assert_allclose(basis @ restarted_slip, expected_slip, atol=4e-12, rtol=0.)

    # With the wrong history, the same solver still respects the caps. A
    # capacity check alone therefore cannot detect a basis mismatch.
    wrong, _ = _update(local_operator, local_terminal, caps, basis.T @ traction, slip)
    assert np.all(np.linalg.norm(wrong.reshape(-1, 2), axis=1) <= caps*(1.+2e-14))
    assert np.linalg.norm(basis @ wrong-expected) > .10
