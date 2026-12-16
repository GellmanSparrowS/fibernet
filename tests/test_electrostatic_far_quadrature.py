import numpy as np
import pytest

from fibernet.sim import _electrostatic_pairs as pairs


@pytest.mark.parametrize(
    ("gap", "order"),
    [(1.9999999, 24), (2.0, 24), (2.0000001, 12), (8.0, 12)],
)
@pytest.mark.parametrize("length", [1.0, 0.01])
def test_quadrature_switch_preserves_endpoint_loads(monkeypatch, gap, order, length):
    calls = []
    rule = pairs._rule

    def record(actual):
        calls.append(actual)
        return rule(actual)

    monkeypatch.setattr(pairs, "_rule", record)
    p = np.array(
        [[0, -0.5, 0], [0, 0.5, 0], [gap, -length / 2, 0], [gap, length / 2, 0]],
        dtype=float,
    )
    edges = np.arange(4).reshape(2, 2)
    radii = np.full(2, 0.025)

    def solve(points, charges, **kwargs):
        return pairs.interactions(
            points, edges, np.asarray(charges), radii, [0, 1], 1.0, **kwargs
        )

    force, energy, total, far = solve(p, [1.0, -1.0])
    assert calls == [order]
    exact, ref_energy, *_ = solve(p, [1.0, -1.0], reference=True)
    assert calls == [order]  # the oracle neither uses nor counts either batch
    assert total == far == 1
    scale = np.linalg.norm(exact)
    np.testing.assert_allclose(force, exact, atol=2e-12 * scale, rtol=0)
    np.testing.assert_allclose(energy, ref_energy, rtol=2e-12, atol=0)
    oracle = 2.0 / (
        gap * (np.hypot(gap, (1 + length) / 2) + np.hypot(gap, (1 - length) / 2))
    )
    np.testing.assert_allclose(force[:2, 0].sum(), oracle, rtol=3e-13)
    rev = [3, 2, 1, 0]
    swapped, swapped_energy, *_ = solve(p[rev] + [12, -8, 0.125], [-1.0, 1.0])
    np.testing.assert_allclose(swapped[rev], force, atol=2e-12 * scale, rtol=0)
    np.testing.assert_allclose(swapped_energy, energy, rtol=2e-12, atol=0)


def test_small_near_charge_can_reverse_force_of_far_source():
    p = 1e-6 * np.array(
        [[0, -1, 0], [0, 1, 0], [-100, -10, 0], [-100, 10, 0], [5, -10, 0], [5, 10, 0]]
    )
    q = np.array([1.0, 1.0, 0.01]) * 1e-15
    k = 1.0 / (4 * np.pi * 8.8541878128e-12)

    def solve(n):
        fields = pairs.interactions(
            p[: 2 * n],
            np.arange(2 * n).reshape(n, 2),
            q[:n],
            np.full(n, 0.5e-6),
            list(range(n)),
            k,
        )
        return fields[0]

    def oracle(d, charge):
        return 2 * k * q[0] * charge / (d * (np.hypot(d, 11e-6) + np.hypot(d, 9e-6)))

    full, no_near = solve(3), solve(2)
    expected = oracle(100e-6, q[1]) - oracle(5e-6, q[2])
    np.testing.assert_allclose(full[:2, 0], expected / 2, rtol=2e-12)
    np.testing.assert_allclose(no_near[:2, 0], oracle(100e-6, q[1]) / 2, rtol=2e-12)
    assert full[:2, 0].sum() < 0 < no_near[:2, 0].sum()
    assert np.linalg.norm(full.sum(axis=0)) < 1e-13 * np.linalg.norm(full)
