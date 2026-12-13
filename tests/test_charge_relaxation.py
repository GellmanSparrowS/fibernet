import numpy as np
import pytest
from scipy.integrate import solve_ivp

from fibernet.sim._charge_relaxation import advance_passive_charge


def _branch(n, i, j, value=1.0):
    a = np.zeros((n, n))
    a[i, j] = a[j, i] = value
    return a


def test_contact_order_and_all_open():
    a = np.eye(3)
    d = np.log(2.) / 2
    q = np.array([1., 0., 0.])
    ab, bc = _branch(3, 0, 1), _branch(3, 1, 2)
    x, h1 = advance_passive_charge(q, a, ab, [0]*3, d)
    frozen, h0 = advance_passive_charge(x, a, np.zeros((3, 3)), [0]*3, 40.)
    np.testing.assert_array_equal(x, frozen)
    assert h0 == 0.
    end, h2 = advance_passive_charge(frozen, a, bc, [0]*3, d)
    np.testing.assert_allclose(end, [.75, .1875, .0625], atol=5e-15)
    assert h1 + h2 == pytest.approx(51/256)
    w, e1 = advance_passive_charge(q, a, bc, [0]*3, d)
    back, e2 = advance_passive_charge(w, a, ab, [0]*3, d)
    np.testing.assert_allclose(back, [.75, .25, 0.], atol=5e-15)
    assert e1 + e2 == pytest.approx(3/16)


def test_net_neutral_with_explicit_ground_and_mutual_capacitance():
    b = _branch(5, 0, 1, .35) + _branch(5, 2, 3, .14)
    g = np.array([.2, 0., 0., 0., 0.])
    # Grounded, isolated, and floating components interact capacitively.
    v_coupling = np.array([.4, .2, .3, -.1, .2])
    mat = np.eye(5) + np.outer(v_coupling, v_coupling)
    q = np.array([1., -1., .3, .2, -.5])
    t = 2.
    x, h = advance_passive_charge(q*1e-15, mat*1e15, b*1e-9, g*1e-9, t*1e-6)
    lap = np.diag(b.sum(axis=1)+g)-b

    def law(_, y):
        v = mat @ y[:5]
        return np.r_[-lap @ v, v @ lap @ v, g @ v]

    init = np.r_[q, 0., 0.]
    expected = solve_ivp(law, (0., t), init, method="DOP853", rtol=1e-12,
                         atol=1e-13).y[:, -1]
    np.testing.assert_allclose(x/1e-15, expected[:5], atol=2e-12)
    assert h / 1e-15 == pytest.approx(expected[5], rel=1e-11)
    assert (q-(x/1e-15)).sum() == pytest.approx(expected[6])
    assert x[4] == q[4]*1e-15
    assert x[2:4].sum() == pytest.approx(q[2:4].sum()*1e-15, abs=1e-28)
    ids = np.array([4, 2, 0, 3, 1])
    m = np.ix_(ids, ids)
    ordered, heat = advance_passive_charge(q[ids]*1e-15, mat[m]*1e15, b[m]*1e-9, g[ids]*1e-9, t*1e-6)
    np.testing.assert_allclose(ordered, x[ids], atol=1e-28, rtol=0.)
    assert heat == pytest.approx(h, abs=1e-29)


def test_short_interval_heat_not_lost_to_subtraction():
    dt = 1e-20
    x, h = advance_passive_charge([1.], [[1.]], [[0.]], [1.], dt)
    assert h == pytest.approx(dt, rel=1e-13, abs=0.)
    np.testing.assert_array_equal(x, [1.])


@pytest.mark.parametrize("edit", [
    {0: [True, False]}, {1: [[1., 2.], [2., 1.]]},
    {1: [[1., 1.], [0., 1.]]}, {2: [[0., -1.], [-1., 0.]]},
    {2: [[1., 0.], [0., 1.]]}, {2: [[0., 1.], [0., 0.]]},
    {3: [-1., 0.]}, {4: float("inf")}, {4: -1.}, {4: [1.]},
])
def test_invalid_contract(edit):
    args = [[1., 0.], np.eye(2), _branch(2, 0, 1), [0., 0.], 1.]
    for k, v in edit.items():
        args[k] = v
    with pytest.raises(ValueError):
        advance_passive_charge(*args)



def test_interval_subdivision_and_floating_equilibrium():
    a = [[1., 0.], [0., 4.]]
    branches = _branch(2, 0, 1, .13)
    start = [1.2, -.2]
    ground = [0., 0.]
    result, heat = advance_passive_charge(start, a, branches, ground, 1.7)
    x, h0 = advance_passive_charge(start, a, branches, ground, .2)
    x, h1 = advance_passive_charge(x, a, branches, ground, 1.5)
    np.testing.assert_allclose(x, result, rtol=0., atol=3e-15)
    assert h0+h1 == pytest.approx(heat, abs=1e-15)
    qeq = [.8, .2]
    result, heat = advance_passive_charge(qeq, a, branches, ground, 1e9)
    np.testing.assert_allclose(result, qeq, rtol=0., atol=2e-16)
    assert heat < 1e-30


def test_unresolved_relaxation_is_rejected_not_rounded_to_open():
    with pytest.raises(ValueError, match="unresolved"):
        advance_passive_charge([1., -1.], np.eye(2), np.zeros((2, 2)),
                               [1., 1e-20], 1.)


def test_return_copy_and_zero_duration():
    q = np.array([.1, -.1])
    x, h = advance_passive_charge(q, np.eye(2), _branch(2, 0, 1), [0., 0.], 0.)
    np.testing.assert_array_equal(x, q)
    assert h == 0.
    assert not np.shares_memory(x, q)



def test_unresolved_interval_does_not_silently_drop_representable_heat():
    # The exponent -1e-325 underflows, but work of order 1e-125 J does not.
    with pytest.raises(ValueError, match="below resolved"):
        advance_passive_charge([1e100], [[1.]], [[0.]], [1e-150], 1e-175)
