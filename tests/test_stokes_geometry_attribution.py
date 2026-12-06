import numpy as np
from fibernet.sim._tet4_stokes_geometry_attribution import _EDGES, _form_by_tet


def test_exact_quadratic_gradient_and_linear_pressure():
    X = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    x = np.concatenate((X, X[_EDGES].mean(axis=1)))[:, 0]
    u = np.c_[x**2, np.zeros((10,2))]
    v = np.c_[3 * x**2, np.zeros((10,2))]
    p = 2 * X[:,0] + 1.
    q = -3 * X[:,0]
    # ∫ x² over unit simplex = 1/60; ∫ x = 1/24.
    # ∇u:∇v = 12x²; -(p div v + q div u) = -6x² - 6x.
    a,b = _form_by_tet(X[None], u[None], p[None], v[None], q[None], .4)
    np.testing.assert_allclose(a, [.4 * 12/60], rtol=1e-14, atol=0)
    np.testing.assert_allclose(b, [-6/60-6/24], rtol=1e-14, atol=0)
    c,d = _form_by_tet(X[None], v[None], q[None], u[None], p[None], .4)
    np.testing.assert_allclose(c, a, rtol=1e-14, atol=0)
    np.testing.assert_allclose(d, b, rtol=1e-14, atol=0)


def test_identical_operators_zero_and_translated_gradients_equivalent():
    X = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    x = np.concatenate((X, X[_EDGES].mean(axis=1)))
    args = (x[None], np.arange(4)[None], 2*x[None], np.ones((1,4)), 1.)
    a,b = _form_by_tet(X[None], *args)
    c,d = _form_by_tet((X+np.array([2.,-3.,3.]))[None], *args)
    np.testing.assert_array_equal(a,c)
    np.testing.assert_array_equal(b,d)
