import numpy as np

from examples.charge_contact_order import compare_contact_order


def test_contact_order_changes_static_field_at_identical_geometry():
    result = compare_contact_order()
    first, second = result["AB_then_BC"], result["BC_then_AB"]
    np.testing.assert_allclose(first["charge_C"], 300e-15*np.array([.75, .1875, .0625]),
                               rtol=0., atol=1e-27)
    np.testing.assert_allclose(second["charge_C"], 300e-15*np.array([.75, .25, 0.]),
                               rtol=0., atol=1e-27)
    assert first["joule_heat_J"] > second["joule_heat_J"] > 0.
    assert np.linalg.norm(first["fiber_force_N"][2]) > 1e-12
    np.testing.assert_array_equal(second["fiber_force_N"][2], 0.)
