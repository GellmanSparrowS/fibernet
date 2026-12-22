import numpy as np
import pytest
from examples.periodic_frame_two_scale_coupon import compare


def test_full_tensor_plate_transfer():
    result = compare()
    assert result["n"] == 2
    assert result["beam_nodes"] == 160 and result["beam_rods"] == 240
    assert result["stroke_m"] == 2e-6 and result["volume_m3"] == 8e-9
    C = np.array(result["periodic_stiffness_Pa"])
    assert C.shape == (6, 6) and np.linalg.eigvalsh(C)[0] > 0
    assert np.max(abs(C - np.diag(np.diag(C)))) > 10
    for mode in result["modes"].values():
        rows = mode["continuum"]
        assert [r["cells"] for r in rows] == [162,1296]
        np.testing.assert_allclose(
            [mode["beam_energy_J"],*(r["energy_J"] for r in rows)],
            .5*result["stroke_m"]*np.array([mode["beam_N"],*(r["force_N"] for r in rows)]),
            rtol=1e-7,atol=0.)
    assert abs(result["modes"]["axial"]["fine_relative_force_difference"]) < .005
    assert -.10 < result["modes"]["transverse"]["fine_relative_force_difference"] < -.05


def test_reject_out_of_scope_size():
    with pytest.raises(ValueError):
        compare(5)
