import numpy as np
import pytest
from examples.periodic_frame_boundary_comparison import compare


def test_exact_cut_and_boundary_work():
    out=compare()
    assert out["original_node_id_min"]==2**54
    assert out["original_edge_id_min"]==2**55
    assert (out["nodes"],out["edges"],out["ports"])==(160,240,96)
    assert out["V_m3"]==8e-9
    np.testing.assert_allclose(out["cut_phase_volume_mm3"],out["phase_volume_mm3"],rtol=1e-12)
    assert abs(out["public_periodic_rel"])<1e-7
    assert 0.<out["gap"]<.06
    np.testing.assert_allclose(
        [out["period_work_J"],out["affine_work_J"]],
        .5*out["V_m3"]*1e-6*np.array([out["PBC_Pa"],out["KUBC_Pa"]]),rtol=1e-10,atol=0.)


@pytest.mark.parametrize("n,seed",[(1,0),(6,0),(True,0),(2,-1),(2,True),(2,2**32)])
def test_invalid_admission(n,seed):
    with pytest.raises(ValueError):
        compare(n,seed)
