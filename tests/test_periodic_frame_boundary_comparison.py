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


def test_six_modes_preserve_default_and_check_shear():
    old=compare()
    extended=compare(six_modes=True)
    info=extended.pop("six_modes")
    for row in (old,extended):
        row.pop("seconds")
    assert old==extended
    assert tuple(info["voigt_order"])==("xx","yy","zz","yz","xz","xy")
    P,K=np.asarray(info["PBC_Pa"]),np.asarray(info["KUBC_Pa"])
    np.testing.assert_allclose(P[0,0],old["PBC_Pa"],rtol=1.e-8,atol=0.)
    np.testing.assert_allclose(K[0,0],old["KUBC_Pa"],rtol=1.e-8,atol=0.)
    assert np.min(info["relative_energy_gap_eigenvalues"]) >= -info["psd_roundoff_tolerance"]
    assert min(info["relative_shear_diag"])>5.*old["gap"]
    strain=np.asarray(info["mixed_engineering_strain"])
    for tensor,replay in zip((P,K),info["solver_receipts"]):
        np.testing.assert_allclose(.5*strain@tensor@strain,
            replay["mixed_energy_density_J_m3"],rtol=1.e-8,atol=0.)
