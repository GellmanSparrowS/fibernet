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


def test_rotation_controls_and_incomparable_sets():
    old=compare(six_modes=True)["six_modes"]
    current=compare(rotation_study=True)["six_modes"]
    controls=current.pop("rotation_study")
    for key in ("PBC_Pa","KUBC_Pa","relative_energy_gap_eigenvalues"):
        np.testing.assert_array_equal(current[key],old[key])
    p=np.asarray(old["PBC_Pa"])
    a=np.asarray(old["KUBC_Pa"])
    af=np.asarray(controls["affine_free_Pa"])
    assert np.max(np.diag(af-p)[3:]/np.diag(a-p)[3:])<.02
    signed=controls["affine_free_minus_periodic_zero"]
    assert min(signed)<-.1 and max(signed)>0.
    for values in controls["nested_gap_eigenvalues"].values():
        assert min(values)>-1.e-9
    strain=old["mixed_engineering_strain"]
    for tensor,receipt in zip((af,np.asarray(controls["periodic_zero_Pa"])),controls["solver_receipts"]):
        np.testing.assert_allclose(.5*np.asarray(strain)@tensor@strain,
            receipt["mixed_energy_density_J_m3"],rtol=1.e-8,atol=0.)
