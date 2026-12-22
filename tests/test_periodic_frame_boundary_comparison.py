from itertools import combinations

import numpy as np
import pytest
from examples.periodic_frame_boundary_comparison import compare, compare_ensemble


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



def test_fixed_size_ensemble_uses_one_energy_metric():
    result=compare_ensemble(2,412700,3)
    assert result["seeds"]==[412700,412701,412702]
    assert result["pair_count"]==3
    p,a=(np.asarray([s["six_modes"][key] for s in result["samples"]])
         for key in ("PBC_Pa","KUBC_Pa"))
    mean=p.mean(axis=0)
    np.testing.assert_array_equal(result["reference_periodic_mean_Pa"],mean)
    vals,vecs=np.linalg.eigh(mean)
    inverse_root=(vecs/np.sqrt(vals))@vecs.T
    pairs=list(combinations(range(3),2))
    for key,diffs in (("paired_boundary",a-p),
                      ("between_seed_periodic",[p[i]-p[j] for i,j in pairs]),
                      ("between_seed_affine",[a[i]-a[j] for i,j in pairs])):
        scaled=inverse_root@np.asarray(diffs)@inverse_root
        for metric,values in (("max_abs_directional",np.linalg.norm(scaled,ord=2,axis=(1,2))),
                              ("rms_eigenvalue",np.linalg.norm(scaled,axis=(1,2))/np.sqrt(6))):
            summary=result[key][metric]
            np.testing.assert_allclose([summary["min"],summary["median"],summary["max"]],
                                       [min(values),np.median(values),max(values)],rtol=1.e-10)
    assert result["paired_boundary"]["max_abs_directional"]["min"] > max(
        result[k]["max_abs_directional"]["max"] for k in
        ("between_seed_periodic","between_seed_affine"))
    for s in result["samples"]:
        np.testing.assert_allclose(s["cut_phase_volume_mm3"],s["phase_volume_mm3"],rtol=1e-12)
        np.testing.assert_allclose(result["phase_volume_fractions"],
                                   np.array(s["phase_volume_mm3"])/s["n"]**3,rtol=1e-12)
        for receipt in s["six_modes"]["solver_receipts"]:
            assert receipt["mixed_face_hill_mandel_relative_error"]<1e-8
            assert receipt["minimum_tensor_eigenvalue_Pa"]>0.


@pytest.mark.parametrize("n,seed,count",[(1,0,3),(True,0,3),(2,-1,3),
    (2,True,3),(2,2**32-1,2),(2,0,1),(2,0,13),(2,0,True)])
def test_invalid_ensemble_admission(n,seed,count):
    with pytest.raises(ValueError):
        compare_ensemble(n,seed,count)
