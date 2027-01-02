"""Public facade and independent limits for the compatible section history."""
import hashlib,json
from pathlib import Path
import shutil
import numpy as np
import pytest
from fibernet.core.material import Material
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.sim.homogenization import homogenize_periodic_frame_history
from fibernet.sim.geometrically_exact import solve_periodic_geometrically_exact_frame_3d
from test_compatible_periodic_geometrically_exact import _fixture

def inputs():
    graph,cell,sh,_=_fixture(irregular=True)
    t=np.array([0.,.005,.01,.02,.06,.2])
    h=np.zeros((len(t),6));h[:,0]=np.minimum(t/.02,1.);h[:,3]=.25*h[:,0];h[:,5]=-.5*h[:,0]
    laws={}
    for i,k in enumerate(graph.edges):
        e=1.e6*(1+i%2)
        laws[k]=(LinearViscoelasticMaterial(e),
                 LinearViscoelasticMaterial(.5*e,((.25*e,.02),(.25*e,.12))),
                 LinearViscoelasticMaterial(.4*e,((.2*e,.01),(.25*e,.05),(.15*e,.2))))[i%3]
    return graph,cell,sh,t,h,laws

def run(graph,cell,sh,t,h,laws,**kw):
    return homogenize_periodic_frame_history(graph,cell,sh,length_unit="mm",
        times_s=t,macro_strain_history=h,viscoelastic_material=laws,beam_model="timoshenko",**kw)

def test_general_material_linear_limit_and_physical_balance():
    pytest.importorskip("torch");pytest.importorskip("pyamg")
    g,c,sh,t,h,laws=inputs();a=run(g,c,sh,t,h*1.e-6,laws)
    b=run(g,c,sh,t,h*1.e-6,laws,kinematics="geometrically_exact",subdivisions=1)
    assert a.kinematics=="linear" and b.kinematics=="geometrically_exact" and b.subdivisions==1
    assert b.active_branch_states==sum(6*len(law.branches) for law in laws.values())
    assert np.linalg.norm(a.macro_stress_Pa-b.macro_stress_Pa)/np.linalg.norm(a.macro_stress_Pa)<1.e-5
    assert max(b.equilibrium_relative)<1.e-7
    np.testing.assert_allclose(b.material_work_J,b.stored_energy_J+b.physical_dissipation_J,rtol=1.e-8,atol=1.e-30)
    assert not b.macro_stress_Pa.flags.writeable
    assert b.fluctuation_node_ids==tuple(sorted(g.nodes))
    assert np.all(np.diff(b.physical_dissipation_J)>=0)

def test_elastic_limit_and_two_segments():
    pytest.importorskip("torch");pytest.importorskip("pyamg")
    g,c,sh,t,h,laws=inputs()
    el={k:LinearViscoelasticMaterial(v.instantaneous_spring_modulus) for k,v in laws.items()}
    materials={k:Material(youngs_modulus=v.instantaneous_spring_modulus,poissons_ratio=.3) for k,v in laws.items()}
    a=run(g,c,sh,t,h*.005,el,kinematics="geometrically_exact",subdivisions=2)
    b=solve_periodic_geometrically_exact_frame_3d(g,c,sh,length_unit="mm",macro_strain=h[-1]*.005,
        material_override=materials,subdivisions=2,load_steps=8,backend="compatible",
        shear_formulation="timoshenko_consistent",globalization="trust-region")
    np.testing.assert_allclose(a.macro_stress_Pa[-1],b.macro_stress_Pa,rtol=1.e-6,atol=1.e-5)
    assert a.active_branch_states==0 and np.all(a.physical_dissipation_J==0)
    assert abs(a.stored_energy_J[-1]-b.strain_energy_J)<1.e-9*max(abs(b.strain_energy_J),1.e-30)

def test_checkpoint_prefix_replay_and_tamper_rejected(tmp_path):
    pytest.importorskip("torch");pytest.importorskip("pyamg")
    g,c,sh,t,h,laws=inputs();original=tmp_path/"original"
    a=run(g,c,sh,t,h*.005,laws,kinematics="geometrically_exact",subdivisions=1,checkpoint_dir=original)
    m=json.loads((original/"manifest.json").read_text())
    prefix=2;row=m["rows"][prefix-1]
    candidates=[]
    for p in original.glob("state-*.npz"):
        with np.load(p,allow_pickle=False) as state:
            if np.array_equal(state["last"],row["stress"]):candidates.append(p)
    assert len(candidates)==1
    p=candidates[0];sha=hashlib.sha256(p.read_bytes()).hexdigest()
    replay=tmp_path/"replay";replay.mkdir();shutil.copyfile(p,replay/p.name);shutil.copyfile(original/"writer.lock",replay/"writer.lock")
    prefix_manifest=dict(identity=m["identity"],accepted=prefix,state=p.name,sha256=sha,rows=m["rows"][:prefix])
    (replay/"manifest.json").write_text(json.dumps(prefix_manifest))
    b=run(g,c,sh,t,h*.005,laws,kinematics="geometrically_exact",subdivisions=1,checkpoint_dir=replay)
    np.testing.assert_allclose(b.macro_stress_Pa,a.macro_stress_Pa,rtol=1.e-8,atol=1.e-8)
    np.testing.assert_allclose(b.material_work_J,a.material_work_J,rtol=1.e-8,atol=1.e-30)
    bad=tmp_path/"bad";bad.mkdir();shutil.copyfile(p,bad/p.name);shutil.copyfile(original/"writer.lock",bad/"writer.lock")
    prefix_manifest["rows"][0]["stress"][0]+=1.
    (bad/"manifest.json").write_text(json.dumps(prefix_manifest))
    with pytest.raises(ValueError,match="integrity"):
        run(g,c,sh,t,h*.005,laws,kinematics="geometrically_exact",subdivisions=1,checkpoint_dir=bad)
    # Even a self-consistent file digest cannot mask a physically wrong state.
    forged=tmp_path/"forged";forged.mkdir()
    shutil.copyfile(original/"writer.lock",forged/"writer.lock")
    with np.load(p,allow_pickle=False) as state:
        values={key:state[key].copy() for key in state.files}
    group=next(key for key in values if key.startswith("group_") and values[key].size)
    values[group].flat[0]+=.1
    temp=forged/"changed.npz";np.savez(temp,**values)
    forged_sha=hashlib.sha256(temp.read_bytes()).hexdigest()
    dest=forged/("state-"+forged_sha+".npz");temp.rename(dest)
    original_manifest=json.loads((original/"manifest.json").read_text())
    forged_manifest=dict(identity=original_manifest["identity"],accepted=prefix,
            state=dest.name,sha256=forged_sha,rows=original_manifest["rows"][:prefix])
    (forged/"manifest.json").write_text(json.dumps(forged_manifest))
    with pytest.raises(ValueError,match="physical integrity|force or moment"):
        run(g,c,sh,t,h*.005,laws,kinematics="geometrically_exact",subdivisions=1,checkpoint_dir=forged)

def test_explicit_spatial_resolution_required():
    g,c,sh,t,h,laws=inputs()
    with pytest.raises(ValueError,match="subdivisions"):
        run(g,c,sh,t,h*.005,laws,kinematics="geometrically_exact")
    with pytest.raises(ValueError,match="kinematics"):
        run(g,c,sh,t,h*.005,laws,subdivisions=2)


def test_checkpoint_writer_collision_and_duplicate_manifest(tmp_path):
    pytest.importorskip("torch");pytest.importorskip("pyamg")
    from fibernet.sim._ge_checkpoint_journal import _exclusive
    g,c,sh,t,h,laws=inputs()
    root=tmp_path/"locked";root.mkdir()
    with _exclusive(root):
        with pytest.raises(ValueError,match="already has a writer"):
            run(g,c,sh,t,h*.005,laws,kinematics="geometrically_exact",subdivisions=1,checkpoint_dir=root)
    assert not (root/"manifest.json").exists()
    (root/"manifest.json").write_text('{"identity":{},"identity":{}}')
    with pytest.raises(ValueError,match="duplicate"):
        run(g,c,sh,t,h*.005,laws,kinematics="geometrically_exact",subdivisions=1,checkpoint_dir=root)


def test_reversible_nonproportional_cycle_and_prefix_balance(tmp_path):
    pytest.importorskip("torch");pytest.importorskip("pyamg")
    g,c,sh,_,_,laws=inputs()
    laws={k:LinearViscoelasticMaterial(v.instantaneous_spring_modulus) for k,v in laws.items()}
    t=np.array([0.,.01,.03,.06,.1])
    h=np.array([[0.]*6,[.005,0.,0.,.001,0.,0.],[.002,0.,0.,-.002,0.,.002],
                [-.001,0.,0.,0.,.001,0.],[0.]*6])
    root=tmp_path/"cycle"
    a=run(g,c,sh,t,h,laws,kinematics="geometrically_exact",subdivisions=2,checkpoint_dir=root)
    assert np.max(a.stored_energy_J)>0
    assert np.all(a.physical_dissipation_J==0)
    assert abs(a.material_work_J[-1])<1.e-12*np.max(a.stored_energy_J)
    assert a.stored_energy_J[-1]<1.e-12*np.max(a.stored_energy_J)
    b=run(g,c,sh,t,h,laws,kinematics="geometrically_exact",subdivisions=2,checkpoint_dir=root)
    np.testing.assert_array_equal(a.material_work_J,b.material_work_J)
    np.testing.assert_array_equal(a.macro_stress_Pa,b.macro_stress_Pa)
    # A consistent latest state digest cannot conceal an invalid previous work ledger.
    m=json.loads((root/"manifest.json").read_text());p=root/m["state"]
    with np.load(p,allow_pickle=False) as state:
        contents={k:state[k].copy() for k in state.files}
    m["rows"][0]["ledger"][2]*=2
    from fibernet.sim._nonlinear_periodic_history import _json_hash
    contents["row_sha"]=np.asarray(_json_hash(m["rows"]))
    q=root/"rewritten.npz";np.savez(q,**contents);new_sha=hashlib.sha256(q.read_bytes()).hexdigest()
    dest=root/("state-"+new_sha+".npz");q.rename(dest);m["sha256"]=new_sha;m["state"]=dest.name
    (root/"manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError,match="prefix material integrity"):
        run(g,c,sh,t,h,laws,kinematics="geometrically_exact",subdivisions=2,checkpoint_dir=root)


@pytest.mark.parametrize("sub",[1,2,4])
def test_unstable_symmetric_compression_rejected(sub):
    pytest.importorskip("torch");pytest.importorskip("pyamg")
    g,c,sh,_=_fixture()
    t=[0.,.01]
    h=np.array([[0.]*6,[-.015,0,0,0,0,0]])
    law=LinearViscoelasticMaterial(1e6)
    with pytest.raises(ValueError,match="tangent"):
        run(g,c,sh,t,h,law,kinematics="geometrically_exact",subdivisions=sub)
    h[-1,0]=-.001
    result=run(g,c,sh,t,h,law,kinematics="geometrically_exact",subdivisions=sub)
    assert result.tangent_stability==("positive_numerical",)


def _check_condensed_stored_matrix_certificate_and_negative_schur():
    from types import SimpleNamespace
    from scipy import sparse
    from fibernet.sim._ge_history_tangent_certificate import _certify_condensed
    # Original stations have 9 free coordinates; one two-segment rod
    # has 6 internal coordinates. B may couple only to its original ends.
    owner=SimpleNamespace(ids=(1,2),sub=2,edge_ids=(3,),e=np.array([[0,1]]))
    H=np.eye(15);H[0,9]=H[9,0]=.2
    cert=_certify_condensed(owner,sparse.csr_matrix(H))
    assert cert is not None and cert["internal_lower"]>0 and cert["schur_lower"]>0
    # Positive D and positive diagonal of the full matrix do not imply SPD.
    H[0,9]=H[9,0]=1.
    H[0,0]=1.-2.**-52
    assert _certify_condensed(owner,sparse.csr_matrix(H)) is None
    # Float64 stored matrix whose *exact* Schur complement is negative
    # but ordinary float arithmetic can round it to zero.
    H[0,0]=1.;H[0,9]=H[9,0]=1.+2.**-52;H[9,9]=1.+2.**-51
    assert _certify_condensed(owner,sparse.csr_matrix(H)) is None


def _check_condensed_certificate_floating_enclosures(monkeypatch):
    from fractions import Fraction
    from scipy import sparse
    from types import SimpleNamespace
    import scipy.linalg
    from fibernet.sim._ge_history_tangent_certificate import (
        _product_upper,_shifted_bound,_certify_condensed)
    # Multiplication can underflow even for normal inputs.
    a=np.full((1,18),1.e-160);b=np.full((18,1),1.e-164)
    exact=sum((Fraction(float(x))*Fraction(float(y))
               for x,y in zip(a.ravel(),b.ravel())),Fraction(0))
    assert Fraction(float(_product_upper(a,b)[0,0]))>=exact
    with pytest.raises(ValueError,match="subnormal"):
        _product_upper(np.array([[np.nextafter(0.,1.)]]),np.array([[1.e300]]))
    with pytest.raises(ValueError):
        _shifted_bound(np.array([[1.,np.nan],[np.nan,1.]]),1.e-4)
    # Stored-factor residual should deny false success even with finite factor.
    import fibernet.sim._ge_history_tangent_certificate as cert
    monkeypatch.setattr(cert,"cholesky",lambda *args,**kw:np.eye(2))
    assert cert._shifted_bound(np.array([[1.,2.],[2.,1.]]),.1)<0
    owner=SimpleNamespace(ids=(1,2),sub=2,edge_ids=(3,),e=np.array([[1,1]]))
    assert _certify_condensed(owner,sparse.csr_matrix(np.eye(15))) is None


def _certificate_arithmetic_available():
    from fibernet.sim._ge_tangent_interval import check_binary64
    try:
        check_binary64()
    except ValueError:
        return False
    return True


def _fresh_certificate_check(which):
    # Some imported native runtimes can change the host floating-point
    # environment. Preserve the actual certificate guard and run the same
    # positive/negative assertions in a clean process rather than skipping.
    import subprocess, sys
    import fibernet
    from fibernet.sim import _ge_history_tangent_certificate as certificate
    expected_sha = hashlib.sha256(Path(certificate.__file__).read_bytes()).hexdigest()
    code = """
import hashlib, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import fibernet, pytest
from fibernet.sim import _ge_history_tangent_certificate as certificate
from fibernet.sim._ge_tangent_interval import check_binary64
assert fibernet.__version__ == sys.argv[3]
assert hashlib.sha256(Path(certificate.__file__).read_bytes()).hexdigest() == sys.argv[4]
check_binary64()
import test_compatible_periodic_history as checks
with pytest.MonkeyPatch.context() as mp:
    if sys.argv[2] == 'stored':
        checks._check_condensed_stored_matrix_certificate_and_negative_schur()
    else:
        checks._check_condensed_certificate_floating_enclosures(mp)
"""
    subprocess.run([sys.executable, "-I", "-c", code,
                    str(Path(__file__).resolve().parent), which,
                    fibernet.__version__, expected_sha], check=True, timeout=120)


def test_condensed_stored_matrix_certificate_and_negative_schur():
    if _certificate_arithmetic_available():
        _check_condensed_stored_matrix_certificate_and_negative_schur()
    else:
        from types import SimpleNamespace
        from scipy import sparse
        from fibernet.sim._ge_history_tangent_certificate import _certify_condensed
        owner = SimpleNamespace(ids=(1,2), sub=2, edge_ids=(3,), e=np.array([[0,1]]))
        assert _certify_condensed(owner, sparse.csr_matrix(np.eye(15))) is None
        _fresh_certificate_check("stored")


def test_condensed_certificate_floating_enclosures(monkeypatch):
    if _certificate_arithmetic_available():
        _check_condensed_certificate_floating_enclosures(monkeypatch)
    else:
        _fresh_certificate_check("floating")
