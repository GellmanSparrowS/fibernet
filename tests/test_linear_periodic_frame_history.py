"""Independent homogeneous law oracle, mixed geometry, source API bounds."""
import importlib.util
import numpy as np
import pytest
from fibernet.core.material import Material
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.sim.homogenization import (homogenize_periodic_frame,homogenize_periodic_frame_history,
    PeriodicFrameHistoryCase,homogenize_periodic_frame_history_cases)
from test_compatible_periodic_geometrically_exact import _fixture

pytestmark=pytest.mark.skipif(not importlib.util.find_spec("pyamg"),reason="optional sparse AMG provider")


@pytest.mark.parametrize("branches",[(),((.35e6,.05),(.25e6,.8))])
def test_uniform_spectrum_matches_independent_effective_tensor_history(branches):
    g,C,sh,_=_fixture(irregular=True)
    law=LinearViscoelasticMaterial(.4e6 if branches else 1e6,branches)
    E=law.instantaneous_spring_modulus
    K=homogenize_periodic_frame(g,C,sh,length_unit="mm",
        material_override=Material(youngs_modulus=E,poissons_ratio=.3),beam_model="timoshenko").stiffness
    t=np.array([0.,.03,.13,.6,.72,1.3])
    eps=np.array([[0]*6,[.003,0,0,0,0,0],[.003,.001,0,0,0,.004],
                  [.003,.001,0,0,0,.004],[0,.001,0,0,0,0],[0]*6])
    r=homogenize_periodic_frame_history(g,C,sh,length_unit="mm",times_s=t,
            macro_strain_history=eps,viscoelastic_material=law,beam_model="timoshenko")
    d=np.zeros((len(branches),6));expected=[np.zeros(6)]
    for i,dt in enumerate(np.diff(t)):
        for j,(Eb,tau) in enumerate(branches):
            x=dt/tau;d[j]=np.exp(-x)*d[j]+(-np.expm1(-x)/x)*(eps[i+1]-eps[i])
        strain=(law.equilibrium_modulus/E)*eps[i+1]
        for j,(Eb,_) in enumerate(branches):strain+=Eb/E*d[j]
        expected.append(K@strain)
    np.testing.assert_allclose(r.macro_stress_Pa,expected,rtol=2e-8,atol=1e-8)
    np.testing.assert_allclose(r.material_work_J,r.stored_energy_J+r.physical_dissipation_J,rtol=1e-8,atol=1e-20)
    assert np.max(r.equilibrium_relative)<1e-8 and np.max(r.local_identity_relative)<1e-9
    assert np.all(np.diff(r.physical_dissipation_J)>=0)
    assert r.active_branch_states==len(g.edges)*6*len(branches)
    assert r.fluctuation_node_ids==tuple(sorted(g.nodes))
    assert not r.macro_stress_Pa.flags.writeable
    if not branches:np.testing.assert_array_equal(r.physical_dissipation_J,np.zeros(len(t)))


def test_heterogeneous_reference_ramp_zero_and_rejections():
    g,C,sh,_=_fixture(irregular=True)
    keys=tuple(sorted(g.edges));fast=LinearViscoelasticMaterial(.4e6,((.6e6,.05),))
    slow=LinearViscoelasticMaterial(.4e6,((.6e6,1.0),))
    laws={k:fast if i%2 else slow for i,k in enumerate(reversed(keys))}
    t=[0.,.1,.3];eps=np.zeros((3,6))
    r=homogenize_periodic_frame_history(g,C,sh,length_unit="mm",times_s=t,
                   macro_strain_history=eps,viscoelastic_material=laws)
    np.testing.assert_array_equal(r.macro_stress_Pa,np.zeros((3,6)))
    np.testing.assert_array_equal(r.material_work_J,np.zeros(3))
    with pytest.raises(ValueError,match="complete"):
        homogenize_periodic_frame_history(g,C,sh,length_unit="mm",times_s=t,
              macro_strain_history=eps,viscoelastic_material={keys[0]:fast})
    with pytest.raises(ValueError,match="dashpots"):
        homogenize_periodic_frame_history(g,C,sh,length_unit="mm",times_s=t,
              macro_strain_history=eps,viscoelastic_material=LinearViscoelasticMaterial(1e6,(),1.))
    with pytest.raises(ValueError,match="begin"):
        homogenize_periodic_frame_history(g,C,sh,length_unit="mm",times_s=t,
              macro_strain_history=eps+0.001,viscoelastic_material=laws)


def test_heterogeneous_nonzero_history_dense_oracle_and_contrast_gate():
    from unittest.mock import patch
    g,C,sh,_=_fixture(irregular=True)
    fast=LinearViscoelasticMaterial(.4e6,((.6e6,.06),))
    slow=LinearViscoelasticMaterial(.7e6,((.9e6,1.2),))
    laws={k:fast if i%2 else slow for i,k in enumerate(sorted(g.edges))}
    material={k:Material(youngs_modulus=law.instantaneous_spring_modulus,poissons_ratio=.3)
              for k,law in laws.items()}
    def capture(B,G,keep,volume,affine,prepared,ids,rows,shifts,h,beam_model):
        return B[:,keep].toarray(),G,volume,[x[-1] for x in prepared]
    with patch("fibernet.sim._periodic_frame_amg.solve_amg",capture):
        A,G,V,keys=homogenize_periodic_frame(g,C,sh,length_unit="mm",material_override=material,
                               beam_model="timoshenko",solver="amg-cg")
    eq=np.repeat([laws[k].equilibrium_modulus/laws[k].instantaneous_spring_modulus for k in keys],6)
    b=1-eq;tau=np.repeat([laws[k].branches[0][1] for k in keys],6)
    t=np.array([0.,.02,.11,.37,.8,1.3])
    e=np.array([[0]*6,[.002,0,0,0,0,0],[.002,.001,0,0,0,.003],
                [.002,.001,0,0,0,.003],[0,.001,0,0,.001,0],[0]*6])
    old=np.zeros(len(eq));d=old.copy();expected=[np.zeros(6)]
    for i,dt in enumerate(np.diff(t)):
        x=dt/tau;a=np.exp(-x);phi=-np.expm1(-x)/x
        D=eq+b*phi;bias=b*(a*d-phi*old)
        affine=G@e[i+1];u=np.linalg.solve(A.T@(D[:,None]*A),-A.T@(D*affine+bias))
        new=A@u+affine;d=a*d+phi*(new-old);old=new
        expected.append(G.T@(eq*new+b*d)/V)
    r=homogenize_periodic_frame_history(g,C,sh,length_unit="mm",times_s=t,macro_strain_history=e,
                             viscoelastic_material=laws,beam_model="timoshenko")
    np.testing.assert_allclose(r.macro_stress_Pa,expected,rtol=1e-8,atol=1e-8)
    np.testing.assert_allclose(r.material_work_J,r.stored_energy_J+r.physical_dissipation_J,rtol=1e-8,atol=1e-20)
    high=LinearViscoelasticMaterial(1e7)
    weak=LinearViscoelasticMaterial(1e3,((1e7-1e3,.001),))
    contrast={k:high if i%2 else weak for i,k in enumerate(keys)}
    with pytest.raises(ValueError,match="tangent contrast"):
        homogenize_periodic_frame_history(g,C,sh,length_unit="mm",times_s=[0.,10.],
            macro_strain_history=np.zeros((2,6)),viscoelastic_material=contrast)


def test_history_resource_limits_do_not_follow_elastic_amg_capacity(monkeypatch):
    from fibernet.sim import _linear_periodic_history as owner
    from fibernet.sim import _periodic_frame_amg as elastic
    g,C,sh,_=_fixture(irregular=True)
    assert (owner._MAX_NODES,owner._MAX_EDGES,owner._MAX_STATES,
            owner._MAX_SEGMENT_STEPS,owner._MAX_HIERARCHY_ENTRIES)==(
                48000,282000,3400000,6800000,46_000_000)
    # Equal numerical bounds are independently owned: raising elastic
    # capacity must not silently change this history's admission budget.
    monkeypatch.setattr(elastic,"_MAX_NODES",49000)
    monkeypatch.setattr(elastic,"_MAX_HIERARCHY_ENTRIES",47_000_000)
    assert owner._MAX_NODES==48000 and owner._MAX_HIERARCHY_ENTRIES==46_000_000
    assert owner._history_resource_limits(28000,165000)==(2000000,4000000,26_000_000)
    assert owner._history_resource_limits(28001,165000)==(3400000,6800000,46_000_000)
    assert owner._history_resource_limits(28000,165001)==(3400000,6800000,46_000_000)
    kw=dict(length_unit="mm",times_s=[0.,.1],macro_strain_history=np.zeros((2,6)),
            viscoelastic_material=LinearViscoelasticMaterial(1e6))
    monkeypatch.setattr(owner,"_MAX_NODES",len(g.nodes)-1)
    with pytest.raises(ValueError,match="graph budget"):
        homogenize_periodic_frame_history(g,C,sh,**kw)
    monkeypatch.setattr(owner,"_MAX_NODES",48000)
    monkeypatch.setattr(owner,"_MAX_HIERARCHY_ENTRIES",1)
    with pytest.raises(ValueError,match="hierarchy exceeds resource budget"):
        homogenize_periodic_frame_history(g,C,sh,**kw)


def _cases_fixture():
    g,C,sh,_=_fixture(irregular=True)
    t=[0.,.1,.3,.6]
    eps=np.array([[0.]*6,[.002,0,0,0,0,0],[.002,0,0,0,0,.002],[0.]*6])
    a=LinearViscoelasticMaterial(.4e6,((.6e6,.1),));b=LinearViscoelasticMaterial(.4e6,((.6e6,1.),))
    l1={k:a if i%2 else b for i,k in enumerate(sorted(g.edges))}
    l2={k:b if i%2 else a for i,k in enumerate(sorted(g.edges))}
    return g,C,sh,[(t,eps,l1),([0.,.08,.4,.61],-eps,l2)]

def test_batch_matches_two_independent_histories_and_starts_fresh():
    g,C,sh,cases=_cases_fixture()
    from unittest.mock import patch
    import pyamg
    with patch.object(pyamg,"smoothed_aggregation_solver",wraps=pyamg.smoothed_aggregation_solver) as make_amg:
        batch=homogenize_periodic_frame_history_cases(g,C,sh,length_unit="mm",
            cases=[PeriodicFrameHistoryCase(*c) for c in cases],beam_model="timoshenko")
    assert make_amg.call_count==1
    assert isinstance(batch,tuple) and len(batch)==2
    for result,(t,eps,laws) in zip(batch,cases):
        expected=homogenize_periodic_frame_history(g,C,sh,length_unit="mm",times_s=t,
                 macro_strain_history=eps,viscoelastic_material=laws,beam_model="timoshenko")
        for key in ('macro_stress_Pa','stored_energy_J','physical_dissipation_J','material_work_J','external_work_J',
                    'final_translation_fluctuation_m','final_rotation_fluctuation_rad'):
            np.testing.assert_allclose(getattr(result,key),getattr(expected,key),rtol=1e-10,atol=1e-15)
        assert result.fluctuation_node_ids == expected.fluctuation_node_ids
        assert np.array_equal(result.macro_stress_Pa[0],np.zeros(6))

def test_batch_validates_all_cases_before_assembly(monkeypatch):
    g,C,sh,cases=_cases_fixture()
    from fibernet.sim import _periodic_frame, _linear_periodic_history as owner
    monkeypatch.setattr(_periodic_frame,'_homogenize_periodic_frame_impl',lambda *a,**k: pytest.fail("validation must precede assembly"))
    t,eps,laws=cases[1]
    bad=dict(laws);bad[next(iter(bad))]=LinearViscoelasticMaterial(2e6)
    with pytest.raises(ValueError,match="instantaneous modulus"):
        homogenize_periodic_frame_history_cases(g,C,sh,length_unit="mm",cases=[PeriodicFrameHistoryCase(*cases[0]),PeriodicFrameHistoryCase(t,eps,bad)])
    with pytest.raises(TypeError,match="PeriodicFrameHistoryCase"):
        homogenize_periodic_frame_history_cases(g,C,sh,length_unit="mm",
            cases=[PeriodicFrameHistoryCase(*cases[0]),cases[1]])
    monkeypatch.setattr(owner,'_MAX_SEGMENT_STEPS',len(g.edges)*3)
    with pytest.raises(ValueError,match="total edge-step budget"):
        homogenize_periodic_frame_history_cases(g,C,sh,length_unit="mm",cases=[PeriodicFrameHistoryCase(*c) for c in cases])
