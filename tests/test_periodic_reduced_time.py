"""Independent reduced-time versus physical-time and spectrum-rescaling limits."""
import numpy as np
import pytest
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.sim.homogenization import homogenize_periodic_frame_history
from fibernet.sim._section_history_ramp import _normalize_reduced_times
from test_compatible_periodic_history import inputs,run

def _eq(a,b):
    for name in ('macro_stress_Pa','stored_energy_J','physical_dissipation_J','material_work_J','external_work_J'):
        np.testing.assert_allclose(getattr(a,name),getattr(b,name),rtol=2e-8,atol=1e-20)

def test_identity_and_global_reduced_clock():
    pytest.importorskip('torch');pytest.importorskip('pyamg')
    g,c,sh,t,h,laws=inputs();h*=.005
    kw=dict(kinematics='geometrically_exact',subdivisions=1)
    default=run(g,c,sh,t,h,laws,**kw)
    identity=run(g,c,sh,t,h,laws,reduced_times_s=t.copy(),**kw)
    assert default.reduced_time_family_count is None and identity.reduced_time_family_count==1
    _eq(default,identity)
    twice=run(g,c,sh,t,h,laws,reduced_times_s=2*t,**kw)
    time_shifted=run(g,c,sh,2*t,h,laws,**kw);_eq(twice,time_shifted)
    np.testing.assert_array_equal(twice.times_s,t)
    # Physical time is just the endpoint label; constitutive admission must
    # depend on the actual reduced interval, not a very long physical interval.
    physical_long=run(g,c,sh,t*1e7,h,laws,reduced_times_s=t,**kw)
    _eq(default,physical_long)
    np.testing.assert_array_equal(physical_long.times_s,t*1e7)

def test_edge_field_against_rescaled_relaxation_spectrum():
    pytest.importorskip("torch");pytest.importorskip("pyamg")
    g,c,sh,t,h,laws=inputs();h*=.005
    kw=dict(kinematics='geometrically_exact',subdivisions=1)
    factors={k:0.5 if i%2 else 2. for i,k in enumerate(laws)}
    # Refine actual macro work quadrature, rather than relaxing its bound.
    coarse=run(g,c,sh,t,h,laws,reduced_times_s={k:t*factors[k] for k in laws},**kw)
    tf=(t[:-1,None]+np.diff(t)[:,None]*np.arange(4)[None,:]/4).ravel()
    tf=np.r_[tf,t[-1]];h=np.column_stack([np.interp(tf,t,h[:,j]) for j in range(6)]);t=tf
    times={k:t*factors[k] for k in laws}
    by_time=run(g,c,sh,t,h,laws,reduced_times_s=times,**kw)
    rescaled={k:LinearViscoelasticMaterial(v.equilibrium_modulus,tuple((e,tau/factors[k]) for e,tau in v.branches)) for k,v in laws.items()}
    by_law=run(g,c,sh,t,h,rescaled,**kw)
    assert by_time.reduced_time_family_count==2
    _eq(by_time,by_law)
    assert by_time.macro_work_balance_relative <min(.005,coarse.macro_work_balance_relative) and max(by_time.equilibrium_relative)<1e-7

def test_invalid_reduced_clock_and_checkpoint_identity(tmp_path):
    pytest.importorskip("torch");pytest.importorskip("pyamg")
    g,c,sh,t,h,laws=inputs();h*=.005
    for bad in [t+1,t[::-1],t[:-1],np.zeros_like(t),np.ma.array(t,mask=[True]+[False]*(len(t)-1)),{next(iter(laws)):t}]:
        with pytest.raises(ValueError):
            run(g,c,sh,t,h,laws,kinematics='geometrically_exact',subdivisions=1,reduced_times_s=bad)
    root=tmp_path/'history'
    run(g,c,sh,t,h,laws,kinematics='geometrically_exact',subdivisions=1,reduced_times_s=t,checkpoint_dir=root)
    with pytest.raises(ValueError,match='identity|source|mismatch'):
        run(g,c,sh,t,h,laws,kinematics='geometrically_exact',subdivisions=1,reduced_times_s=t*2,checkpoint_dir=root)

def test_clock_exact_value_dedup_and_int64_boundary():
    clock=np.array([0.,.01,.02]);keys=[2**54+1,2**54+3,2**54+5]
    law={k:None for k in keys}; mapping,families=_normalize_reduced_times(law,clock,{keys[2]:clock.copy(),keys[1]:clock*2,keys[0]:clock})
    assert mapping[keys[0]]==mapping[keys[2]]!=mapping[keys[1]]
    assert len(families)==2 and not families[mapping[keys[0]]].flags.writeable
    with pytest.raises(ValueError):_normalize_reduced_times(law,clock,{float(keys[0]):clock,keys[1]:clock,keys[2]:clock})

def test_time_units_must_be_explicit_seconds():
    clock=np.array([0.,1.,2.]);law={1:None}
    for v in (np.timedelta64(1,'ns'),np.datetime64('2027-01-01')):
        with pytest.raises(ValueError):_normalize_reduced_times(law,clock,[0,v,2])
        with pytest.raises(ValueError):_normalize_reduced_times(law,clock,{v:clock})
    from fibernet.sim._section_history_ramp import _history_inputs
    with pytest.raises(ValueError):_history_inputs([0,np.timedelta64(1,'ns'),2],np.zeros((3,6)))

def test_time_arrays_cannot_erase_numpy_units():
    from fibernet.sim._section_history_ramp import _history_inputs
    clock=np.array([0.,1.,2.]);law={1:None}
    for dtype in ('timedelta64[ns]','datetime64[ns]'):
        vals=np.array([0,1,2],dtype=dtype)
        for arr in (vals,np.ma.array(vals,mask=False)):
            with pytest.raises(ValueError):_normalize_reduced_times(law,clock,arr)
            with pytest.raises(ValueError):_history_inputs(arr,np.zeros((3,6)))
            with pytest.raises(ValueError):_history_inputs(clock,np.zeros((3,6),dtype=dtype))
