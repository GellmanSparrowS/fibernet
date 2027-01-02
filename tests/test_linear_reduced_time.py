"""Independent absolute/variable time checks for the scalable linear route."""
import numpy as np
import pytest
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.sim.homogenization import homogenize_periodic_frame_history
from test_compatible_periodic_history import inputs,run

def same(a,b,rtol=1e-9):
 for key in ('macro_stress_Pa','stored_energy_J','physical_dissipation_J','material_work_J','external_work_J'):
  p=getattr(a,key);q=getattr(b,key);assert np.linalg.norm(p-q)<=rtol*max(np.linalg.norm(q),1e-30),key

def test_linear_clock_variable_interval_cache_and_same_grid():
 pytest.importorskip('pyamg')
 g,c,sh,_,h,laws=inputs();h*=.005
 t=np.linspace(0,.1,len(h));xi=np.array([0.,.001,.003,.0035,.01,.08])
 direct=run(g,c,sh,t,h,laws,reduced_times_s=xi)
 reparam=run(g,c,sh,xi,h,laws)
 same(direct,reparam)
 same(run(g,c,sh,t,h,laws),run(g,c,sh,t,h,laws,reduced_times_s=t))
 assert direct.reduced_time_family_count==1
 np.testing.assert_array_equal(direct.times_s,t)
 # A very long physical label must not override the actual material clock.
 same(run(g,c,sh,t*1e7,h,laws,reduced_times_s=xi),direct)

def test_linear_spatial_clock_against_relaxation_spectrum():
 pytest.importorskip('pyamg')
 g,c,sh,t,h,laws=inputs();h*=.005
 fac={k:.25 if i%2 else 2. for i,k in enumerate(laws)}
 clocks={k:t*fac[k] for k in laws}
 a=run(g,c,sh,t,h,laws,reduced_times_s=clocks)
 effective={k:LinearViscoelasticMaterial(v.equilibrium_modulus,tuple((e,tau/fac[k]) for e,tau in v.branches)) for k,v in laws.items()}
 b=run(g,c,sh,t,h,effective);same(a,b)
 assert a.reduced_time_family_count==2
 assert max(a.equilibrium_relative)<1e-8

def test_linear_ge_limit_with_nonuniform_spatial_clocks():
 pytest.importorskip('torch');pytest.importorskip('pyamg')
 g,c,sh,_,h,laws=inputs();h*=1e-6
 t=np.linspace(0,.1,len(h));x1=np.r_[0.,.0002,.001,.01,.02,.1];x2=np.r_[0.,.0005,.004,.0045,.03,.05]
 clocks={k:x1 if i%2 else x2 for i,k in enumerate(laws)}
 a=run(g,c,sh,t,h,laws,reduced_times_s=clocks)
 b=run(g,c,sh,t,h,laws,reduced_times_s=clocks,kinematics='geometrically_exact',subdivisions=1)
 same(a,b,rtol=3e-5)
 assert max(a.equilibrium_relative)<1e-8 and max(b.equilibrium_relative)<1e-7

def test_invalid_reduced_time_linear_before_solver():
 g,c,sh,t,h,laws=inputs();h*=.005
 for bad in (t[::-1],np.array(t*1e9,dtype='timedelta64[ns]'),{next(iter(laws)):t}):
  with pytest.raises(ValueError):run(g,c,sh,t,h,laws,reduced_times_s=bad)

def test_batch_cases_share_reference_not_clock_state():
 pytest.importorskip('pyamg')
 from fibernet.sim.homogenization import PeriodicFrameHistoryCase,homogenize_periodic_frame_history_cases
 g,c,sh,t,h,laws=inputs();h*=.005
 clocks={k:t*(.4 if i%2 else 1.7) for i,k in enumerate(laws)}
 cases=[PeriodicFrameHistoryCase(t,h,laws,clocks),PeriodicFrameHistoryCase(t,h,laws)]
 a,b=homogenize_periodic_frame_history_cases(g,c,sh,length_unit='mm',cases=cases,beam_model='timoshenko')
 same(a,run(g,c,sh,t,h,laws,reduced_times_s=clocks));same(b,run(g,c,sh,t,h,laws))
 assert a.reduced_time_family_count==2 and b.reduced_time_family_count is None
